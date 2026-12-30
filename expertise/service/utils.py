import openreview
import shortuuid
import os
import shutil
import tarfile
import tempfile
import time
import json
import csv
import re
import datetime
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from unittest.mock import MagicMock
from enum import Enum
import google.cloud.aiplatform as aip
from google.cloud import storage
from google.cloud.aiplatform_v1.types import PipelineState, PipelineTaskDetail
from google.auth import default as google_auth_default
from google.auth.impersonated_credentials import Credentials as ImpersonatedCredentials
from copy import deepcopy
from expertise.config import ModelConfig
from expertise.utils.utils import generate_job_id

import re
SUPERUSER_IDS = ['openreview.net', 'OpenReview.net', '~Super_User1']
SUPPORT_IDS = ['openreview.net/Support', 'OpenReview.net/Support']
ANY_VENUE_SUBMITTER_IDS = SUPERUSER_IDS + SUPPORT_IDS
UNKNOWN_OWNER = 'unknown'
ACTIVE_VENUES_ID = 'active_venues'

def get_api_status(error):
    """Return the HTTP status the OpenReview API answered with, or None when the error does not carry one."""
    details = error.args[0] if error.args else None
    return details.get('status') if isinstance(details, dict) else None

def get_user_id(openreview_client):
    """
    Returns the user id from an OpenReview client for authenticating access

    :param openreview_client: A logged in client with the user credentials
    :type openreview_client: openreview.Client

    :returns id: The id of the logged in user
    """
    user = openreview_client.user
    return user.get('id') if user else None

def _get_required_field(req, superkey, key):
    try:
        field = req.pop(key)
    except KeyError:
        raise openreview.OpenReviewException(f"Bad request: required field missing in {superkey}: {key}")
    return field

def extract_venue_key(api_request):
    """Return a venue prefix derived from a request payload, or None.

    Group entities use memberOf with a role suffix (e.g. ".../Reviewers");
    Note entities use either an invitation that contains "/-/" or a
    withVenueid that is the venue id itself. Stripping the role/invitation
    suffix yields a prefix shared across requests for the same venue.
    """
    if not isinstance(api_request, dict):
        return None
    for entity_key in ('entityA', 'entityB'):
        entity = api_request.get(entity_key) or {}
        member = entity.get('memberOf')
        if member:
            return member.rsplit('/', 1)[0] if '/' in member else member
        invitation = entity.get('invitation')
        if invitation and '/-/' in invitation:
            return invitation.split('/-/')[0]
        venueid = entity.get('withVenueid')
        if venueid:
            # Submissions under review carry venueids like
            # 'NeurIPS.cc/2026/Conference/Submission'; strip the trailing
            # segment so the prefix matches the memberOf-derived key
            # ('NeurIPS.cc/2026/Conference'). Heuristic — works for the
            # current ".../Submission" convention.
            return venueid.rsplit('/', 1)[0] if '/' in venueid else venueid
    return None

def parse_cloud_id_timestamp(cloud_id):
    """Cloud IDs are formatted '{job_id}-{ms_timestamp}'; return the int suffix or None."""
    if not cloud_id:
        return None
    suffix = cloud_id.rsplit('-', 1)[-1]
    if suffix.isdigit():
        return int(suffix)
    return None

class ExpectedDataError(Exception):
    """
    Raised when a known/expected data condition prevents job completion.
    Jobs that fail with this exception should be marked as DATA_ERROR
    rather than ERROR, and will not be retried by the job queue.
    """
    pass

class JobStatus(str, Enum):
    INITIALIZED = 'Initialized'
    QUEUED = 'Queued'
    FETCHING_DATA  = 'Fetching Data'
    RUN_EXPERTISE = 'Running Expertise'
    COMPLETED = 'Completed'
    DATA_ERROR = 'Data Error'
    ERROR = 'Error'

class JobDescription(dict, Enum):
    VALS = {
        JobStatus.INITIALIZED: 'Server received config and allocated space',
        JobStatus.QUEUED: 'Job is waiting to start fetching OpenReview data',
        JobStatus.FETCHING_DATA: 'Job is currently fetching data from OpenReview',
        JobStatus.RUN_EXPERTISE: 'Job is running the selected expertise model to compute scores',
        JobStatus.COMPLETED: 'Job is complete and the computed scores are ready',
        JobStatus.DATA_ERROR: 'Job completed but no scores were computed because of an issue with the data',
        JobStatus.ERROR: 'Job has encountered an error and has failed to complete',
    }
class APIRequest(object):
    """
    Validates and load objects and fields from POST requests
    """
    def __init__(self, request):

        self.entityA = {}
        self.entityB = {}
        self.model = {}
        self.dataset = {}
        self.machine_type = None
        # Populated by validate(client) — the OpenReview-dependent fields.
        # JobConfig.from_request reads these directly and makes no remote calls.
        self.user_id = None
        self.inclusion_inv = None
        self.exclusion_inv = None
        self.alternate_inclusion_inv = None
        self.alternate_exclusion_inv = None
        root_key = 'request'

        def _get_field_from_request(field):
            return _get_required_field(request, root_key, field)

        def _load_entity_a(entity):
            self._load_entity('entityA', entity, self.entityA)

        def _load_entity_b(entity):
            self._load_entity('entityB', entity, self.entityB)

        # Get the name of the job
        self.name = _get_field_from_request('name')

        # Validate entityA and entityB
        entity_a = _get_field_from_request('entityA')
        entity_b = _get_field_from_request('entityB')

        _load_entity_a(entity_a)
        _load_entity_b(entity_b)

        # Optionally check for model object
        self.model = request.pop('model', {})

        # Optionally check for dataset object
        self.dataset = request.pop('dataset', {})

        # Optionally check for machine type
        self.machine_type = request.pop('machineType', None)
        # Optionally override the ordered list of GCP regions to try
        regions = request.pop('regions', None)
        if regions is not None and (
            not isinstance(regions, (list, tuple))
            or not regions
            or any(not isinstance(region, str) or not region for region in regions)
        ):
            raise openreview.OpenReviewException("Bad request: 'regions' must be a non-empty list of region strings")
        self.regions = regions
        # Check for empty request
        if len(request.keys()) > 0:
            raise openreview.OpenReviewException(f"Bad request: unexpected fields in {root_key}: {list(request.keys())}")
    
    def _load_entity(self, entity_id, source_entity, target_entity):
        '''Load information from an entity into the config'''
        def _get_from_entity(key):
            return _get_required_field(source_entity, entity_id, key)

        type = _get_from_entity('type')
        target_entity['type'] = type
        # Handle type group
        if type == 'Group':
            if 'memberOf' in source_entity.keys():
                target_entity['memberOf'] = _get_from_entity('memberOf')
                # Check for optional expertise field
                if 'expertise' in source_entity.keys():
                    target_entity['expertise'] = source_entity.pop('expertise')
            elif 'reviewerIds' in source_entity.keys():
                if entity_id == 'entityB':
                    raise openreview.OpenReviewException('Bad request: reviewerIds is only supported in entityA')
                target_entity['reviewerIds'] = _get_from_entity('reviewerIds')
                # Check for optional expertise field
                if 'expertise' in source_entity.keys():
                    target_entity['expertise'] = source_entity.pop('expertise')
            else:
                raise openreview.OpenReviewException(f"Bad request: no valid {type} properties in {entity_id}")
        # Handle type note
        elif type == 'Note':
            if ('invitation' in source_entity.keys() or 'withVenueid' in source_entity.keys()) and 'id' in source_entity.keys():
                raise openreview.OpenReviewException(f"Bad request: only provide a single id or single invitation and/or venue id in {entity_id}")

            if 'invitation' in source_entity.keys():
                target_entity['invitation'] = _get_from_entity('invitation')
            elif 'withVenueid' in source_entity.keys():
                target_entity['withVenueid'] = _get_from_entity('withVenueid')
            elif 'id' in source_entity.keys():
                target_entity['id'] = _get_from_entity('id')
            elif 'submissions' in source_entity.keys():
                target_entity['submissions'] = _get_from_entity('submissions')
            else:
                raise openreview.OpenReviewException(f"Bad request: no valid {type} properties in {entity_id}")
            
            if 'withContent' in source_entity.keys():
                target_entity['withContent'] = _get_from_entity('withContent')

            if 'submissionIds' in source_entity.keys():
                target_entity['submissionIds'] = _get_from_entity('submissionIds')
        else:
            raise openreview.OpenReviewException(f"Bad request: invalid type in {entity_id}")

        # Check for extra entity fields
        if len(source_entity.keys()) > 0:
            raise openreview.OpenReviewException(f"Bad request: unexpected fields in {entity_id}: {list(source_entity.keys())}")

    def validate(self, openreview_client):
        """Resolve the fields that need an OpenReview client: the caller's
        user_id and any expertise-edge invitation labels. Also enforces caller
        permissions: who can submit, that they can read the groups and papers
        they name, that a venue owns one side of the request, and that only
        superusers set machine_type.

        Required on the *worker* path — call this once on the same APIRequest
        instance that will be passed to JobConfig.from_request, so the resolved
        fields are populated and the permission check runs against the caller's
        identity.

        Not required on the Vertex AI pipeline path. JobConfig.from_request is
        pure transformation and the pipeline doesn't consume any field that
        validate() resolves (user_id, inclusion_inv/exclusion_inv, etc.) nor
        does it re-enforce permissions — those were already checked on the
        worker side. The pipeline therefore performs zero remote OpenReview
        calls."""
        self.user_id = get_user_id(openreview_client)

        self._check_caller(openreview_client)

        if self.user_id not in SUPERUSER_IDS and self.machine_type is not None:
            raise openreview.OpenReviewException(
                'Forbidden: Insufficient permissions to set machine type'
            )

        self._check_entities(openreview_client)

        if self.entityA.get('type') == 'Group':
            edge_inv = self.entityA.get('expertise')
            if edge_inv:
                edge_inv_id = self._extract_edge_inv_id(edge_inv)
                label = self._fetch_edge_label(openreview_client, edge_inv_id)
                if 'exclude' not in label.lower():
                    self.inclusion_inv = edge_inv_id
                else:
                    self.exclusion_inv = edge_inv_id

        if self.entityB.get('type') == 'Group':
            edge_inv = self.entityB.get('expertise')
            if edge_inv:
                edge_inv_id = self._extract_edge_inv_id(edge_inv)
                label = self._fetch_edge_label(openreview_client, edge_inv_id)
                if 'include' in label.lower():
                    self.alternate_inclusion_inv = edge_inv_id
                else:
                    self.alternate_exclusion_inv = edge_inv_id

    def _check_caller(self, openreview_client):
        if self.user_id in ANY_VENUE_SUBMITTER_IDS:
            return
        if self.user_id not in openreview_client.get_group(ACTIVE_VENUES_ID).members:
            raise openreview.OpenReviewException(
                'Forbidden: Only venues can request expertise scores. '
                'Impersonate the venue with client.impersonate(venue_id) and try again.'
            )

    def _check_entities(self, openreview_client):
        entities = (self.entityA, self.entityB)
        for entity in entities:
            self._check_sources(entity)
        owners = [self._fetch_owner(openreview_client, entity) for entity in entities]
        if self.user_id in ANY_VENUE_SUBMITTER_IDS or self.user_id in owners:
            return

        owners += [
            self._fetch_invitation_owner(openreview_client, entity['invitation'])
            for entity in entities if 'invitation' in entity
        ]
        if self.user_id in owners or not any(owners):
            return

        raise openreview.OpenReviewException(
            f'Forbidden: Nothing in this request belongs to {self.user_id}. '
            'At least one entity must be a group or papers of the venue making the request.'
        )

    @staticmethod
    def _check_sources(entity):
        for field in ('memberOf', 'reviewerIds', 'id', 'invitation', 'withVenueid', 'submissions'):
            if field in entity and not entity[field]:
                raise openreview.OpenReviewException(f'Bad request: {field} must not be empty')
        # The API reads '.*' as a pattern, and the client returns only the first group that matches it.
        if '.*' in entity.get('memberOf', ''):
            raise openreview.OpenReviewException('Bad request: memberOf must name a single group')

    @staticmethod
    def _fetch_invitation_owner(openreview_client, invitation_id):
        try:
            return openreview_client.get_invitation(invitation_id).domain
        except openreview.OpenReviewException as error:
            # The API only returns an expired invitation to its writers, although its submissions can still be scored.
            if get_api_status(error) in (400, 403, 404):
                return UNKNOWN_OWNER
            raise

    def _fetch_owner(self, openreview_client, entity):
        if 'memberOf' in entity:
            return openreview_client.get_group(entity['memberOf']).domain
        if 'id' in entity:
            return openreview_client.get_note(entity['id']).domain
        if 'withVenueid' in entity:
            # The API reads commas in a venueid as a list and returns the papers of every venue in it.
            venue_ids = entity['withVenueid'].split(',')
            is_own = all(f'{venue_id}/'.startswith(f'{self.user_id}/') for venue_id in venue_ids)
            return self.user_id if is_own else entity['withVenueid']
        return None

    @staticmethod
    def _extract_edge_inv_id(edge_inv):
        edge_inv_id = edge_inv.get('exclusion', {}).get('invitation') or edge_inv.get('invitation')
        if not edge_inv_id:
            raise openreview.OpenReviewException('Bad request: Expertise invitation indicated but ID not provided')
        return edge_inv_id

    @staticmethod
    def _fetch_edge_label(openreview_client, edge_inv_id):
        return openreview_client.get_invitation(edge_inv_id).edit.get('label', {}).get('param', {}).get('enum', ['Include'])[0]

    def to_json(self):
        body = {
            'name': self.name,
            'entityA': self.entityA,
            'entityB': self.entityB,
        }

        if len(self.model.keys()) > 0:
            body['model'] = self.model
        if hasattr(self, 'dataset'):
            if len(self.dataset.keys()) > 0:
                body['dataset'] = self.dataset

        return body
    
    @staticmethod
    def extract_from_entity(
        entity,
        get_value=False,
        get_prefix=False,
        return_as_list=False,
        separator=':'
    ):
        if not get_value and not get_prefix and not return_as_list:
            raise ValueError("At least one of get_value get_prefix must be True")
        if get_value and get_prefix:
            raise ValueError("Cannot set both get_value and get_prefix to True")
        
        entity_type = entity.get('type', None)
        if entity_type is None:
            raise openreview.OpenReviewException("'type' is required for Entity objects")
        
        all_values = []
        
        if entity_type == 'Group':
            if 'memberOf' in entity:
                if return_as_list:
                    all_values.append(entity['memberOf'])
                else:
                    return entity['memberOf']
            if 'reviewerIds' in entity:
                ## no option, actual data is too large
                if return_as_list:
                    all_values.append(
                        f"reviewers{separator}{len(entity['reviewerIds'])}"
                    )
                else:
                    return f"reviewers{separator}{len(entity['reviewerIds'])}"
            if not 'memberOf' in entity and not 'reviewerIds' in entity:
                if return_as_list:
                    all_values.append('unknownGroup')
                else:
                    return 'unknownGroup'
        elif entity_type == 'Note':
            if 'id' in entity:
                if get_value:
                    if return_as_list:
                        all_values.append(entity['id'])
                    else:
                        return entity['id']
                elif get_prefix:
                    if return_as_list:
                        all_values.append(f"pid-{entity['id']}")
                    else:
                        return f"pid-{entity['id']}"
            if 'invitation' in entity:
                if get_value:
                    if return_as_list:
                        all_values.append(entity['invitation'])
                    else:
                        return entity['invitation']
                elif get_prefix:
                    if return_as_list:
                        all_values.append('inv')
                    else:
                        return 'inv'
            if 'withVenueid' in entity:
                if get_value:
                    if return_as_list:
                        all_values.append(entity['withVenueid'])
                    else:
                        return entity['withVenueid']
                elif get_prefix:
                    if return_as_list:
                        all_values.append('venueid')
                    else:
                        return 'venueid'
            if 'withContent' in entity and entity.get('withContent') and return_as_list:
                if get_value:
                    for key, value in entity.get('withContent', {}).items():
                        all_values.append(f"{key}:{value}")
                elif get_prefix:
                    all_values.append('withContent')
            if 'submissions' in entity:
                ## no option, actual data is too large
                if return_as_list:
                    all_values.append(
                        f"submissions{separator}{len(entity['submissions'])}"
                    )
                else:
                    return f"submissions{separator}{len(entity['submissions'])}"
            if not ('id' in entity or \
                    'invitation' in entity or \
                    'withVenueid' in entity or \
                    'submissions' in entity
                ):
                if return_as_list:
                    all_values.append('unknownNote')
                else:
                    return 'unknownNote'
                
        return all_values
        

class JobConfig(object):
    """
    Helps translate fields from API requests to fields usable by the expertise system
    """
    def __init__(self,
        name=None,
        user_id=None,
        job_id=None,
        cloud_id=None,
        baseurl=None,
        baseurl_v2=None,
        job_dir=None,
        cdate=None,
        mdate=None,
        match_group=None,
        match_paper_invitation=None,
        match_paper_venueid=None,
        match_paper_id=None,
        match_paper_content=None,
        match_provided_submissions=None,
        alternate_match_group=None,
        reviewer_ids=None,
        dataset=None,
        model=None,
        exclusion_inv=None,
        inclusion_inv=None,
        alternate_exclusion_inv=None,
        alternate_inclusion_inv=None,
        paper_invitation=None,
        paper_venueid=None,
        paper_content=None,
        paper_id=None,
        provided_submissions=None,
        model_params=None,
        machine_type=None,
        cloud_region=None,
        regions=None):
        
        self.name = name
        self.user_id = user_id
        self.job_id = job_id
        self.cloud_id = cloud_id
        self.baseurl = baseurl
        self.baseurl_v2 = baseurl_v2
        self.job_dir = job_dir
        self.cdate = cdate
        self.mdate = mdate
        self.match_group = match_group
        self.match_paper_invitation = match_paper_invitation
        self.match_paper_venueid = match_paper_venueid
        self.match_paper_id = match_paper_id
        self.match_paper_content = match_paper_content
        self.match_provided_submissions = match_provided_submissions
        self.alternate_match_group = alternate_match_group
        self.reviewer_ids = reviewer_ids
        self.dataset = dataset
        self.model = model
        self.exclusion_inv = exclusion_inv
        self.inclusion_inv = inclusion_inv
        self.alternate_exclusion_inv = alternate_exclusion_inv
        self.alternate_inclusion_inv = alternate_inclusion_inv
        self.paper_invitation = paper_invitation
        self.paper_venueid = paper_venueid
        self.paper_content = paper_content
        self.paper_id = paper_id
        self.provided_submissions = provided_submissions
        self.model_params = model_params
        self.machine_type = machine_type
        self.cloud_region = cloud_region
        self.regions = regions

        self.api_request = None

    def to_json(self):
        # baseurl / baseurl_v2 deliberately omitted: runtime-only fields the
        # worker uses to construct the OpenReview client for dataset creation;
        # never consumed by anything reading job_config.json from disk/GCS.
        json_keys = [
            'name',
            'user_id',
            'job_id',
            'cloud_id',
            'job_dir',
            'cdate',
            'mdate',
            'match_group',
            'match_paper_invitation',
            'match_paper_venueid',
            'match_paper_id',
            'match_paper_content',
            'alternate_match_group',
            'reviewer_ids',
            'match_provided_submissions',
            'provided_submissions',
            'dataset',
            'model',
            'exclusion_inv',
            'inclusion_inv',
            'alternate_exclusion_inv',
            'alternate_inclusion_inv',
            'paper_invitation',
            'paper_venueid',
            'paper_content',
            'paper_id',
            'model_params',
            'machine_type',
            'cloud_region',
            'regions'
        ]


        # Build the JSON dictionary using getattr to fetch values.
        body = {}
        for key in json_keys:
            value = getattr(self, key, None)
            if value is not None:
                body[key] = value

        return body

    def from_request(api_request: APIRequest,
        job_id=None,
        starting_config = {},
        server_config = {},
        working_dir = None):
        """
        Sets default fields from the starting_config and attempts to override from api_request fields
        """
        def _camel_to_snake(camel_str):
            camel_str = re.sub('(.)([A-Z][a-z]+)', r'\1_\2', camel_str)
            return re.sub('([a-z0-9])([A-Z])', r'\1_\2', camel_str).lower()

        def _populate_note_fields(entity, config, paper_paper_scoring=False):
            inv, id, venueid, content, submissions = entity.get('invitation', None), entity.get('id', None), entity.get('withVenueid', None), entity.get('withContent', None), entity.get('submissions', None)

            if paper_paper_scoring:
                if inv:
                    config.match_paper_invitation = inv
                if id:
                    config.match_paper_id = id
                if venueid:
                    config.match_paper_venueid = venueid
                if content:
                    config.match_paper_content = content
                if submissions:
                    config.match_provided_submissions = submissions
            else:
                if inv:
                    config.paper_invitation = inv
                if id:
                    config.paper_id = id
                if venueid:
                    config.paper_venueid = venueid
                if content:
                    config.paper_content = content
                if submissions:
                    config.provided_submissions = submissions

        config = JobConfig()

        # Set metadata fields from request
        config.name = api_request.name
        # user_id is resolved by APIRequest.validate(client); no remote call here.
        config.user_id = api_request.user_id
        config.job_id = generate_job_id() if job_id is None else job_id
        config.baseurl_v2 = server_config['OPENREVIEW_BASEURL_V2']
        config.api_request = api_request    
        
        # Permission check (machine_type only for superusers) lives in
        # APIRequest.validate(client) — from_request is pure transformation.
        config.machine_type = api_request.machine_type
        config.regions = api_request.regions

        root_dir = os.path.join(working_dir, config.job_id)
        config.job_dir = root_dir
        config.cdate = int(time.time() * 1000)
        config.mdate = config.cdate

        # Handle Group cases
        config.match_group = starting_config.get('match_group', None)
        config.alternate_match_group = starting_config.get('alternate_match_group', None)
        config.inclusion_inv = None
        config.exclusion_inv = None
        config.alternate_inclusion_inv = None
        config.alternate_exclusion_inv = None

        # TODO: Need new keyword

        # Edge-invitation labels are resolved by APIRequest.validate(client);
        # we just copy the resolved fields onto the JobConfig here.
        if api_request.entityA['type'] == 'Group':
            if 'memberOf' in api_request.entityA:
                config.match_group = [api_request.entityA['memberOf']]
            elif 'reviewerIds' in api_request.entityA:
                config.reviewer_ids = api_request.entityA['reviewerIds']
            config.inclusion_inv = api_request.inclusion_inv
            config.exclusion_inv = api_request.exclusion_inv

        if api_request.entityB['type'] == 'Group':
            config.alternate_match_group = [api_request.entityB['memberOf']]
            config.alternate_inclusion_inv = api_request.alternate_inclusion_inv
            config.alternate_exclusion_inv = api_request.alternate_exclusion_inv

        # Handle Note cases
        config.paper_invitation = None
        config.paper_id = None

        if api_request.entityA['type'] == 'Note':
            _populate_note_fields(api_request.entityA, config)

        if api_request.entityB['type'] == 'Note':
            if api_request.entityA['type'] == 'Note':
                _populate_note_fields(api_request.entityB, config, paper_paper_scoring=True)
            else:
                _populate_note_fields(api_request.entityB, config)

        # Validate that other paper fields are none if an alternate match group is present
        if config.alternate_match_group is not None and (config.paper_id is not None or config.paper_invitation is not None):
            raise openreview.OpenReviewException('Bad request: Cannot provide paper id/invitation and alternate match group')

        # Load optional dataset params from default config
        allowed_dataset_params = [
            'minimumPubDate',
            'topRecentPubs',
            'weightSpecification'
        ]
        config.dataset = deepcopy(starting_config.get('dataset', {}))
        config.dataset['directory'] = root_dir

        # Attempt to load any API request dataset params
        dataset_params = api_request.dataset
        if dataset_params:
            for param in dataset_params.keys():
                # Handle general case
                if param not in allowed_dataset_params:
                    raise openreview.OpenReviewException(f"Bad request: unexpected fields in model: {[param]}")
                
                # Validate weightSpecification
                if param == 'weightSpecification':
                    ModelConfig.validate_weight_specification(config.dataset)

                snake_param = _camel_to_snake(param)
                config.dataset[snake_param] = dataset_params[param]

        # Load optional model params from default config
        path_fields = ['work_dir', 'scores_path', 'publications_path', 'submissions_path']
        allowed_model_params = [
            'name',
            'sparseValue',
            'useTitle',
            'useAbstract',
            'scoreComputation',
            'skipSpecter',
            'useCuda',
            'percentileSelect',
            'normalizeScores'
        ]
        config.model = deepcopy(starting_config.get('model', None))
        model_params = deepcopy(starting_config.get('model_params', {}))
        config.model_params = {}
        config.model_params['use_title'] = model_params.get('use_title', None)
        config.model_params['use_abstract'] = model_params.get('use_abstract', None)
        config.model_params['average_score'] = model_params.get('average_score', None)
        config.model_params['max_score'] = model_params.get('max_score', None)
        config.model_params['skip_specter'] = model_params.get('skip_specter', None)
        config.model_params['specter_batch_size'] = model_params.get('specter_batch_size', 16)
        config.model_params['mfr_batch_size'] = model_params.get('mfr_batch_size', 50)
        config.model_params['sparse_value'] = model_params.get('sparse_value', 400)
        config.model_params['use_cuda'] = model_params.get('use_cuda', False)
        config.model_params['use_redis'] = model_params.get('use_redis', False)
        config.model_params['percentile_select'] = model_params.get('percentile_select', None)
        config.model_params['normalize_scores'] = model_params.get('normalize_scores', True)
        # Attempt to load any API request model params
        api_model = api_request.model
        if api_model:
            for param in api_model.keys():
                # Handle special cases
                if param == 'scoreComputation':
                    compute_with = api_model.get('scoreComputation', None)
                    if compute_with == 'max':
                        config.model_params['max_score'] = True
                        config.model_params['average_score'] = False
                    elif compute_with == 'avg':
                        config.model_params['max_score'] = False
                        config.model_params['average_score'] = True
                    else:
                        raise openreview.OpenReviewException("Bad request: invalid value in field 'scoreComputation' in 'model' object")
                    continue

                if param == 'name':
                    config.model = api_model.get('name', config.model)
                
                # Handle general case
                if param not in allowed_model_params:
                    raise openreview.OpenReviewException(f"Bad request: unexpected fields in model: {[param]}")

                snake_param = _camel_to_snake(param)
                config.model_params[snake_param] = api_model[param]

        # sparse_value is a required field with a default; validate it's a
        # positive integer so downstream code can rely on > 0 without
        # defensive checks.
        sparse_value = config.model_params.get('sparse_value')
        if not isinstance(sparse_value, int) or sparse_value <= 0:
            raise openreview.OpenReviewException(
                f"Bad request: 'sparseValue' must be a positive integer, got {sparse_value!r}"
            )

        # Set server-side path fields
        for field in path_fields:
            config.model_params[field] = root_dir

        # Infer compute_paper_paper from two Note entities
        valid_paper_paper_models = ['specter', 'specter2', 'scincl', 'specter2+scincl']
        config.model_params['compute_paper_paper'] = False
        if api_request.entityA['type'] == 'Note' and api_request.entityB['type'] == 'Note':
            if config.model not in valid_paper_paper_models:
                raise openreview.OpenReviewException(f"Bad request: model {config.model} does not support paper-paper scoring")
            config.model_params['compute_paper_paper'] = True

        if 'specter' in config.model:
            config.model_params['specter_dir'] = server_config['SPECTER_DIR']
        if 'mfr' in config.model:
            config.model_params['mfr_feature_vocab_file'] = server_config['MFR_VOCAB_DIR']
            config.model_params['mfr_checkpoint_dir'] = server_config['MFR_CHECKPOINT_DIR']

        # Add validation for model type and weightSpecification
        if config.dataset and 'weight_specification' in config.dataset:
            if config.model != 'specter2+scincl':
                raise openreview.OpenReviewException(f"Bad request: model {config.model} does not support weighting by venue")

        return config
    
    def from_json(job_config):
        config = JobConfig(
            name = job_config.get('name'),
            user_id = job_config.get('user_id'),
            job_id = job_config.get('job_id'),
            cloud_id = job_config.get('cloud_id'),
            job_dir = job_config.get('job_dir'),
            cdate = job_config.get('cdate'),
            mdate = job_config.get('mdate'),
            match_group = job_config.get('match_group'),
            match_paper_invitation = job_config.get('match_paper_invitation'),
            match_paper_venueid = job_config.get('match_paper_venueid'),
            match_paper_id = job_config.get('match_paper_id'),
            match_paper_content = job_config.get('match_paper_content'),
            alternate_match_group=job_config.get('alternate_match_group'),
            reviewer_ids=job_config.get('reviewer_ids'),
            match_provided_submissions=job_config.get('match_provided_submissions'),
            dataset = job_config.get('dataset'),
            model = job_config.get('model'),
            exclusion_inv = job_config.get('exclusion_inv'),
            inclusion_inv = job_config.get('inclusion_inv'),
            alternate_exclusion_inv = job_config.get('alternate_exclusion_inv'),
            alternate_inclusion_inv = job_config.get('alternate_inclusion_inv'),
            paper_invitation = job_config.get('paper_invitation'),
            paper_venueid = job_config.get('paper_venueid'),
            paper_content = job_config.get('paper_content'),
            paper_id = job_config.get('paper_id'),
            provided_submissions = job_config.get('provided_submissions'),
            model_params = job_config.get('model_params'),
            machine_type=job_config.get('machine_type'),
            cloud_region=job_config.get('cloud_region'),
            regions=job_config.get('regions')
        )
        return config

class GCPInterface(object):
    """
    Provides an interface to GCP for requesting, monitoring and managing expertise jobs
    """

    GCS_STATE_TO_JOB_STATE = {
        PipelineState.PIPELINE_STATE_PENDING: JobStatus.INITIALIZED,
        PipelineState.PIPELINE_STATE_QUEUED: JobStatus.QUEUED,
        PipelineState.PIPELINE_STATE_RUNNING: JobStatus.RUN_EXPERTISE,
        PipelineState.PIPELINE_STATE_SUCCEEDED: JobStatus.COMPLETED,
        PipelineState.PIPELINE_STATE_FAILED: JobStatus.ERROR,
        PipelineState.PIPELINE_STATE_CANCELLED: JobStatus.ERROR,
    }

    def __init__(
        self,
        config=None,
        project_id=None,
        project_number=None,
        region=None,
        pipeline_root=None,
        pipeline_name=None,
        pipeline_repo=None,
        bucket_name=None,
        jobs_folder=None,
        service_label=None,
        pipeline_tag='latest',
        logger=None,
        gcs_client=None,
        service_account=None
    ):

        if config is not None:
            self.project_id = config['GCP_PROJECT_ID']
            self.project_number = config['GCP_PROJECT_NUMBER']
            self.region = config.get('GCP_REGION') or next(iter(config.get('GCP_REGIONS') or []), None)
            self.pipeline_root = config['GCP_PIPELINE_ROOT']
            self.pipeline_name = config['GCP_PIPELINE_NAME']
            self.pipeline_repo = config['GCP_PIPELINE_REPO']
            self.pipeline_tag = config['GCP_PIPELINE_TAG']
            self.kfp_region = config.get('GCP_KFP_REGION', 'us-central1')
            self.bucket_name = config['GCP_BUCKET_NAME']
            self.jobs_folder = config['GCP_JOBS_FOLDER']
            self.service_label = config['GCP_SERVICE_LABEL']
            self.service_account = config.get('GCP_SERVICE_ACCOUNT')
            self.url_signer_service_account = config.get('GCP_URL_SIGNER_SERVICE_ACCOUNT')
            # Per-tier pipeline names derived from base name + machine tier suffix
            self.pipeline_name_by_tier = {
                config.get('SMALL_NAME', 'small'):  f"{self.pipeline_name}-{config.get('SMALL_NAME', 'small')}",
                config.get('MEDIUM_NAME', 'medium'): f"{self.pipeline_name}-{config.get('MEDIUM_NAME', 'medium')}",
                config.get('LARGE_NAME', 'large'):  f"{self.pipeline_name}-{config.get('LARGE_NAME', 'large')}",
            }
        else:
            self.project_id = project_id
            self.project_number = project_number
            self.region = region
            self.pipeline_root = pipeline_root
            self.pipeline_name = pipeline_name
            self.pipeline_repo = pipeline_repo
            self.pipeline_tag = pipeline_tag
            self.kfp_region = 'us-central1'
            self.bucket_name = bucket_name
            self.jobs_folder = jobs_folder
            self.service_label = service_label
            self.service_account = service_account
            self.url_signer_service_account = None
            self.pipeline_name_by_tier = {}
        required_fields = [
            self.project_id,
            self.project_number,
            self.region,
            self.pipeline_root,
            self.pipeline_name,
            self.pipeline_repo,
            self.pipeline_tag,
            self.bucket_name,
            self.jobs_folder,
            self.service_label
        ]
        
        self.request_fname = "request.json"
        if logger is None:
            logger = logging.getLogger(__name__)
            logger.setLevel(logging.INFO)
            handler = logging.StreamHandler()
            handler.setLevel(logging.INFO)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        self.logger = logger
        
        if not any(field is None for field in required_fields):
            # Only init AIP if all fields are present to access the project
            self.logger.info(f"Init AIPlatform with project {self.project_id} and region {self.region}")
            aip.init(
                project=self.project_id,
                location=self.region
            )

        self.logger.info(f"Init GCS client with project {self.project_id}")
        self.gcs_client = gcs_client or storage.Client(
            project=self.project_id
        )
        self.logger.info(f"Get bucket {self.bucket_name}")
        self.bucket = self.gcs_client.bucket(self.bucket_name)

    def _resolve_job_status(self, job_id, job):
        descriptions = JobDescription.VALS.value
        status = GCPInterface.GCS_STATE_TO_JOB_STATE.get(job.state, JobStatus.ERROR)
        description = descriptions[status]

        if status != JobStatus.ERROR:
            return status, description, None
        top_error = getattr(job, 'error', None)
        if top_error and top_error.message:
            description = top_error.message
        error_code = None
        try:
            for task in getattr(job, 'task_details', []) or []:
                if task.state == PipelineTaskDetail.State.FAILED:
                    task_error = getattr(task, 'error', None)
                    if task_error and task_error.message:
                        error_code = task_error.code
                        if description == descriptions[status]:
                            description = task_error.message
                        else:
                            description = f"{description} | {task_error.message}"
        except Exception:
            pass
        try:
            error_message = self.bucket.blob(f"{self.jobs_folder}/{job_id}/error.json").download_as_string()
            if error_message:
                error_data = json.loads(error_message)
                description = error_data.get('error', descriptions[status])
                if error_data.get('expected', False):
                    status = JobStatus.DATA_ERROR
        except Exception:
            pass
        return status, description, error_code

    def _generate_vertex_prefix(api_request):
        group_entity = None
        key = f"{api_request.entityA['type']}-{api_request.entityB['type']}"
        if api_request.entityA['type'] == 'Group':
            group_entity = api_request.entityA
        elif api_request.entityB['type'] == 'Group':
            group_entity = api_request.entityB

        # Handle group-group request
        if key == 'Group-Group':
            return f"group-{api_request.entityA['memberOf']}"
        
        elif key == 'Group-Note' or key == 'Note-Group':
            note_entity = api_request.entityA if api_request.entityA['type'] == 'Note' else api_request.entityB
            group_entity = api_request.entityA if api_request.entityA['type'] == 'Group' else api_request.entityB

            note_value = APIRequest.extract_from_entity(
                note_entity,
                get_prefix=True,
                separator='-'
            )
            grp_value = APIRequest.extract_from_entity(
                group_entity,
                get_prefix=True,
                separator='-'
            )

            return f"{note_value}-{grp_value}"
            
        elif key == 'Note-Note':
            match_note_entity = api_request.entityA
            submission_note_entity = api_request.entityB

            match_note_value = APIRequest.extract_from_entity(
                match_note_entity,
                get_value=True,
                separator='-'
            )
            submission_note_value = APIRequest.extract_from_entity(
                submission_note_entity,
                get_value=True,
                separator='-'
            )

            return f"{match_note_value}-{submission_note_value}"

    def upload_dataset(self, config, vertex_id=None):
        """Package dataset files from config.job_dir into a single tarball and upload to GCS.

        Returns the full GCS path to the uploaded tarball.
        """
        job_dir = config.job_dir
        folder_name = vertex_id if vertex_id else config.job_id
        job_root_path = f"{self.jobs_folder}/{folder_name}"
        folder_path = f"{job_root_path}/dataset"
        blob_name = f"{folder_path}/dataset.tar.gz"
        dataset_gcs_path = f"gs://{self.bucket_name}/{blob_name}"

        dataset_items = ['archives', 'submissions', 'submissions.json', 'metadata.json', 'publications_by_profile_id.json']
        items_to_pack = [
            item for item in dataset_items
            if os.path.exists(os.path.join(job_dir, item))
        ]

        if not items_to_pack:
            raise ExpectedDataError(f"No dataset items found in {job_dir}")

        with tempfile.NamedTemporaryFile(suffix='.tar.gz', delete=False) as tmp:
            tarball_path = tmp.name
        try:
            with tarfile.open(tarball_path, 'w:gz') as tar:
                for item in items_to_pack:
                    tar.add(os.path.join(job_dir, item), arcname=item)
            self.bucket.blob(blob_name).upload_from_filename(tarball_path)
            self.logger.info(f"Uploaded dataset tarball to {dataset_gcs_path}")

            for item in items_to_pack:
                path = os.path.join(job_dir, item)
                if os.path.isdir(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)
        finally:
            if os.path.exists(tarball_path):
                os.remove(tarball_path)

        return dataset_gcs_path

    def find_recent_venue_jobs(self, venue_key, since_ms, limit, exclude_cloud_id=None):
        """Return cloud_ids for past completed jobs that match venue_key, newest first.

        Discovery uses two filters:
          1. cheap: parse the trailing ms-timestamp off each cloud_id and drop
             anything older than since_ms.
          2. authoritative: read each surviving cloud_id's request.json and
             match the extracted venue prefix against venue_key.
        """
        if not venue_key or limit <= 0:
            return []

        prefix = f"{self.jobs_folder}/"
        iterator = self.bucket.list_blobs(prefix=prefix, delimiter='/')
        # Consume the iterator to populate .prefixes; google-cloud-storage
        # populates this attribute as a side effect of iteration.
        for _ in iterator:
            pass
        candidates = []
        for sub_prefix in (iterator.prefixes or []):
            cloud_id = sub_prefix[len(prefix):].rstrip('/')
            if not cloud_id or cloud_id == exclude_cloud_id:
                continue
            ts = parse_cloud_id_timestamp(cloud_id)
            if ts is None or ts < since_ms:
                continue
            candidates.append((ts, cloud_id))

        if not candidates:
            return []

        # Read newest candidates first; stop once we have `limit` venue matches.
        candidates.sort(key=lambda item: item[0], reverse=True)

        def _read_request(cloud_id):
            blob = self.bucket.blob(f"{prefix}{cloud_id}/{self.request_fname}")
            try:
                return cloud_id, json.loads(blob.download_as_string())
            except Exception:
                return cloud_id, None

        matches = []
        with ThreadPoolExecutor(max_workers=16) as pool:
            futures = {pool.submit(_read_request, cid): (ts, cid) for ts, cid in candidates}
            for future in as_completed(futures):
                ts, cid = futures[future]
                _, req = future.result()
                if not req:
                    continue
                if extract_venue_key(req) == venue_key:
                    matches.append((ts, cid))
        matches.sort(key=lambda item: item[0], reverse=True)
        return [cid for _, cid in matches[:limit]]

    def create_job(self, json_request: dict, job_id: str, user_id: str, machine_type = None, dataset_gcs_path: str = None, vertex_id: str = None, region: str = None):
        def create_folder(bucket_name, folder_path):
            client = storage.Client()
            bucket = client.get_bucket(bucket_name)
            blob = bucket.blob(f"{folder_path}/")
            blob.upload_from_string('')
            self.logger.info(f"Folder '{folder_path}' created in bucket '{bucket_name}'.")

        def create_folder_if_not_exists(bucket_name, folder_path):
            client = storage.Client()
            bucket = client.bucket(bucket_name)

            # Check if the folder exists by listing blobs with a prefix
            blobs = list(bucket.list_blobs(prefix=f"{folder_path}/", max_results=1))
            if not blobs:
                # If the folder doesn't exist, create a "dummy" blob to simulate the folder
                blob = bucket.blob(f"{folder_path}/")
                blob.upload_from_string('')
                self.logger.info(f"Folder '{folder_path}' created in bucket '{bucket_name}'.")

        def write_json_to_gcs(bucket_name, folder_path, file_name, data):
            create_folder_if_not_exists(bucket_name, folder_path)
            client = storage.Client()
            bucket = client.bucket(bucket_name)

            blob = bucket.blob(f"{folder_path}/{file_name}")

            if blob.exists():
                existing = json.loads(blob.download_as_string())
                data['cdate'] = existing.get('cdate', data['cdate'])
                self.logger.info(f"JSON file '{file_name}' already exists at '{folder_path}' in bucket '{bucket_name}'; updating while preserving cdate.")
            blob.upload_from_string(
                data=json.dumps(data),
                content_type="application/json"
            )
            self.logger.info(f"JSON file '{file_name}' written to '{folder_path}' in bucket '{bucket_name}'.")

        api_request = APIRequest({
            'name': json_request['name'],
            'entityA': json_request['entityA'],
            'entityB': json_request['entityB'],
            **{k: json_request[k] for k in ['model', 'dataset', 'machineType'] if json_request.get(k) is not None}
        })
        valid_vertex_id = vertex_id if vertex_id else job_id + '-' + str(int(time.time() * 1000))

        # Use passed region or fall back to primary region
        job_region = region or self.region
        folder_path = f"{self.jobs_folder}/{valid_vertex_id}"
        data = api_request.to_json()

        # Expected fields
        data['name'] = valid_vertex_id

        # The pipeline doesn't authenticate against OpenReview, so we don't
        # ship a token or baseurl. Status checks read user_id/machine_type/cdate
        # from the top of this payload; the rest is the original request shape.
        data['gcs_folder'] = f"gs://{self.bucket_name}/{folder_path}"
        data['machine_type'] = machine_type
        data['user_id'] = user_id
        data['cdate'] = int(time.time() * 1000)
        data['cloud_region'] = job_region

        write_json_to_gcs(self.bucket_name, folder_path, self.request_fname, data)

        # Pass GCS path instead of JSON data to avoid parameter size limits
        gcs_request_path = f"gs://{self.bucket_name}/{folder_path}/{self.request_fname}"

        parameter_values = {
            'gcs_request_path': gcs_request_path,
            'location': job_region,
        }
        if dataset_gcs_path:
            parameter_values['dataset_gcs_path'] = dataset_gcs_path

        # Select the per-tier pipeline; fall back to base name if tier mapping unavailable
        tier_pipeline_name = getattr(self, 'pipeline_name_by_tier', {}).get(machine_type, self.pipeline_name)

        # Build PipelineJob kwargs and parameters
        job = aip.PipelineJob(
            display_name = valid_vertex_id,
            template_path = f"https://{self.kfp_region}-kfp.pkg.dev/{self.project_id}/{self.pipeline_repo}/{tier_pipeline_name}/{self.pipeline_tag}",
            job_id = valid_vertex_id,
            pipeline_root = f"gs://{self.bucket_name}/{self.pipeline_root}",
            parameter_values = parameter_values,
            labels = self.service_label,
            location = job_region)

        job.submit(
            service_account=self.service_account
        )

        return valid_vertex_id

    def get_job_status_by_job_id(self, user_id, config, region=None):
        job_id = config.cloud_id

        if job_id is None:
            raise openreview.OpenReviewException('Cloud job id not found')

        job_blobs = self.bucket.list_blobs(prefix=f"{self.jobs_folder}/{job_id}")
        self.logger.info(f"Searching for job {job_id} | prefix={self.jobs_folder}/{job_id}")
        all_requests = [
            json.loads(blob.download_as_string()) for blob in job_blobs if self.request_fname in blob.name
        ]
        authenticated_requests = [
            req for req in all_requests if user_id == req['user_id'] or user_id in SUPERUSER_IDS
        ]
        if len(all_requests) == 0:
            raise openreview.OpenReviewException('Job not found')
        if len(authenticated_requests) == 0:
            raise openreview.OpenReviewException('Forbidden: Insufficient permissions to access job')
        if len(authenticated_requests) > 1:
            raise openreview.OpenReviewException('Internal Error: Multiple requests found for job')

        request = authenticated_requests[0]
        # Use passed region, or the region stored on the job config, or fall back to primary
        job_region = region or getattr(config, 'cloud_region', None) or self.region
        job = aip.PipelineJob.get(f"projects/{self.project_number}/locations/{job_region}/pipelineJobs/{job_id}")

        status, description, error_code = self._resolve_job_status(job_id, job)

        return {
                'name': job_id,
                'tauthor': user_id,
                'jobId': job_id,
                'status': status,
                'description': description,
                'errorCode': error_code,
                'cdate': request['cdate'],
                'mdate': int(job.update_time.timestamp() * 1000),
                'request': request
            }

    def get_job_status(
        self,
        user_id,
        query_params,
    ):
        # search bucket
        def check_status(status):
            search_status = query_obj.get('status', '')
            return not search_status or status.lower().startswith(search_status.lower())
        
        def check_member(request):
            search_member, memberOf = '', ''
            if 'memberOf' in query_obj.keys():
                memberOf = request.get('entityA', {}).get('memberOf', '') or request.get('entityB', {}).get('memberOf', '')
                search_member = query_obj['memberOf']

            elif 'memberOf' in query_obj.get('entityA', {}).keys():
                memberOf = request.get('entityA', {}).get('memberOf', '')
                search_member = query_obj['entityA']['memberOf']

            elif 'memberOf' in query_obj.get('entityB', {}).keys():
                memberOf = request.get('entityB', {}).get('memberOf', '')
                search_member = query_obj['entityB']['memberOf']
            
            return not search_member or memberOf.lower().startswith(search_member.lower())
        
        def check_invitation(request):
            search_invitation, inv = '', ''
            if 'invitation' in query_obj.keys():
                inv = request.get('entityA', {}).get('invitation', '') or request.get('entityB', {}).get('invitation', '')
                search_invitation = query_obj['invitation']

            elif 'invitation' in query_obj.get('entityA', {}).keys():
                inv = request.get('entityA', {}).get('invitation', '')
                search_invitation = query_obj['entityA']['invitation']

            elif 'invitation' in query_obj.get('entityB', {}).keys():
                inv = request.get('entityB', {}).get('invitation', '')
                search_invitation = query_obj['entityB']['invitation']

            return not search_invitation or inv.lower().startswith(search_invitation.lower())

        def check_paper_id(request):
            search_paper_id, paper_id = '', ''
            if 'id' in query_obj.keys():
                paper_id = request.get('entityA', {}).get('id', '') or request.get('entityB', {}).get('id', '')
                search_paper_id = query_obj['id']

            elif 'id' in query_obj.get('entityA', {}).keys():
                paper_id = request.get('entityA', {}).get('id', '')
                search_paper_id = query_obj['entityA']['id']

            elif 'id' in query_obj.get('entityB', {}).keys():
                paper_id = request.get('entityB', {}).get('id', '')
                search_paper_id = query_obj['entityB']['id']

            return not search_paper_id or paper_id.lower().startswith(search_paper_id.lower())

        def check_all_except_status(request):
            return False not in [
                check_member(request),
                check_invitation(request),
                check_paper_id(request)
            ]

        def check_result(request, status):
            return False not in [
                check_status(status),
                check_member(request),
                check_invitation(request),
                check_paper_id(request)
            ]

        def sanitize(name):
            return name.replace('/', '-').replace(':', '-').replace('_', '-').replace('.', '-').lower()

        def create_bucket_prefixes(params):
            paper_id =  params.get('entityA', {}).get('id', '') or params.get('entityB', {}).get('id', '') or params.get('id', '')
            group_id = params.get('entityA', {}).get('memberOf', '') or params.get('entityB', {}).get('memberOf', '') or params.get('memberOf', '')
            inv = params.get('entityA', {}).get('invitation', '') or params.get('entityB', {}).get('invitation', '') or params.get('invitation', '')
            
            base_prefix = f"{self.jobs_folder}/"
            
            if paper_id:
                raw_prefix = f"pid-{paper_id}-{group_id}"
                sanitized = sanitize(raw_prefix)
                return f"{base_prefix}{sanitized}"
            elif group_id:
                if inv:
                    raw_prefix = f"inv-{group_id}"
                    sanitized = sanitize(raw_prefix)
                    return f"{base_prefix}{sanitized}"
                else:
                    raw_prefix = f"venueid-{group_id}"
                    sanitized = sanitize(raw_prefix)
                    return f"{base_prefix}{sanitized}"
            return base_prefix


        result = {'results': []}
        query_obj = {}
        '''
        {
            'paperId': value,
            'entityA': {
                'id': value
            }
        }
        '''

        for query, value in query_params.items():
            if query.find('.') < 0: ## If no entity, store value
                query_obj[query] = value
            else:
                entity, query_by = query.split('.') ## If entity, store value in entity obj
                if entity not in query_obj.keys():
                    query_obj[entity] = {}
                query_obj[entity][query_by] = value
        self.logger.info(f"Query object: {query_obj}")

        all_requests = []
        prefix = create_bucket_prefixes(query_obj)
        for blob in self.bucket.list_blobs(prefix=prefix):
            if self.request_fname in blob.name:
                all_requests.append(json.loads(blob.download_as_string()))

        authenticated_requests = [
            req for req in all_requests if user_id == req['user_id'] or user_id in SUPERUSER_IDS
        ]
        ## Shortlist by all but status
        shortlist = []
        for request in authenticated_requests:
            if check_all_except_status(request):
                shortlist.append(request)

        # If none shortlisted, search all requests anyway
        if len(shortlist) == 0:
            shortlist = authenticated_requests

        for request in shortlist:
            request_name = request['name']
            try:
                # Use cloud_region from request if available, else primary region
                job_region = request.get('cloud_region') or self.region
                job = aip.PipelineJob.get(f"projects/{self.project_number}/locations/{job_region}/pipelineJobs/{request_name}")
            except Exception as e:
                if '404' in str(e):
                    self.logger.info(f"No pipeline for job {request_name}")
                    continue
                else:
                    raise e

            status, description, error_code = self._resolve_job_status(request_name, job)

            if check_result(request, status):
                result['results'].append(
                    {
                        'name': request_name,
                        'tauthor': user_id,
                        'jobId': request_name,
                        'status': status,
                        'description': description,
                        'errorCode': error_code,
                        'cdate': request['cdate'],
                        'mdate': int(job.update_time.timestamp() * 1000),
                        'request': request
                    }
                )
        return result

    def get_job_results(self, user_id, job_id, delete_on_get=False):

        def _get_scores_and_metadata_streaming(all_blobs, job_id, group_group_matching, paper_paper_matching):
            """
            Extracts the scores and metadata from the GCS bucket and returns a generator that yields
            chunks of results to enable streaming

            :param all_blobs: A list of all blobs for a given job
            :type all_blobs: list
            :param job_id: Unique job ID
            :type job_id: str

            :returns generator: A generator that yields chunks of scores and finally the metadata
            """
            metadata_files = [
                blob for blob in all_blobs if 'metadata.json' in blob.name and 'dataset/' not in blob.name
            ]
            score_files = [
                blob for blob in all_blobs
                if blob.name.endswith('scores.csv') or blob.name.endswith('scores_sparse.csv')
                or blob.name.endswith('scores.jsonl') or blob.name.endswith('scores_sparse.jsonl')
            ]

            if len(metadata_files) != 1:
                raise openreview.OpenReviewException(f"Internal Error: incorrect metadata files found expected [1] found {len(metadata_files)}")
            if len(score_files) < 1 or len(score_files) > 2:
                raise openreview.OpenReviewException(f"Internal Error: incorrect score files found expected [1, 2] found {len(score_files)}")

            # First yield the metadata
            metadata = json.loads(metadata_files[0].download_as_string())
            yield {'metadata': metadata, 'results': []}

            # Helper function to stream scores from a blob file.
            #
            # - New CSV format: rows are in the model's natural order:
            #   [test_id, reviewer_id, score] for mixed matching, or
            #   [test_id, train_id, score] for symmetric matching. The
            #   entityA/entityB swap mirrors the local service:
            #     symmetric  -> {entityA: row[0], entityB: row[1]}
            #     mixed      -> {entityB: row[0], entityA: row[1]}
            #
            # - Legacy JSONL format (in-flight jobs from before the CSV
            #   migration): the entityA/entityB swap was already done at
            #   upload time, so each line is consumed as-is.
            def stream_score_file(blob):
                is_csv = blob.name.endswith('.csv')
                downloader = blob.open('r')
                results_chunk = []
                chunk_size = 1000

                if is_csv:
                    reader = csv.reader(downloader)
                    for row in reader:
                        if not row:
                            continue
                        if group_group_matching or paper_paper_matching:
                            obj = {'entityA': row[0], 'entityB': row[1], 'score': float(row[2])}
                        else:
                            obj = {'entityB': row[0], 'entityA': row[1], 'score': float(row[2])}
                        results_chunk.append(obj)
                        if len(results_chunk) >= chunk_size:
                            yield {'results': results_chunk, 'metadata': None}
                            results_chunk = []
                else:
                    chunk = downloader.readline()
                    while chunk:
                        if isinstance(chunk, bytes):
                            chunk = chunk.decode('utf-8')
                        if chunk.strip():
                            results_chunk.append(json.loads(chunk.strip()))
                        if len(results_chunk) >= chunk_size:
                            yield {'results': results_chunk, 'metadata': None}
                            results_chunk = []
                        chunk = downloader.readline()

                if results_chunk:
                    yield {'results': results_chunk, 'metadata': None}

                downloader.close()

            # Determine whether to use sparse or non-sparse score files
            sparse_score_files = [
                blob for blob in score_files if 'sparse' in blob.name
            ]

            # Then stream the scores
            if len(sparse_score_files) == 1:
                yield from stream_score_file(sparse_score_files[0])
            else:
                non_sparse_score_files = [
                    blob for blob in score_files if 'sparse' not in blob.name
                ]
                if len(non_sparse_score_files) != 1:
                    raise openreview.OpenReviewException(f"Internal Error: incorrect non-sparse score files found expected [1] found {len(non_sparse_score_files)}")

                yield from stream_score_file(non_sparse_score_files[0])

        # Main function implementation
        job_blobs = list(self.bucket.list_blobs(prefix=f"{self.jobs_folder}/{job_id}/"))
        self.logger.info(f"Searching for job {job_id} | prefix={self.jobs_folder}/{job_id}/")
        self.logger.info(f"Found {len(job_blobs)} blobs")
        all_requests = [
            json.loads(blob.download_as_string()) for blob in job_blobs if self.request_fname in blob.name
        ]
        authenticated_requests = [
            req for req in all_requests if user_id == req['user_id'] or user_id in SUPERUSER_IDS
        ]
        if len(all_requests) == 0:
            raise openreview.OpenReviewException('Job not found')
        if len(authenticated_requests) == 0:
            raise openreview.OpenReviewException('Forbidden: Insufficient permissions to access job')
        if len(authenticated_requests) > 1:
            raise openreview.OpenReviewException('Internal Error: Multiple requests found for job')

        # Matching type drives the entityA/entityB column mapping for new CSV
        # blobs (legacy JSONL blobs already have it baked in).
        api_request = authenticated_requests[0]
        entityA_type = api_request.get('entityA', {}).get('type', '')
        entityB_type = api_request.get('entityB', {}).get('type', '')
        group_group_matching = entityA_type == 'Group' and entityB_type == 'Group'
        paper_paper_matching = entityA_type == 'Note' and entityB_type == 'Note'

        return _get_scores_and_metadata_streaming(job_blobs, job_id, group_group_matching, paper_paper_matching)

    def _select_score_blob(self, job_blobs, sparse=False, group_group_matching=False):
        """Return the single results blob for a job in the requested format.

        For group-group jobs requesting the full matrix, prefer the aggregated
        profile-profile `_group.pt` matrix over the raw per-paper `.pt` matrix,
        because the latter has paper IDs on one axis and is not the result
        users expect for a group-group job.
        """
        if sparse:
            suffix = 'scores_sparse'
            score_files = [
                blob for blob in job_blobs
                if blob.name.endswith(f'{suffix}.csv') or blob.name.endswith(f'{suffix}.jsonl')
            ]
        else:
            # Full matrix: prefer dense CSV/JSONL if present.
            score_files = [
                blob for blob in job_blobs
                if blob.name.endswith('scores.csv') or blob.name.endswith('scores.jsonl')
            ]
            if not score_files:
                # For group-group jobs, the aggregated profile-profile matrix is
                # the meaningful full result. Fall back to the raw per-paper
                # matrix only when the aggregated one is not present.
                if group_group_matching:
                    group_matrix_files = [
                        blob for blob in job_blobs
                        if blob.name.endswith('_group.pt')
                    ]
                    if len(group_matrix_files) == 1:
                        return group_matrix_files[0]
                    if len(group_matrix_files) > 1:
                        raise openreview.OpenReviewException(
                            f'Internal Error: multiple group matrix files found expected [1] found {len(group_matrix_files)}'
                        )
                matrix_files = [
                    blob for blob in job_blobs
                    if blob.name.endswith('.pt')
                ]
                if len(matrix_files) == 1:
                    return matrix_files[0]
                if len(matrix_files) > 1:
                    raise openreview.OpenReviewException(
                        f'Internal Error: multiple matrix files found expected [1] found {len(matrix_files)}'
                    )

        if len(score_files) != 1:
            target = 'sparse' if sparse else 'full'
            raise openreview.OpenReviewException(
                f'Internal Error: incorrect {target} score files found expected [1] found {len(score_files)}'
            )
        return score_files[0]

    def sign_url(self, bucket_name, blob_name):
        """Generate a V4 signed URL for a GCS blob.

        Uses service account impersonation so the URL is signed by
        GCP_URL_SIGNER_SERVICE_ACCOUNT rather than the runtime identity,
        which on GCE only carries a token and cannot sign directly.
        """
        if not self.url_signer_service_account:
            raise openreview.OpenReviewException(
                'Signed URLs are not configured: GCP_URL_SIGNER_SERVICE_ACCOUNT is not set'
            )

        source_credentials, project = google_auth_default()
        # The impersonation token only needs to live long enough to sign the URL;
        # it is independent of the signed URL's expiration.
        target_credentials = ImpersonatedCredentials(
            source_credentials=source_credentials,
            target_principal=self.url_signer_service_account,
            target_scopes=['https://www.googleapis.com/auth/cloud-platform'],
            lifetime=300,
        )
        client = storage.Client(credentials=target_credentials, project=project)
        blob = client.bucket(bucket_name).blob(blob_name)
        return blob.generate_signed_url(
            version='v4',
            expiration=datetime.timedelta(minutes=5),
            method='GET',
        )

    def get_job_results_signed_url(self, user_id, job_id, sparse=False):
        """Return a signed URL for the results file of a cloud job.

        The caller must be the job owner or a superuser. The URL is signed
        for the full results (`scores.csv` or the `.pt` matrix) by default;
        pass sparse=True for `scores_sparse.csv`.
        """
        job_blobs = list(self.bucket.list_blobs(prefix=f"{self.jobs_folder}/{job_id}/"))
        self.logger.info(f"Searching for signed URL job {job_id} | prefix={self.jobs_folder}/{job_id}/")
        all_requests = [
            json.loads(blob.download_as_string()) for blob in job_blobs if self.request_fname in blob.name
        ]
        authenticated_requests = [
            req for req in all_requests if user_id == req['user_id'] or user_id in SUPERUSER_IDS
        ]
        if len(all_requests) == 0:
            raise openreview.OpenReviewException('Job not found')
        if len(authenticated_requests) == 0:
            raise openreview.OpenReviewException('Forbidden: Insufficient permissions to access job')
        if len(authenticated_requests) > 1:
            raise openreview.OpenReviewException('Internal Error: Multiple requests found for job')

        # Matching type drives which full matrix blob is meaningful for the user.
        api_request = authenticated_requests[0]
        entityA_type = api_request.get('entityA', {}).get('type', '')
        entityB_type = api_request.get('entityB', {}).get('type', '')
        group_group_matching = entityA_type == 'Group' and entityB_type == 'Group'

        target_blob = self._select_score_blob(job_blobs, sparse=sparse, group_group_matching=group_group_matching)
        return self.sign_url(self.bucket_name, target_blob.name)

    def get_job_metadata(self, user_id, job_id):
        """
        Returns the dataset metadata dict for a job (submission/archive counts,
        missing profiles and publications). Excludes the metadata.json packed
        inside dataset/ — that one is part of the input artifact, not the
        post-pipeline output.
        """
        job_blobs = list(self.bucket.list_blobs(prefix=f"{self.jobs_folder}/{job_id}/"))
        self.logger.info(f"Searching for job {job_id} metadata | prefix={self.jobs_folder}/{job_id}/")
        all_requests = [
            json.loads(blob.download_as_string()) for blob in job_blobs if self.request_fname in blob.name
        ]
        authenticated_requests = [
            req for req in all_requests if user_id == req['user_id'] or user_id in SUPERUSER_IDS
        ]
        if len(all_requests) == 0:
            raise openreview.OpenReviewException('Job not found')
        if len(authenticated_requests) == 0:
            raise openreview.OpenReviewException('Forbidden: Insufficient permissions to access job')
        if len(authenticated_requests) > 1:
            raise openreview.OpenReviewException('Internal Error: Multiple requests found for job')

        metadata_files = [
            blob for blob in job_blobs if 'metadata.json' in blob.name and 'dataset/' not in blob.name
        ]
        if len(metadata_files) != 1:
            raise openreview.OpenReviewException(
                f'Internal Error: incorrect metadata files found expected [1] found {len(metadata_files)}'
            )

        return json.loads(metadata_files[0].download_as_string())

