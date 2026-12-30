import json
from unittest.mock import AsyncMock, MagicMock, patch

import openreview
import pytest
import redis

import expertise.service
import expertise.service.routes as routes
from conftest import Helpers

BASEURL_V2 = 'http://localhost:3001'
REDIS_DB = 7

VENUE_ID = 'OWN.cc'
OTHER_VENUE_ID = 'OTHER.cc'
ANONYMOUS_AREA_CHAIRS = f'{VENUE_ID}/Submission1/Area_Chairs'

NOT_A_VENUE_MESSAGE = (
    'Forbidden: Only venues can request expertise scores. '
    'Impersonate the venue with client.impersonate(venue_id) and try again.'
)

NOTHING_OWNED_MESSAGE = f'Forbidden: Nothing in this request belongs to {VENUE_ID}'

SERVICE_CONFIG = {
    'LOG_FILE': 'pytest.log',
    'WORKING_DIR': './tests/jobs',
    'REDIS_CONFIG_DB': REDIS_DB,
}

CLOUD_CONFIG = {
    'USE_GCP': True,
    'GCP_PROJECT_ID': 'test-project',
    'GCP_PROJECT_NUMBER': '1',
    'GCP_REGION': 'us-central1',
    'GCP_PIPELINE_ROOT': 'pipeline-root',
    'GCP_PIPELINE_NAME': 'test-pipeline',
    'GCP_PIPELINE_REPO': 'test-repo',
    'GCP_PIPELINE_TAG': 'dev',
    'GCP_BUCKET_NAME': 'test-bucket',
    'GCP_JOBS_FOLDER': 'jobs',
    'GCP_SERVICE_LABEL': {'dev': 'expertise'},
    'POLL_INTERVAL': 1,
    'POLL_MAX_ATTEMPTS': 5,
}


@pytest.fixture(scope='module', autouse=True)
def venues(clean_start_conference, client, openreview_client, test_client):
    for venue_id in (VENUE_ID, OTHER_VENUE_ID):
        clean_start_conference(
            client,
            venue_id,
            fake_data_source_id='ABC.cc',
            post_reviewers=True,
            post_submissions=True
        )
    openreview_client.post_group_edit(
        invitation=f'{VENUE_ID}/-/Edit',
        signatures=[VENUE_ID],
        readers=[VENUE_ID],
        writers=[VENUE_ID],
        group=openreview.api.Group(
            id=ANONYMOUS_AREA_CHAIRS,
            readers=[VENUE_ID, ANONYMOUS_AREA_CHAIRS],
            writers=[VENUE_ID],
            signatures=[VENUE_ID],
            signatories=[VENUE_ID],
            anonids=True
        )
    )


def _reset_cached_service():
    routes.get_expertise_service.has_run = False
    routes.get_expertise_service.to_return = None


def _delete_queued_jobs():
    connection = redis.Redis(db=REDIS_DB)
    for key in connection.scan_iter('bullmq:expertise:*'):
        connection.delete(key)


def _start_service(overrides):
    """Jobs stay queued because nothing consumes them, so accepted requests never run a model."""
    idle_worker = MagicMock()
    idle_worker.return_value.run = AsyncMock()
    _reset_cached_service()
    app = expertise.service.create_app(config={**SERVICE_CONFIG, **overrides})
    with patch('expertise.service.expertise.Worker', idle_worker), \
         patch('expertise.service.utils.storage.Client'), \
         app.app_context():
        routes.get_expertise_service(app.config, app.logger)
        yield app.test_client()
    _reset_cached_service()


@pytest.fixture(scope='module')
def local_service():
    yield from _start_service({})


@pytest.fixture(scope='module', params=[{}, CLOUD_CONFIG], ids=['local', 'cloud'])
def any_service(request):
    yield from _start_service(request.param)


@pytest.fixture(autouse=True)
def empty_queue():
    _delete_queued_jobs()
    yield
    _delete_queued_jobs()


@pytest.fixture(scope='module')
def author(venues):
    return openreview.api.OpenReviewClient(baseurl=BASEURL_V2, username='test@mail.com', password=Helpers.strong_password)


def impersonate(openreview_client, group_id):
    caller = openreview.api.OpenReviewClient(baseurl=BASEURL_V2, token=openreview_client.token)
    caller.impersonate(group_id)
    return caller


@pytest.fixture(scope='module')
def venue(openreview_client, venues):
    return impersonate(openreview_client, VENUE_ID)


@pytest.fixture(scope='module')
def inactive_venue(openreview_client, venues):
    caller = impersonate(openreview_client, OTHER_VENUE_ID)
    openreview_client.remove_members_from_group('active_venues', OTHER_VENUE_ID)
    yield caller
    openreview_client.add_members_to_group('active_venues', OTHER_VENUE_ID)


@pytest.fixture(scope='module')
def support(openreview_client):
    return impersonate(openreview_client, 'openreview.net/Support')


def submission(openreview_client, venue_id, number):
    return openreview_client.get_all_notes(invitation=f'{venue_id}/-/Submission', number=number)[0]


@pytest.fixture(scope='module')
def own_paper(openreview_client, venues):
    return submission(openreview_client, VENUE_ID, 1)


@pytest.fixture(scope='module')
def other_paper(openreview_client, venues):
    return submission(openreview_client, OTHER_VENUE_ID, 1)


@pytest.fixture(scope='module')
def shared_paper(openreview_client, venues):
    note = submission(openreview_client, OTHER_VENUE_ID, 2)
    openreview_client.post_note_edit(
        invitation=f'{OTHER_VENUE_ID}/-/Edit',
        signatures=[OTHER_VENUE_ID],
        readers=[OTHER_VENUE_ID],
        writers=[OTHER_VENUE_ID],
        note=openreview.api.Note(id=note.id, readers=[*{*note.readers, VENUE_ID}])
    )
    return note


@pytest.fixture(scope='module')
def shared_reviewers(openreview_client, venues):
    group_id = f'{OTHER_VENUE_ID}/Shared_Reviewers'
    openreview_client.post_group_edit(
        invitation=f'{OTHER_VENUE_ID}/-/Edit',
        signatures=[OTHER_VENUE_ID],
        readers=[OTHER_VENUE_ID],
        writers=[OTHER_VENUE_ID],
        group=openreview.api.Group(
            id=group_id,
            readers=[OTHER_VENUE_ID, VENUE_ID],
            writers=[OTHER_VENUE_ID],
            signatures=[OTHER_VENUE_ID],
            signatories=[OTHER_VENUE_ID],
            members=['~Harold_Rice1']
        )
    )
    return group_id


def post_other_venue_invitation(openreview_client, name, **fields):
    invitation_id = f'{OTHER_VENUE_ID}/-/{name}'
    openreview_client.post_invitation_edit(
        invitations=f'{OTHER_VENUE_ID}/-/Edit',
        signatures=[OTHER_VENUE_ID],
        readers=[OTHER_VENUE_ID],
        writers=[OTHER_VENUE_ID],
        invitation=openreview.api.Invitation(
            id=invitation_id,
            writers=[OTHER_VENUE_ID],
            signatures=[OTHER_VENUE_ID],
            invitees=['~'],
            edge={},
            **fields
        )
    )
    return {'type': 'Note', 'invitation': invitation_id}


@pytest.fixture(scope='module')
def expired_submissions(openreview_client, venues):
    return post_other_venue_invitation(openreview_client, 'Past_Submission', readers=['everyone'], expdate=1)


@pytest.fixture(scope='module')
def unreadable_submissions(openreview_client, venues):
    return post_other_venue_invitation(openreview_client, 'Private_Submission', readers=[OTHER_VENUE_ID])


@pytest.fixture(scope='module')
def missing_submissions(venues):
    return {'type': 'Note', 'invitation': f'{OTHER_VENUE_ID}/-/Missing'}


UNFETCHABLE_INVITATIONS = ['expired_submissions', 'unreadable_submissions', 'missing_submissions']


def group(group_id):
    return {'type': 'Group', 'memberOf': group_id}


def paper(paper_id):
    return {'type': 'Note', 'id': paper_id}


REVIEWER_IDS = {'type': 'Group', 'reviewerIds': ['~Harold_Rice1']}
INLINE_SUBMISSIONS = {'type': 'Note', 'submissions': [{'id': 'inline', 'title': 'A title', 'abstract': 'An abstract'}]}
OWN_REVIEWERS = group(f'{VENUE_ID}/Reviewers')
OWN_SUBMISSIONS = {'type': 'Note', 'invitation': f'{VENUE_ID}/-/Submission'}
OTHER_SUBMISSIONS = {'type': 'Note', 'invitation': f'{OTHER_VENUE_ID}/-/Submission'}


def submit(service, caller, entity_a, entity_b, **fields):
    return service.post(
        '/expertise',
        data=json.dumps({
            'name': 'permissions',
            'entityA': entity_a,
            'entityB': entity_b,
            'model': {'name': 'specter2+scincl'},
            **fields
        }),
        content_type='application/json',
        headers=caller.headers
    )


def assert_queued(service, caller, response):
    assert response.status_code == 200, response.json
    status = service.get('/expertise/status', headers=caller.headers, query_string={'jobId': response.json['jobId']}).json
    assert status['status'] == 'Queued'


def assert_refused(service, caller, response, status, message):
    assert response.status_code == status, response.json
    assert message in response.json['message']
    jobs = service.get('/expertise/status/all', headers=caller.headers).json['results']
    assert jobs == []


def test_author_cannot_score_their_paper_against_its_anonymous_area_chairs(any_service, author, own_paper):
    response = submit(any_service, author, group(ANONYMOUS_AREA_CHAIRS), paper(own_paper.id))

    assert_refused(any_service, author, response, 403, NOT_A_VENUE_MESSAGE)


def test_program_chairs_must_impersonate_the_venue_itself(any_service, openreview_client, own_paper):
    program_chairs = impersonate(openreview_client, f'{VENUE_ID}/Program_Chairs')

    response = submit(any_service, program_chairs, OWN_REVIEWERS, paper(own_paper.id))

    assert_refused(any_service, program_chairs, response, 403, NOT_A_VENUE_MESSAGE)


def test_venue_outside_active_venues_is_refused(any_service, inactive_venue):
    response = submit(any_service, inactive_venue, group(f'{OTHER_VENUE_ID}/Reviewers'), OTHER_SUBMISSIONS)

    assert_refused(any_service, inactive_venue, response, 403, NOT_A_VENUE_MESSAGE)


def test_active_venue_can_submit(any_service, venue, own_paper):
    response = submit(any_service, venue, OWN_REVIEWERS, paper(own_paper.id))

    assert_queued(any_service, venue, response)


def test_support_can_submit_for_any_venue(any_service, support):
    response = submit(any_service, support, REVIEWER_IDS, OWN_SUBMISSIONS)

    assert_queued(any_service, support, response)


def test_superuser_can_submit_for_any_venue(any_service, openreview_client, own_paper):
    response = submit(any_service, openreview_client, OWN_REVIEWERS, paper(own_paper.id))

    assert_queued(any_service, openreview_client, response)


def test_support_is_refused_a_group_it_cannot_read(local_service, support):
    response = submit(local_service, support, OWN_REVIEWERS, OWN_SUBMISSIONS)

    assert_refused(local_service, support, response, 403, f'not reader of {VENUE_ID}/Reviewers')


def test_superuser_is_refused_a_missing_group(local_service, openreview_client):
    response = submit(local_service, openreview_client, group(f'{VENUE_ID}/Missing'), OWN_SUBMISSIONS)

    assert_refused(local_service, openreview_client, response, 404, f'Group Not Found: {VENUE_ID}/Missing')


def test_support_cannot_set_machine_type(any_service, support):
    response = submit(any_service, support, REVIEWER_IDS, OWN_SUBMISSIONS, machineType='large')

    assert_refused(any_service, support, response, 403, 'Forbidden: Insufficient permissions to set machine type')


@pytest.mark.parametrize('entity_a, entity_b, status, message', [
    (group(f'{OTHER_VENUE_ID}/Reviewers'), OWN_SUBMISSIONS, 403, f'not reader of {OTHER_VENUE_ID}/Reviewers'),
    (group(f'{VENUE_ID}/Missing'), OWN_SUBMISSIONS, 404, f'Group Not Found: {VENUE_ID}/Missing'),
    (OWN_REVIEWERS, group(f'{VENUE_ID}/Missing'), 404, f'Group Not Found: {VENUE_ID}/Missing'),
    (OWN_REVIEWERS, paper('missingPaper'), 404, 'The Note missingPaper was not found'),
], ids=['unreadable group', 'missing group', 'missing group in entityB', 'missing paper'])
def test_venue_is_told_which_entity_it_cannot_read(local_service, venue, entity_a, entity_b, status, message):
    response = submit(local_service, venue, entity_a, entity_b)

    assert_refused(local_service, venue, response, status, message)


def test_venue_is_refused_a_paper_it_cannot_read(local_service, venue, other_paper):
    response = submit(local_service, venue, OWN_REVIEWERS, paper(other_paper.id))

    assert_refused(local_service, venue, response, 403, f'permission to see Note {other_paper.id}')


@pytest.mark.parametrize('entity_b', [
    OTHER_SUBMISSIONS,
    {'type': 'Note', 'withVenueid': f'{OTHER_VENUE_ID}/Submission'},
    {'type': 'Note', 'withVenueid': f'{VENUE_ID}2/Submission'},
    {'type': 'Note', 'withVenueid': f'{VENUE_ID}/Submission,{OTHER_VENUE_ID}/Submission'},
    {'type': 'Note', 'withVenueid': f',{OTHER_VENUE_ID}/Submission'},
], ids=['invitation', 'withVenueid', 'withVenueid that only shares the beginning of the venue ID', 'withVenueid list', 'withVenueid list with an empty value'])
def test_venue_cannot_score_reviewer_ids_against_papers_of_another_venue(local_service, venue, entity_b):
    response = submit(local_service, venue, REVIEWER_IDS, entity_b)

    assert_refused(local_service, venue, response, 403, NOTHING_OWNED_MESSAGE)


def test_venue_can_score_its_reviewers_against_a_shared_paper(local_service, venue, shared_paper):
    response = submit(local_service, venue, OWN_REVIEWERS, paper(shared_paper.id))

    assert_queued(local_service, venue, response)


def test_venue_can_score_shared_reviewers_against_its_paper(local_service, venue, shared_reviewers, own_paper):
    response = submit(local_service, venue, group(shared_reviewers), paper(own_paper.id))

    assert_queued(local_service, venue, response)


@pytest.mark.parametrize('own_papers', [
    OWN_SUBMISSIONS,
    {'type': 'Note', 'withVenueid': VENUE_ID},
    {'type': 'Note', 'withVenueid': f'{VENUE_ID}/Submission'},
    {'type': 'Note', 'withVenueid': f'{VENUE_ID},{VENUE_ID}/Submission'},
], ids=['invitation', 'accepted papers by withVenueid', 'submissions by withVenueid', 'both by withVenueid'])
def test_venue_can_score_shared_reviewers_against_its_papers(local_service, venue, shared_reviewers, own_papers):
    response = submit(local_service, venue, group(shared_reviewers), own_papers)

    assert_queued(local_service, venue, response)


def test_venue_can_compare_another_venues_papers_with_its_own(local_service, venue):
    response = submit(local_service, venue, OTHER_SUBMISSIONS, OWN_SUBMISSIONS)

    assert_queued(local_service, venue, response)


@pytest.mark.parametrize('other_submissions', UNFETCHABLE_INVITATIONS)
def test_venue_can_compare_its_papers_with_an_invitation_it_cannot_fetch(local_service, venue, request, other_submissions):
    response = submit(local_service, venue, request.getfixturevalue(other_submissions), OWN_SUBMISSIONS)

    assert_queued(local_service, venue, response)


@pytest.mark.parametrize('other_submissions', UNFETCHABLE_INVITATIONS)
def test_venue_cannot_score_reviewer_ids_against_an_invitation_it_cannot_fetch(local_service, venue, request, other_submissions):
    response = submit(local_service, venue, REVIEWER_IDS, request.getfixturevalue(other_submissions))

    assert_refused(local_service, venue, response, 403, NOTHING_OWNED_MESSAGE)


def test_venue_can_score_reviewer_ids_against_an_invitation_without_an_owner(local_service, venue, openreview_client):
    invitation = openreview_client.get_invitation(OTHER_SUBMISSIONS['invitation'])
    invitation.domain = None
    with patch('openreview.api.OpenReviewClient.get_invitation', return_value=invitation):
        response = submit(local_service, venue, REVIEWER_IDS, OTHER_SUBMISSIONS)

    assert_queued(local_service, venue, response)


def test_venue_cannot_own_an_invitation_that_does_not_exist(local_service, venue):
    response = submit(local_service, venue, REVIEWER_IDS, {'type': 'Note', 'invitation': VENUE_ID})

    assert_refused(local_service, venue, response, 403, NOTHING_OWNED_MESSAGE)


@pytest.mark.parametrize('error', [
    {'name': 'Error', 'message': 'Bad Gateway', 'status': 502},
    'Bad Gateway',
], ids=['details', 'text'])
def test_an_api_outage_is_not_reported_as_owning_nothing(local_service, venue, error):
    outage = openreview.OpenReviewException(error)
    with patch('openreview.api.OpenReviewClient.get_invitation', side_effect=outage):
        response = submit(local_service, venue, REVIEWER_IDS, OWN_SUBMISSIONS)

    assert_refused(local_service, venue, response, 500, 'Bad Gateway')


def test_an_expertise_selection_invitation_does_not_count_as_owned_data(local_service, venue, shared_reviewers):
    reviewers = {**group(shared_reviewers), 'expertise': {'invitation': f'{VENUE_ID}/-/Submission'}}

    response = submit(local_service, venue, reviewers, OTHER_SUBMISSIONS)

    assert_refused(local_service, venue, response, 403, NOTHING_OWNED_MESSAGE)


@pytest.mark.parametrize('entity_a, entity_b, field', [
    (group(''), OWN_SUBMISSIONS, 'memberOf'),
    (group(None), OWN_SUBMISSIONS, 'memberOf'),
    ({'type': 'Group', 'reviewerIds': []}, OWN_SUBMISSIONS, 'reviewerIds'),
    (OWN_REVIEWERS, paper(''), 'id'),
    (REVIEWER_IDS, {'type': 'Note', 'withVenueid': ''}, 'withVenueid'),
    (REVIEWER_IDS, {'type': 'Note', 'withVenueid': None}, 'withVenueid'),
    (OWN_REVIEWERS, {'type': 'Note', 'invitation': ''}, 'invitation'),
    (OWN_REVIEWERS, {'type': 'Note', 'submissions': []}, 'submissions'),
], ids=[
    'empty group', 'null group', 'no reviewers', 'empty paper', 'empty withVenueid', 'null withVenueid',
    'empty invitation', 'no submissions'
])
def test_an_entity_must_name_its_data(any_service, venue, entity_a, entity_b, field):
    response = submit(any_service, venue, entity_a, entity_b)

    assert_refused(any_service, venue, response, 400, f'Bad request: {field} must not be empty')


def test_a_group_pattern_is_a_bad_request(local_service, venue):
    response = submit(local_service, venue, group(f'{VENUE_ID}/Missing.*'), OWN_SUBMISSIONS)

    assert_refused(local_service, venue, response, 400, 'Bad request: memberOf must name a single group')


@pytest.mark.parametrize('entity_b', [OWN_SUBMISSIONS, INLINE_SUBMISSIONS], ids=['own papers', 'inline submissions'])
def test_venue_can_score_reviewer_ids(local_service, venue, entity_b):
    response = submit(local_service, venue, REVIEWER_IDS, entity_b)

    assert_queued(local_service, venue, response)


def test_venue_cannot_score_reviewer_ids_against_a_shared_paper(local_service, venue, shared_paper):
    response = submit(local_service, venue, REVIEWER_IDS, paper(shared_paper.id))

    assert_refused(local_service, venue, response, 403, NOTHING_OWNED_MESSAGE)


@pytest.mark.parametrize('entity_b', [OTHER_SUBMISSIONS, INLINE_SUBMISSIONS], ids=['their papers', 'inline submissions'])
def test_venue_cannot_score_shared_reviewers_without_data_of_its_own(local_service, venue, shared_reviewers, entity_b):
    response = submit(local_service, venue, group(shared_reviewers), entity_b)

    assert_refused(local_service, venue, response, 403, NOTHING_OWNED_MESSAGE)


def test_reviewer_ids_in_entity_b_are_a_bad_request(local_service, venue):
    response = submit(local_service, venue, OWN_REVIEWERS, REVIEWER_IDS)

    assert_refused(local_service, venue, response, 400, 'Bad request: reviewerIds is only supported in entityA')


def test_refused_caller_does_not_learn_that_the_same_request_is_queued(any_service, venue, author, own_paper):
    entities = OWN_REVIEWERS, paper(own_paper.id)
    assert_queued(any_service, venue, submit(any_service, venue, *entities))

    response = submit(any_service, author, *entities)

    assert_refused(any_service, author, response, 403, NOT_A_VENUE_MESSAGE)
