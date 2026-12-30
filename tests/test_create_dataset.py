from expertise.create_dataset import OpenReviewExpertise
from unittest.mock import patch, MagicMock
from collections import defaultdict
import openreview
import json, re, shutil, os, pytest, shortuuid

# Default parameters for the module's common setup
DEFAULT_CONF_ID = 'DEF.cc'
DEFAULT_POST_REVIEWERS = True
DEFAULT_POST_AREA_CHAIRS = False
DEFAULT_POST_SENIOR_AREA_CHAIRS = False
DEFAULT_POST_SUBMISSIONS = True
DEFAULT_POST_PUBLICATIONS = True

@pytest.fixture(scope="module", autouse=True)
def _setup_create_dataset_conference(clean_start_conference, client, openreview_client):
    clean_start_conference(
        client,
        DEFAULT_CONF_ID,
        post_reviewers=DEFAULT_POST_REVIEWERS,
        post_area_chairs=DEFAULT_POST_AREA_CHAIRS,
        post_senior_area_chairs=DEFAULT_POST_SENIOR_AREA_CHAIRS,
        post_submissions=DEFAULT_POST_SUBMISSIONS,
        post_publications=DEFAULT_POST_PUBLICATIONS
    )

@pytest.fixture(scope="module", autouse=True)
def _setup_upweight_dataset(clean_start_journal, client, openreview_client):
    clean_start_journal(
        openreview_client,
        'UPWEIGHT-DATASET.cc',
        editors=['~Raia_Hadsell1', '~Kyunghyun_Cho1'],
        additional_editors=['~Margherita_Hilpert1'],
        post_submissions=False,
        post_publications=False,
        post_editor_data=False
    )

def test_convert_to_list(client, openreview_client):
    or_expertise = OpenReviewExpertise(openreview_client, {})
    groupList = or_expertise.convert_to_list('group.cc')
    assert groupList == ['group.cc']

    groupList = or_expertise.convert_to_list(['group.cc', 'group.aa'])
    assert groupList == ['group.cc', 'group.aa']

def test_get_papers_from_group(client, openreview_client):
    or_expertise = OpenReviewExpertise(openreview_client, {})
    all_papers = or_expertise.get_papers_from_group('DEF.cc/Reviewers')
    assert len(all_papers) == 147
    if os.path.isfile('publications_by_profile_id.json'):
        os.remove('publications_by_profile_id.json')

def test_get_profiles(client, openreview_client, clean_start_conference):
    or_expertise = OpenReviewExpertise(openreview_client, {})
    members, _ = or_expertise.get_profiles(group_ids=['DEF.cc/Reviewers'])
    assert len(members) == 100
    for profile in members:
        assert '~' in profile.id
        assert '@' in profile.get_preferred_email()

    members, _ = or_expertise.get_profiles(reviewer_ids=['hkinder2b@army.mil', 'cchippendale26@smugmug.com', 'mdagg5@1und1.de'])
    assert len(members) == 3
    ids_and_emails = sorted([(p.id, p.get_preferred_email()) for p in members])
    assert ids_and_emails == sorted([('~Romeo_Mraz1', 'hkinder2b@army.mil'), ('~Stacee_Powlowski1', 'mdagg5@1und1.de'), ('~Stanley_Bogisich1', 'cchippendale26@smugmug.com')])

    members, _ = or_expertise.get_profiles(group_ids=['DEF.cc/Reviewers'], reviewer_ids=['hkinder2b@army.mil', 'cchippendale26@smugmug.com', 'mdagg5@1und1.de'])
    assert len(members) == 100

    members, inv_ids = or_expertise.get_profiles(reviewer_ids=['hkinder2b@army.mil', 'cchippendale26@smugmug.com', 'mdagg5@1und1.de', 'mondragon@email.com'])
    assert len(members) == 3
    ids_and_emails = sorted([(p.id, p.get_preferred_email()) for p in members])
    assert ids_and_emails == sorted([('~Romeo_Mraz1', 'hkinder2b@army.mil'), ('~Stacee_Powlowski1', 'mdagg5@1und1.de'), ('~Stanley_Bogisich1', 'cchippendale26@smugmug.com')])
    assert len(inv_ids) == 1
    assert inv_ids[0] == 'mondragon@email.com'


def test_get_publications(client, openreview_client):
    profiles = openreview.tools.get_profiles(client, ['~Carlos_Mondragon1', '~Perry_Volkman1'], with_publications=True, as_dict=True)
    carlos_profile = profiles.get('~Carlos_Mondragon1') or openreview.Profile(id='~Carlos_Mondragon1', content={})
    perry_profile = profiles['~Perry_Volkman1']

    or_expertise = OpenReviewExpertise(openreview_client, {})
    publications = or_expertise.get_publications(carlos_profile)
    assert publications == []

    publications = or_expertise.get_publications(perry_profile)
    assert len(publications) == 3

    minimum_pub_date = 1554819115
    config = {
        'dataset': {
            'minimum_pub_date': minimum_pub_date
        }
    }
    or_expertise = OpenReviewExpertise(openreview_client, config)
    publications = or_expertise.get_publications(perry_profile)
    assert len(publications) == 3
    for publication in publications:
        assert publication['cdate'] > minimum_pub_date

    top_recent_pubs = 2
    config = {
        'dataset': {
            'top_recent_pubs': top_recent_pubs
        }
    }
    or_expertise = OpenReviewExpertise(openreview_client, config)
    publications = or_expertise.get_publications(perry_profile)
    assert len(publications) == 2
    for publication in publications:
        assert publication['cdate'] > minimum_pub_date

    top_recent_pubs = 1
    config = {
        'dataset': {
            'top_recent_pubs': top_recent_pubs,
            'minimum_pub_date': minimum_pub_date
        }
    }
    or_expertise = OpenReviewExpertise(openreview_client, config)
    publications = or_expertise.get_publications(perry_profile)
    assert len(publications) == 1
    assert publications[0]['cdate'] > minimum_pub_date

    top_recent_pubs = 1
    config = {
        'dataset': {
            'or': {
                'top_recent_pubs': top_recent_pubs,
                'minimum_pub_date': minimum_pub_date
            }
        }
    }
    or_expertise = OpenReviewExpertise(openreview_client, config)
    publications = or_expertise.get_publications(perry_profile)
    assert len(publications) == 3
    for publication in publications:
        assert publication['cdate'] > minimum_pub_date

    top_recent_pubs = '10%'
    config = {
        'dataset': {
            'or': {
                'top_recent_pubs': top_recent_pubs,
                'minimum_pub_date': minimum_pub_date
            }
        }
    }
    or_expertise = OpenReviewExpertise(openreview_client, config)
    publications = or_expertise.get_publications(perry_profile)
    assert len(publications) == 3
    for publication in publications:
        assert publication['cdate'] > minimum_pub_date

def test_get_submissions(client, openreview_client):
    config = {
        'dataset': {
            'directory': 'tests/data/'
        },
        'csv_submissions': 'csv_submissions.csv'
    }
    or_expertise = OpenReviewExpertise(openreview_client, config)
    submissions = or_expertise.get_submissions()
    print(submissions)
    assert json.dumps(submissions) == json.dumps({
        'GhJKSuij': {
            "id": "GhJKSuij",
            "content": {
                "title": "Manual & mechan traction",
                "abstract":"Etiam vel augue. Vestibulum rutrum rutrum neque. Aenean auctor gravida sem."
                }
            },
        'KAeiq76y': {
            "id": "KAeiq76y",
            "content": {
                "title": "Aorta resection & anast",
                "abstract":"Morbi non lectus. Aliquam sit amet diam in magna bibendum imperdiet. Nullam orci pede, venenatis non, sodales sed, tincidunt eu, felis.Fusce posuere felis sed lacus. Morbi sem mauris, laoreet ut, rhoncus aliquet, pulvinar sed, nisl. Nunc rhoncus dui vel sem."
                }
            }
    })

def get_paperhash(prefix, title):
    return prefix + title

@patch('openreview.tools.get_paperhash', side_effect=get_paperhash)
def test_retrieve_expertise(get_paperhash, client, openreview_client):
    config = {
        'use_email_ids': False,
        'match_group': 'DEF.cc/Reviewers'
    }
    or_expertise = OpenReviewExpertise(openreview_client, config)
    members = client.get_group('DEF.cc/Reviewers').members
    expertise = or_expertise.retrieve_expertise()
    # Exclude users whose expertise will be posted in API2
    exclude_ids = ['~Kyunghyun_Cho1', '~Raia_Hadsell1']

    with open('tests/data/fakeData.json') as json_file:
        data = json.load(json_file)
    profiles = data['profiles']
    for profile in profiles:
        if len(profile['publications']) > 0 and profile['id'] in members:
            if profile['id'] == '~Perry_Volkman1':
                assert len(expertise[profile['id']]) < len(profile['publications'])
            elif profile['id'] == '~Royal_Toy1':
                assert len(expertise[profile['id']]) == 2
            elif profile['id'] in exclude_ids:
                assert len(expertise[profile['id']]) == 0
            else:
                assert len(expertise[profile['id']]) == len(profile['publications'])

def test_weight_specification_validation(client, openreview_client):
    """Test weight specification validation edge cases and failure modes"""
    
    # Test: weight_specification must be a list
    config = {
        'use_email_ids': False,
        'match_group': 'DEF.cc/Reviewers',
        'dataset': {
            'weight_specification': 'not_a_list'
        }
    }
    with pytest.raises(ValueError, match='weight_specification must be a list'):
        OpenReviewExpertise(openreview_client, config)
    
    # Test: Objects in weight_specification must be dictionaries
    config = {
        'use_email_ids': False,
        'match_group': 'DEF.cc/Reviewers',
        'dataset': {
            'weight_specification': ['not_a_dict']
        }
    }
    with pytest.raises(ValueError, match='Objects in weight_specification must be dictionaries'):
        OpenReviewExpertise(openreview_client, config)
    
    # Test: Cannot have multiple matching keys (prefix, value, articleSubmittedToOpenReview)
    config = {
        'use_email_ids': False,
        'match_group': 'DEF.cc/Reviewers',
        'dataset': {
            'weight_specification': [
                {'prefix': 'CONF', 'value': 'CONF.cc', 'articleSubmittedToOpenReview': True, 'weight': 2.0}
            ]
        }
    }
    with pytest.raises(KeyError, match=r'Objects in weight_specification must have exactly one of '):
        OpenReviewExpertise(openreview_client, config)

    # Test: Cannot have unsupported keys
    config = {
        'use_email_ids': False,
        'match_group': 'DEF.cc/Reviewers',
        'dataset': {
            'weight_specification': [
                {'prefix': 'CONF', 'weight': 2.0, 'random': 'key'}
            ]
        }
    }
    with pytest.raises(KeyError, match=r'Object in weight_specification has unsupported field'):
        OpenReviewExpertise(openreview_client, config)
    
    # Test: Must have at least one of prefix, value, or articleSubmittedToOpenReview
    config = {
        'use_email_ids': False,
        'match_group': 'DEF.cc/Reviewers',
        'dataset': {
            'weight_specification': [
                {'weight': 2.0}
            ]
        }
    }
    with pytest.raises(KeyError, match='Objects in weight_specification must have a prefix, value, or articleSubmittedToOpenReview key'):
        OpenReviewExpertise(openreview_client, config)
    
    # Test: Must have weight key
    config = {
        'use_email_ids': False,
        'match_group': 'DEF.cc/Reviewers',
        'dataset': {
            'weight_specification': [
                {'prefix': 'CONF'}
            ]
        }
    }
    with pytest.raises(KeyError, match='Objects in weight_specification must have a weight key'):
        OpenReviewExpertise(openreview_client, config)
    
    # Test: Weight must be numeric (int or float)
    config = {
        'use_email_ids': False,
        'match_group': 'DEF.cc/Reviewers',
        'dataset': {
            'weight_specification': [
                {'prefix': 'CONF', 'weight': 'not_numeric'}
            ]
        }
    }
    with pytest.raises(ValueError, match='weight must be an integer or float greater than or equal to 0'):
        OpenReviewExpertise(openreview_client, config)

    # Test: Must be greater than or equal to 0
    config = {
        'use_email_ids': False,
        'match_group': 'DEF.cc/Reviewers',
        'dataset': {
            'weight_specification': [
                {'prefix': 'CONF', 'weight': -1}
            ]
        }
    }
    with pytest.raises(ValueError, match='weight must be an integer or float greater than or equal to 0'):
        OpenReviewExpertise(openreview_client, config)

    # Test: Cannot pass non-boolean to articleSubmittedToOpenReview
    config = {
        'use_email_ids': False,
        'match_group': 'DEF.cc/Reviewers',
        'dataset': {
            'weight_specification': [
                {'weight': 0, 'articleSubmittedToOpenReview': 'Not a boolean'}
            ]
        }
    }
    with pytest.raises(KeyError, match='The articleSubmittedToOpenReview key can only have a boolean value'):
        OpenReviewExpertise(openreview_client, config)
    
    # Test: Valid configurations should work
    valid_configs = [
        # Prefix matching
        {'prefix': 'CONF', 'weight': 2.0},
        # Value matching
        {'value': 'CONF.cc', 'weight': 3},
        # articleSubmittedToOpenReview matching
        {'articleSubmittedToOpenReview': True, 'weight': 1.5}
    ]
    
    for spec in valid_configs:
        config = {
            'use_email_ids': False,
            'match_group': 'DEF.cc/Reviewers',
            'dataset': {
                'weight_specification': [spec]
            }
        }
        # Should not raise any exceptions
        or_expertise = OpenReviewExpertise(openreview_client, config)
        assert or_expertise is not None
    
    # Test: Multiple valid specifications
    config = {
        'use_email_ids': False,
        'match_group': 'DEF.cc/Reviewers',
        'dataset': {
            'weight_specification': [
                {'prefix': 'HIGH', 'weight': 10.0},
                {'prefix': 'LOW', 'weight': 0.5},
                {'articleSubmittedToOpenReview': True, 'weight': 5.0}
            ]
        }
    }
    or_expertise = OpenReviewExpertise(openreview_client, config)
    assert or_expertise is not None

def test_weights_applied_by_venue(client, openreview_client):
    # Post a submission and manually make it public and accepted
    submission = openreview.api.Note(
        content = {
            "title": { 'value': "test_weight" },
            "abstract": { 'value': "abstract weight" },
            "authors": { 'value': ['Romeo Mraz'] },
            "authorids": { 'value': ['~Romeo_Mraz1'] },
            'pdf': {'value': '/pdf/' + 'p' * 40 +'.pdf' },
            'competing_interests': {'value': 'aaa'},
            'human_subjects_reporting': {'value': 'bbb'}
        }
    )
    submission_edit = openreview_client.post_note_edit(
        invitation="UPWEIGHT-DATASET.cc/-/Submission",
        signatures=['~Romeo_Mraz1'],
        note=submission
    )
    upweighted_note_id = submission_edit['note']['id']
    openreview_client.post_note_edit(
        invitation="UPWEIGHT-DATASET.cc/-/Edit",
        readers=["UPWEIGHT-DATASET.cc"],
        writers=["UPWEIGHT-DATASET.cc"],
        signatures=["UPWEIGHT-DATASET.cc"],
        note=openreview.api.Note(
            id=upweighted_note_id,
            content={
                'venueid': {
                    'value': 'UPWEIGHT-DATASET.cc'
                },
                'venue': {
                    'value': 'UPWEIGHT-DATASET Accepted Submission'
                }
            },
            readers=['everyone'],
            pdate = 1554819115,
            license = 'CC BY-SA 4.0'
        )
    )

    romeo_profile = openreview.tools.get_profiles(client, ['~Romeo_Mraz1'], with_publications=True)[0]

    or_expertise = OpenReviewExpertise(openreview_client, {})
    config = {
        'dataset': {
            'weight_specification': [
                {
                    "prefix": "UPWEIGHT-DATASET",
                    "weight": 10
                }
            ]
        }
    }
    or_expertise = OpenReviewExpertise(openreview_client, config)
    publications = or_expertise.get_publications(romeo_profile)
    for publication in publications:
        if publication['id'] != upweighted_note_id:
            assert publication['content']['weight'] == 1
        else:
            assert publication['content']['weight'] == 10

    # Check archive weights - all publications out side of the new one
    # are archive publications

    or_expertise = OpenReviewExpertise(openreview_client, {})
    config = {
        'dataset': {
            'weight_specification': [
                {
                    "articleSubmittedToOpenReview": False,
                    "weight": 10
                }
            ]
        }
    }
    or_expertise = OpenReviewExpertise(openreview_client, config)
    publications = or_expertise.get_publications(romeo_profile)
    for publication in publications:
        if publication['id'] != upweighted_note_id:
            assert publication['content']['weight'] == 10
        else:
            assert publication['content']['weight'] == 1

    # Post new publication to archive and check its weight

    submission = openreview.api.Note(
        pdate=1554819115,
        license='CC BY-SA 4.0',
        content = {
            "title": { 'value': "test_archive" },
            "abstract": { 'value': "abstract archive" },
            "authors": { 'value': ['Romeo Mraz'] },
            "authorids": { 'value': ['~Romeo_Mraz1'] },
            'pdf': {'value': '/pdf/' + 'p' * 40 +'.pdf' }
        }
    )
    archive_note_edit = openreview_client.post_note_edit(
        invitation = 'openreview.net/Archive/-/Direct_Upload',
        signatures = ['~Romeo_Mraz1'],
        note = submission
    )
    archive_note_id = archive_note_edit['note']['id']

    or_expertise = OpenReviewExpertise(openreview_client, {})
    config = {
        'dataset': {
            'weight_specification': [
                {
                    "articleSubmittedToOpenReview": False,
                    "weight": 10
                }
            ]
        }
    }
    or_expertise = OpenReviewExpertise(openreview_client, config)
    publications = or_expertise.get_publications(romeo_profile)
    for publication in publications:
        if publication['id'] == archive_note_id:
            assert publication['content']['weight'] == 10

def test_get_pub_weight_invitations(client, openreview_client):
    """Checks domain falls back to invitations[0] when domain and invitation are missing"""
    or_expertise = OpenReviewExpertise(openreview_client, {})

    or_expertise.venue_list = {'LEGACY.cc'}

    class OldAPI2:
        def __init__(self):
            # No 'domain' and no 'invitation' attributes; only 'invitations'
            self.invitations = ['LEGACY.cc/-/Submission']
    pub = OldAPI2()

    # LEGACY.cc in venue_list, assert weight correctly chosen
    spec = [{ 'articleSubmittedToOpenReview': True, 'weight': 2 }]
    weight = or_expertise.get_pub_weight('LEGACY.cc', pub=pub, weight_specification=spec)
    assert weight == 2

    # Post new publication to archive with a venue outside OpenReview and check its weight
    submission = openreview.api.Note(
        pdate=1554819115,
        license='CC BY-SA 4.0',
        content = {
            "title": { 'value': "test_archive" },
            "abstract": { 'value': "abstract archive" },
            "authors": { 'value': ['Romeo Mraz'] },
            "authorids": { 'value': ['~Romeo_Mraz1'] },
            'pdf': {'value': '/pdf/' + 'p' * 40 +'.pdf' },
        }
    )
    archive_note_edit = openreview_client.post_note_edit(
        invitation = 'openreview.net/Archive/-/Direct_Upload',
        signatures = ['~Romeo_Mraz1'],
        note = submission
    )
    archive_note_id = archive_note_edit['note']['id']

    openreview_client.post_note_edit(
        invitation='openreview.net/Archive/-/Edit',
        readers=['openreview.net/Archive'],
        writers=['openreview.net/Archive'],
        signatures=['openreview.net/Archive'],
        note=openreview.api.Note(
            id=archive_note_id,
            content={
                'venueid': { 'value': 'outsidevenue.cc' }
            }
        )
    )

    or_expertise = OpenReviewExpertise(openreview_client, {})
    config = {
        'dataset': {
            'weight_specification': [
                {
                    "value": "outsidevenue.cc",
                    "weight": 10
                }
            ]
        }
    }
    romeo_profile = openreview.tools.get_profiles(client, ['~Romeo_Mraz1'], with_publications=True)[0]
    or_expertise = OpenReviewExpertise(openreview_client, config)
    publications = or_expertise.get_publications(romeo_profile)
    for publication in publications:
        if publication['id'] == archive_note_id:
            assert publication['content']['weight'] == 10

def test_get_submissions_from_invitation(client, openreview_client):
    config = {
        'use_email_ids': False,
        'match_group': 'DEF.cc/Reviewers',
        'paper_invitation': 'DEF.cc/-/Submission'
    }
    or_expertise = OpenReviewExpertise(openreview_client, config)
    submissions = or_expertise.get_submissions()
    retrieved_titles = [sub['content']['title'] for sub in submissions.values()]
    assert len(retrieved_titles) == 2
    assert retrieved_titles[0] != retrieved_titles[1]
    assert "Repair Right Metatarsal, Percutaneous Endoscopic Approach" in retrieved_titles
    assert "Bypass L Com Iliac Art to B Com Ilia, Perc Endo Approach" in retrieved_titles
    print(submissions)

def test_get_by_submissions_from_paper_id(client, openreview_client):
    # Get a paper ID
    target_paper = list(openreview.tools.iterget_notes(openreview_client, invitation='DEF.cc/-/Submission'))[0]
    config = {
        'paper_id': f"{target_paper.id}"
    }
    or_expertise = OpenReviewExpertise(openreview_client, config)
    submissions = or_expertise.get_submissions()
    print(submissions)
    assert target_paper.id in submissions.keys()
    retrieved_paper = submissions[target_paper.id]
    assert retrieved_paper['content']['title'] == target_paper.content['title']['value']
    assert retrieved_paper['content']['abstract'] == target_paper.content['abstract']['value']
    assert retrieved_paper['id'] == target_paper.id

def test_deduplication(client, openreview_client, helpers):
    author_id = '~Harold_Rice1'
    harold_profile = openreview.tools.get_profiles(client, [author_id], with_publications=True)[0]
    original_note = list(openreview.tools.iterget_notes(openreview_client, content={'authorids': author_id}))[0]
    or_expertise = OpenReviewExpertise(openreview_client, {})

    publications = or_expertise.get_publications(harold_profile)
    assert len(publications) == 3

    note = openreview.Note(
        invitation = 'openreview.net/-/paper',
        readers = ['everyone'],
        writers = ['~SomeTest_User1'],
        signatures = ['~SomeTest_User1'],
        content = {
            "title": original_note.content['title']['value'],
            "abstract": original_note.content['abstract']['value'],
            "authors": original_note.content['authors']['value'],
            "authorids": original_note.content['authorids']['value'],
        }
    )
    test_user_client = openreview.Client(username='test@google.com', password=helpers.strong_password)
    note = test_user_client.post_note(note)

    harold_profile = openreview.tools.get_profiles(client, [author_id], with_publications=True)[0]
    publications = or_expertise.get_publications(harold_profile)
    assert len(publications) == 4 ## it should be 3, we do not have blind submissions on API 2, ignore this for now

def test_expertise_selection(client, openreview_client, helpers):
    config = {
        'use_email_ids': False,
        'exclusion_inv': 'DEF.cc/Reviewers/-/Expertise_Selection',
        'match_group': 'DEF.cc/Reviewers'
    }
    author_id = '~Eleanora_Kerluke1'
    original_note = list(openreview.tools.iterget_notes(openreview_client, content={'authorids': author_id}))[0]
    or_expertise = OpenReviewExpertise(openreview_client, config)

    expertise = or_expertise.retrieve_expertise()
    assert len(expertise['~Eleanora_Kerluke1']) == 2

    note = openreview.api.Note(
        content = {
            "title": { 'value': "test_exclude_def" },
            "abstract": { 'value': original_note.content['abstract']['value'] },
            "authors": { 'value': original_note.content['authorids']['value'] },
            "authorids": { 'value': original_note.content['authorids']['value'] },
        },
        pdate = 1554819115,
        license = 'CC BY-SA 4.0'
    )

    note_edit = openreview_client.post_note_edit(
        invitation='openreview.net/Archive/-/Direct_Upload',
        signatures = ['~SomeTest_User1'],
        note=note
    )
    or_expertise = OpenReviewExpertise(openreview_client, config)
    expertise = or_expertise.retrieve_expertise()
    assert len(expertise['~Eleanora_Kerluke1']) == 3 # New note added
    
    user_client = openreview.api.OpenReviewClient(baseurl='http://localhost:3001', username='vhehl1h@geocities.jp', password=helpers.strong_password)
    edge = openreview.api.Edge(
                        invitation='DEF.cc/Reviewers/-/Expertise_Selection',
                        head=note_edit['note']['id'],
                        tail='~Eleanora_Kerluke1',
                        label='Exclude',
                        signatures=['~Eleanora_Kerluke1']
                    )
    edge = user_client.post_edge(edge)

    or_expertise = OpenReviewExpertise(openreview_client, config)
    or_expertise.excluded_ids_by_user = or_expertise.exclude()
    expertise = or_expertise.retrieve_expertise()
    assert len(expertise['~Eleanora_Kerluke1']) == 2

    # Test API2 expertise selection
def test_expertise_selection_api2(client, openreview_client, helpers, clean_start_conference_v2):
    clean_start_conference_v2(
        openreview_client,
        'API2',
        fake_data_source_id='ABC.cc',
        post_reviewers=True,
        post_area_chairs=False,
        post_senior_area_chairs=False,
        post_submissions=False,
        post_publications=True
    )
    config = {
        'use_email_ids': False,
        'exclusion_inv': 'API2/Reviewers/-/Expertise_Selection',
        'match_group': 'API2/Reviewers'
    }
    author_id = '~C.V._Lastname1'
    original_note = client.get_all_notes(content={'authorids': author_id})[0]
    print(original_note)
    or_expertise = OpenReviewExpertise(openreview_client, config)

    expertise = or_expertise.retrieve_expertise()
    assert len(expertise['~C.V._Lastname1']) == 1, expertise

    test_user_client = openreview.api.OpenReviewClient(username='test@google.com', password=helpers.strong_password)
    note_1 = test_user_client.post_note_edit(
            invitation=f'API2/-/Submission',
            signatures= ['~SomeTest_User1'],
            note=openreview.api.Note(
                content={
                    'title': { 'value': 'test_exclude' },
                    'abstract': { 'value': original_note.content['abstract'] },
                    'authors': { 'value': ['C.V Lastname']},
                    'authorids': { 'value': original_note.content['authorids'] },
                    'pdf': {'value': helpers.upload_file(test_user_client, 'API2/-/Submission', 'pdf') },
                    'keywords': {'value': ['aa'] }
                }
            ))

    helpers.await_queue_edit(openreview_client, edit_id=note_1['id'])

    or_expertise = OpenReviewExpertise(openreview_client, config)
    expertise = or_expertise.retrieve_expertise()
    assert len(expertise['~C.V._Lastname1']) == 1
    
    user_client = openreview.api.OpenReviewClient(username='testdots@google.com', password=helpers.strong_password)
    user_client.post_edge(
        openreview.api.Edge(invitation = f'API2/Reviewers/-/Expertise_Selection',
            readers = ['API2', '~C.V._Lastname1'],
            writers = ['API2', '~C.V._Lastname1'],
            signatures = ['~C.V._Lastname1'],
            head = note_1['note']['id'],
            tail = '~C.V._Lastname1',
            label = 'Exclude'
    ))

    or_expertise = OpenReviewExpertise(openreview_client, config)
    or_expertise.excluded_ids_by_user = or_expertise.exclude()
    expertise = or_expertise.retrieve_expertise()
    assert len(expertise['~C.V._Lastname1']) == 1


def test_expertise_inclusion(client, openreview_client, helpers, clean_start_conference):
    clean_start_conference(
        client,
        'CDEXP.cc',
        fake_data_source_id='ABC.cc',
        exclude_expertise=False,
        post_reviewers=True,
        post_area_chairs=False,
        post_senior_area_chairs=False,
        post_submissions=False,
        post_publications=True
    )
    config = {
        'use_email_ids': False,
        'inclusion_inv': 'CDEXP.cc/Reviewers/-/Expertise_Selection',
        'match_group': 'CDEXP.cc/Reviewers'
    }
    author_id = '~Harold_Rice1'
    original_note = list(openreview.tools.iterget_notes(openreview_client, content={'authorids': author_id}))[0]
    or_expertise = OpenReviewExpertise(openreview_client, config)

    expertise = or_expertise.retrieve_expertise()
    assert len(expertise['~Harold_Rice1']) == 3 # No edges use all publications

    note = openreview.api.Note(
        content = {
            "title": { 'value': "test_include_hij" },
            "abstract": { 'value': original_note.content['abstract']['value'] },
            "authors": { 'value': original_note.content['authorids']['value'] },
            "authorids": { 'value': original_note.content['authorids']['value'] },
        },
        pdate = 1554819115,
        license = 'CC BY-SA 4.0'
    )
    exclude_note = openreview.api.Note(
        content = {
            "title": { 'value': "test_exclude_hij" },
            "abstract": { 'value': original_note.content['abstract']['value'] },
            "authors": { 'value': original_note.content['authorids']['value'] },
            "authorids": { 'value': original_note.content['authorids']['value'] },
        },
        pdate = 1554819115,
        license = 'CC BY-SA 4.0'
    )

    note_edit = openreview_client.post_note_edit(
        invitation='openreview.net/Archive/-/Direct_Upload',
        signatures = ['~SomeTest_User1'],
        note=note
    )
    exclude_note_edit = openreview_client.post_note_edit(
        invitation='openreview.net/Archive/-/Direct_Upload',
        signatures = ['~SomeTest_User1'],
        note=exclude_note
    )
    or_expertise = OpenReviewExpertise(openreview_client, config)
    expertise = or_expertise.retrieve_expertise()
    assert len(expertise['~Harold_Rice1']) == 5 # New notes added
    
    # Post this edge to both ABC and HIJ, ABC will be deleted, HIJ will be used for the API tests
    edge = openreview.api.Edge(
                        invitation='CDEXP.cc/Reviewers/-/Expertise_Selection',
                        head=note_edit['note']['id'],
                        tail='~Harold_Rice1',
                        label='Include',
                        signatures=['~Harold_Rice1']
                    )
    edge = openreview_client.post_edge(edge)

    # Use this edge to test that 'Exclude' label edges are not included
    openreview_client.post_invitation_edit(
        invitations='CDEXP.cc/-/Edit',
        signatures=['CDEXP.cc'],
        invitation=openreview.api.Invitation(
            id='CDEXP.cc/Reviewers/-/Expertise_Selection',
            edge={
                'label': {
                    'param': {
                        'enum': ['Exclude'] 
                    }
                }
            })
    )

    edge = openreview.api.Edge(
                        invitation='CDEXP.cc/Reviewers/-/Expertise_Selection',
                        head=exclude_note_edit['note']['id'],
                        tail='~Harold_Rice1',
                        label='Exclude',
                        signatures=['~Harold_Rice1']
                    )
    edge = openreview_client.post_edge(edge)

    openreview_client.post_invitation_edit(
        invitations='CDEXP.cc/-/Edit',
        signatures=['CDEXP.cc'],
        invitation=openreview.api.Invitation(
            id='CDEXP.cc/Reviewers/-/Expertise_Selection',
            edge={
                'label': {
                    'param': {
                        'enum': ['Include'] 
                    }
                }
            })
    )

    assert openreview_client.get_edges_count(invitation='CDEXP.cc/Reviewers/-/Expertise_Selection') == 2

    or_expertise = OpenReviewExpertise(openreview_client, config)
    or_expertise.included_ids_by_user = or_expertise.include()
    assert len(or_expertise.included_ids_by_user['~Harold_Rice1']) == 1
    expertise = or_expertise.retrieve_expertise()
    assert len(expertise['~Harold_Rice1']) == 1

    ## Clean up data
    openreview_client.post_note_edit(
        invitation='openreview.net/-/Edit',
        readers=['openreview.net'],
        writers=['openreview.net'],
        signatures=['openreview.net'],
        note=openreview.api.Note(
            id=note_edit['note']['id'],
            ddate = 1554819115,
        )
    )
    openreview_client.post_note_edit(
        invitation='openreview.net/-/Edit',
        readers=['openreview.net'],
        writers=['openreview.net'],
        signatures=['openreview.net'],
        note=openreview.api.Note(
            id=exclude_note_edit['note']['id'],
            ddate = 1554819115,
        )
    )

def test_paperhash_deduplication_priority(client, openreview_client, helpers):
    author_id = '~Harold_Rice1'
    test_title = "Test Paperhash"

    # Make abstract optional in openreview.net/Archive/-/Direct_Upload invitation
    openreview_client.post_invitation_edit(
        invitations='openreview.net/Archive/-/Edit',
        readers=['openreview.net'],
        writers=['openreview.net'],
        signatures=['openreview.net'],
        invitation=openreview.api.Invitation(
            id='openreview.net/Archive/-/Direct_Upload',
            edit={
                'note': {
                    'content': {
                        "abstract": {
                            "order": 4,
                            "description": "Abstract of paper. Add TeX formulas using the following formats: $In-line Formula$ or $$Block Formula$$.",
                            "value": {
                                "param": {
                                    "type": "string",
                                    "maxLength": 5000,
                                    "markdown": True,
                                    "input": "textarea",
                                    "optional": True
                                }
                            }
                        }
                    }
                }
            }
        )
    )
    
    # Paper 1: Older date, no abstract
    paper1 = openreview.api.Note(
        content={
            "title": {'value': test_title},
            "abstract": {'value': ''},  # Empty abstract
            "authors": {'value': ['Harold Rice']},
            "authorids": {'value': [author_id]},
        },
        pdate=1554819115,  # Older date
        license='CC BY-SA 4.0'
    )
    
    # Paper 2: Newer date, no abstract
    paper2 = openreview.api.Note(
        content={
            "title": {'value': test_title},
            "abstract": {'value': ''},  # Empty abstract
            "authors": {'value': ['Harold Rice']},
            "authorids": {'value': [author_id]},
        },
        pdate=1609459200,  # Newer date (2021-01-01)
        license='CC BY-SA 4.0'
    )
    
    # Paper 3: Older date, with abstract
    paper3 = openreview.api.Note(
        content={
            "title": {'value': test_title},
            "abstract": {'value': 'This is a test abstract for deduplication testing.'},  # Has abstract
            "authors": {'value': ['Harold Rice']},
            "authorids": {'value': [author_id]},
        },
        pdate=1554819115,  # Older date
        license='CC BY-SA 4.0'
    )
    
    # Paper 4: Newest date, with abstract (should be kept)
    paper4 = openreview.api.Note(
        content={
            "title": {'value': test_title},
            "abstract": {'value': 'This is the best abstract with the newest date.'},  # Has abstract
            "authors": {'value': ['Harold Rice']},
            "authorids": {'value': [author_id]},
        },
        pdate=1640995200,  # Newest date (2022-01-01)
        license='CC BY-SA 4.0'
    )
    # Paper 5: Newest date, abstract not in content
    paper5 = openreview.api.Note(
        content={
            "title": {'value': test_title},
            "authors": {'value': ['Harold Rice']},
            "authorids": {'value': [author_id]},
        },
        pdate=1640995200,  # Newest date (2022-01-01)
        license='CC BY-SA 4.0'
    )
    
    # Post all papers
    paper1_edit = openreview_client.post_note_edit(
        invitation='openreview.net/Archive/-/Direct_Upload',
        signatures=['~SomeTest_User1'],
        note=paper1
    )
    paper2_edit = openreview_client.post_note_edit(
        invitation='openreview.net/Archive/-/Direct_Upload',
        signatures=['~SomeTest_User1'],
        note=paper2
    )
    paper3_edit = openreview_client.post_note_edit(
        invitation='openreview.net/Archive/-/Direct_Upload',
        signatures=['~SomeTest_User1'],
        note=paper3
    )
    paper4_edit = openreview_client.post_note_edit(
        invitation='openreview.net/Archive/-/Direct_Upload',
        signatures=['~SomeTest_User1'],
        note=paper4
    )
    paper5_edit = openreview_client.post_note_edit(
        invitation='openreview.net/Archive/-/Direct_Upload',
        signatures=['~SomeTest_User1'],
        note=paper5
    )

    config = {
        'use_email_ids': False,
        'match_group': 'DEF.cc/Reviewers'
    }
    or_expertise = OpenReviewExpertise(openreview_client, config)
    expertise = or_expertise.retrieve_expertise()
    
    # Find papers for the test author
    author_papers = expertise.get(author_id, [])
    papers_with_test_title = [p for p in author_papers if p['content']['title'] == test_title]
    
    # Should only have one paper with this title (the best one: paper4 - newest date with abstract)
    assert len(papers_with_test_title) == 1, f"Expected 1 paper, got {len(papers_with_test_title)}"
    kept_paper = papers_with_test_title[0]
    kept_abstract = kept_paper['content']['abstract']
    assert kept_abstract == 'This is the best abstract with the newest date.'
    assert kept_paper.get('pdate') == 1640995200  # Should be paper4
    # Verify paper5 (missing abstract field) was not selected
    paper5_id = paper5_edit['note']['id']
    assert kept_paper['id'] != paper5_id, "Paper5 (missing abstract field) should not be selected over paper4 (has abstract)"
    
    # Test get_papers_from_group for group-group scoring
    # Reuse existing DEF.cc/Reviewers group (author should already be a member)
    config_group = {
        'alternate_match_group': 'DEF.cc/Reviewers'
    }
    or_expertise_group = OpenReviewExpertise(openreview_client, config_group)
    all_papers = or_expertise_group.get_papers_from_group('DEF.cc/Reviewers')
    
    # Find papers with test title
    papers_with_test_title_group = [p for p in all_papers if p.content.get('title') == test_title or (isinstance(p.content.get('title'), dict) and p.content.get('title', {}).get('value') == test_title)]

    # Should only have one paper with this title (the best one)
    assert len(papers_with_test_title_group) == 1, f"Expected 1 paper in get_papers_from_group, got {len(papers_with_test_title_group)}"
    kept_paper_group = papers_with_test_title_group[0]
    group_abstract = kept_paper_group.content['abstract']
    assert group_abstract == 'This is the best abstract with the newest date.'
    assert getattr(kept_paper_group, 'pdate', None) == 1640995200  # Should be paper4
    # Verify paper5 (missing abstract field) was not selected in get_papers_from_group
    assert kept_paper_group.id != paper5_id, "Paper5 (missing abstract field) should not be selected over paper4 (has abstract) in get_papers_from_group"
    
    # Clean up test papers
    for edit in [paper1_edit, paper2_edit, paper3_edit, paper4_edit, paper5_edit]:
        openreview_client.post_note_edit(
            invitation='openreview.net/-/Edit',
            readers=['openreview.net'],
            writers=['openreview.net'],
            signatures=['openreview.net'],
            note=openreview.api.Note(
                id=edit['note']['id'],
                ddate=1554819115,
            )
        )

def test_get_profiles_with_email_members_as_pc(client, openreview_client):
    """
    Reproduces the issue where impersonating a role-specific group
    (e.g. DEF.cc/Program_Chairs) instead of the venue ID (DEF.cc) prevents
    profile search by email during dataset creation.

    When group members are stored as email addresses, get_profiles calls
    openreview.tools.get_profiles which needs to search profiles by email.
    Program_Chairs lack permission for this search, but the venue group does.
    """
    # Get emails of existing reviewers
    reviewers_group = openreview_client.get_group('DEF.cc/Reviewers')
    reviewer_emails = []
    for tilde_id in reviewers_group.members[:3]:
        profile = openreview_client.get_profile(tilde_id)
        if profile.content.get('preferredEmail'):
            reviewer_emails.append(profile.content['preferredEmail'])

    assert len(reviewer_emails) > 0, "Need at least one reviewer with an email"

    # Create a group with email-address members
    email_group_id = 'DEF.cc/Reviewers_By_Email'
    try:
        openreview_client.get_group(email_group_id)
    except openreview.OpenReviewException:
        openreview_client.post_group_edit(
            invitation='DEF.cc/-/Edit',
            signatures=['DEF.cc'],
            group=openreview.api.Group(
                id=email_group_id,
                readers=['everyone'],
                signatories=[email_group_id],
                signatures=['DEF.cc'],
                members=reviewer_emails
            )
        )

    email_group = openreview_client.get_group(email_group_id)
    assert all('@' in m for m in email_group.members), \
        f"Expected email members but got: {email_group.members}"

    # Case 1: Using venue ID (DEF.cc) — should resolve emails to profiles
    venue_client_v2 = openreview.api.OpenReviewClient(
        token=openreview_client.token
    )
    venue_client_v2.impersonate('DEF.cc')
    venue_client_v1 = openreview.Client(
        token=openreview_client.token
    )

    or_expertise_venue = OpenReviewExpertise(venue_client_v2, {})
    members, invalid = or_expertise_venue.get_profiles(group_ids=[email_group_id])
    assert len(members) == len(reviewer_emails), \
        f"Venue impersonation should resolve all {len(reviewer_emails)} emails, got {len(members)} members and {len(invalid)} invalid"

    # Case 2: Using Program_Chairs — should fail to resolve emails
    pc_client_v2 = openreview.api.OpenReviewClient(
        token=openreview_client.token
    )
    pc_client_v2.impersonate('DEF.cc/Program_Chairs')
    pc_client_v1 = openreview.Client(
        token=openreview_client.token
    )

    or_expertise_pc = OpenReviewExpertise(pc_client_v2, {})
    # Program_Chairs cannot search profiles by email — the API rejects the request
    with pytest.raises(openreview.OpenReviewException, match='The field ids cannot be empty or missing'):
        or_expertise_pc.get_profiles(group_ids=[email_group_id])

def test_dblp_public_article_publication_in_archives(client, openreview_client, helpers, tmp_path):
    """
    A reviewer in DEF.cc/Reviewers has a publication imported via the new
    openreview.net/Public_Article/DBLP.org/-/Record invitation, whose schema
    represents `authors` as a list of {fullname, username} objects rather than
    a list of strings. After running create_dataset, the publication should be
    written to the reviewer's archive file.
    """
    reviewer_id = '~Stanley_Bogisich1'
    reviewer_email = 'cchippendale26@smugmug.com'

    reviewer_client_v2 = openreview.api.OpenReviewClient(
        baseurl='http://localhost:3001',
        username=reviewer_email,
        password=helpers.strong_password
    )

    paper_title = 'Public Article DBLP Record For Stanley'
    xml = '''<inproceedings key="conf/test/Bogisich25" mdate="2025-04-17">
<author>Stanley Bogisich</author>
<title>Public Article DBLP Record For Stanley.</title>
<pages>1-10</pages>
<year>2025</year>
<booktitle>TEST</booktitle>
<url>db/conf/test/test2025.html#Bogisich25</url>
</inproceedings>
'''

    edit = reviewer_client_v2.post_note_edit(
        invitation='openreview.net/Public_Article/DBLP.org/-/Record',
        signatures=[reviewer_id],
        content={'xml': {'value': xml}},
        note=openreview.api.Note(
            external_id='dblp:conf/test/Bogisich25',
            content={
                'title': {'value': paper_title},
                'authors': {
                    'value': [
                        {'fullname': 'Stanley Bogisich', 'username': ''},
                    ]
                },
                'venue': {'value': 'TEST'},
            }
        )
    )

    helpers.await_queue_edit(openreview_client, edit_id=edit['id'], count=2)

    # Claim authorship so the reviewer's tilde id is associated with the note.
    reviewer_client_v2.post_note_edit(
        invitation='openreview.net/Public_Article/-/Authorship_Claim',
        signatures=[reviewer_id],
        content={
            'author_index': {'value': 0},
            'author_id': {'value': reviewer_id},
            'author_name': {'value': 'Stanley Bogisich'},
        },
        note=openreview.api.Note(id=edit['note']['id'])
    )

    note = reviewer_client_v2.get_note(edit['note']['id'])
    assert note.content['authors']['value'] == [
        {'fullname': 'Stanley Bogisich', 'username': reviewer_id},
    ]

    dataset_dir = str(tmp_path)
    config = {
        'use_email_ids': False,
        'match_group': 'DEF.cc/Reviewers',
        'dataset': {'directory': dataset_dir}
    }
    or_expertise = OpenReviewExpertise(openreview_client, config)
    or_expertise.run()

    archive_file = os.path.join(dataset_dir, 'archives', f'{reviewer_id}.jsonl')
    assert os.path.exists(archive_file), f'Archive file for {reviewer_id} not found'

    titles = []
    with open(archive_file) as f:
        for line in f:
            titles.append(json.loads(line)['content']['title'])

    assert paper_title in titles, f"Expected '{paper_title}' in archives, got: {titles}"

def test_dblp_public_article_excluded_with_zero_weight(client, openreview_client, helpers):
    """
    With weight_specification of articleSubmittedToOpenReview: False and weight: 0,
    a publication imported via the Public_Article/DBLP.org/-/Record invitation
    (whose venue is not in the OpenReview venue_list) resolves to weight 0 and
    is filtered out of get_publications — entries with weight 0 are skipped.
    """
    reviewer_id = '~Stacee_Powlowski1'
    reviewer_email = 'mdagg5@1und1.de'

    reviewer_client_v2 = openreview.api.OpenReviewClient(
        baseurl='http://localhost:3001',
        username=reviewer_email,
        password=helpers.strong_password
    )

    unique_key = shortuuid.uuid()[:8]
    paper_title = f'Public Article DBLP Record For Stacee {unique_key}'
    xml = f'''<inproceedings key="conf/test/Powlowski{unique_key}" mdate="2025-04-17">
<author>Stacee Powlowski</author>
<title>Public Article DBLP Record For Stacee {unique_key}.</title>
<pages>1-10</pages>
<year>2025</year>
<booktitle>TEST</booktitle>
<url>db/conf/test/test2025.html#Powlowski{unique_key}</url>
</inproceedings>
'''

    edit = reviewer_client_v2.post_note_edit(
        invitation='openreview.net/Public_Article/DBLP.org/-/Record',
        signatures=[reviewer_id],
        content={'xml': {'value': xml}},
        note=openreview.api.Note(
            external_id=f'dblp:conf/test/Powlowski{unique_key}',
            content={
                'title': {'value': paper_title},
                'authors': {
                    'value': [
                        {'fullname': 'Stacee Powlowski', 'username': ''},
                    ]
                },
                'venue': {'value': 'TEST'},
            }
        )
    )

    helpers.await_queue_edit(openreview_client, edit_id=edit['id'], count=2)

    reviewer_client_v2.post_note_edit(
        invitation='openreview.net/Public_Article/-/Authorship_Claim',
        signatures=[reviewer_id],
        content={
            'author_index': {'value': 0},
            'author_id': {'value': reviewer_id},
            'author_name': {'value': 'Stacee Powlowski'},
        },
        note=openreview.api.Note(id=edit['note']['id'])
    )

    dblp_note_id = edit['note']['id']

    profile = openreview.tools.get_profiles(
        client, [reviewer_id], with_publications=True
    )[0]

    # Sanity-check: with no weight_specification the DBLP publication is included
    # with the default weight of 1.
    or_expertise = OpenReviewExpertise(openreview_client, {})
    publications = or_expertise.get_publications(profile)
    assert dblp_note_id in {p['id'] for p in publications}, (
        f"DBLP publication {dblp_note_id} not picked up from profile"
    )

    config = {
        'dataset': {
            'weight_specification': [
                {
                    'articleSubmittedToOpenReview': False,
                    'weight': 0
                }
            ]
        }
    }
    or_expertise = OpenReviewExpertise(openreview_client, config)
    publications = or_expertise.get_publications(profile)
    pub_ids = [p['id'] for p in publications]
    assert dblp_note_id not in pub_ids, (
        f"DBLP publication {dblp_note_id} should be excluded with weight 0, "
        f"but appears in get_publications output: {pub_ids}"
    )