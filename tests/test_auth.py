import time
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import openreview
import pytest

import expertise.service
import expertise.service.routes as routes
from conftest import Helpers

BASEURL_V2 = 'http://localhost:3001'
SUBMISSIONS = {'type': 'Note', 'submissions': [{'id': 'inline', 'title': 'A title', 'abstract': 'An abstract'}]}
JOB_REQUEST = {'name': 'auth', 'entityA': SUBMISSIONS, 'entityB': SUBMISSIONS, 'model': {'name': 'specter2+scincl'}}

PROTECTED_ENDPOINTS = [
    ('POST', '/expertise', {'json': JOB_REQUEST}),
    ('GET', '/expertise/status', {'query_string': {'jobId': 'missing'}}),
    ('GET', '/expertise/status/all', {}),
    ('GET', '/expertise/results', {'query_string': {'jobId': 'missing'}}),
    ('GET', '/expertise/results/all', {}),
    ('GET', '/expertise/metadata', {'query_string': {'jobId': 'missing'}}),
    ('DELETE', '/expertise/missing', {}),
]


def _reset_cached_service():
    routes.get_expertise_service.has_run = False
    routes.get_expertise_service.to_return = None


@pytest.fixture(scope='module')
def service():
    idle_worker = MagicMock()
    idle_worker.return_value.run = AsyncMock()
    _reset_cached_service()
    app = expertise.service.create_app(config={
        'LOG_FILE': 'pytest.log',
        'WORKING_DIR': './tests/jobs',
        'REDIS_CONFIG_DB': 5,
        'OPENREVIEW_BASEURL_V2': BASEURL_V2,
    })
    with patch('expertise.service.expertise.Worker', idle_worker), app.app_context():
        yield app.test_client()
    _reset_cached_service()


@pytest.fixture(scope='module')
def invalid():
    return jwt.encode({'user': {'id': '~Test_User1'}}, 'a key used only in this test file', algorithm='HS256')


@pytest.fixture(scope='module')
def expired(test_client):
    client = openreview.api.OpenReviewClient(
        baseurl=BASEURL_V2, username='test@mail.com', password=Helpers.strong_password
    )
    client.login_user('test@mail.com', Helpers.strong_password, expiresIn=1)
    time.sleep(2)
    return client.token


@pytest.mark.parametrize('token', ['invalid', 'expired'])
@pytest.mark.parametrize('method, path, arguments', PROTECTED_ENDPOINTS, ids=[f'{m} {p}' for m, p, _ in PROTECTED_ENDPOINTS])
def test_an_invalid_or_expired_login_is_refused(service, request, token, method, path, arguments):
    headers = {'Authorization': f'Bearer {request.getfixturevalue(token)}'}

    response = service.open(path, method=method, headers=headers, **arguments)

    assert response.status_code == 403, response.json
    assert 'Token has expired. Please log in again.' in response.json['message']


@pytest.mark.parametrize('header', ['', 'Bearer '])
def test_an_empty_token_is_refused(service, header):
    response = service.get('/expertise/status/all', headers={'Authorization': header})

    assert response.status_code == 403, response.json


def test_a_malformed_token_is_refused(service):
    response = service.get('/expertise/status/all', headers={'Authorization': 'Bearer not-a-token'})

    assert response.status_code == 403, response.json


@pytest.mark.parametrize('group_id', [None, 'openreview.net/Support', '~SomeFirstName_User1'])
def test_a_valid_login_is_accepted(service, openreview_client, test_client, group_id):
    caller = openreview.api.OpenReviewClient(baseurl=BASEURL_V2, token=openreview_client.token)
    if group_id:
        caller.impersonate(group_id)

    response = service.get('/expertise/status/all', headers=caller.headers)

    assert response.status_code == 200, response.json


@pytest.mark.parametrize('error, status', [
    ({'name': 'ForbiddenError', 'message': 'Refused by the API', 'status': 403}, 403),
    ({'name': 'Error', 'message': 'Refused by the API', 'status': 502}, 500),
    ('Refused by the API', 500),
], ids=['refusal', 'outage', 'unknown error'])
def test_only_a_refusal_by_the_api_is_reported_as_one(service, openreview_client, error, status):
    with patch('openreview.api.OpenReviewClient.get_group', side_effect=openreview.OpenReviewException(error)):
        response = service.get('/expertise/status/all', headers=openreview_client.headers)

    assert response.status_code == status, response.json
    assert 'Refused by the API' in response.json['message']
