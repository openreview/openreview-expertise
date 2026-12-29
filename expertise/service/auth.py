"""Authentication helpers for the expertise service."""

from functools import wraps

import openreview
from flask import current_app, g, jsonify, request

from .responses import format_error
from .utils import get_user_id


PUBLIC_GROUP_ID = 'everyone'


def get_client(token):
    """Return an OpenReview v2 client for the provided token."""
    return openreview.api.OpenReviewClient(token=token, baseurl=current_app.config['OPENREVIEW_BASEURL_V2'])


def _verify_token(openreview_client):
    # Only the API knows whether a login is still valid, and every user can read this group.
    openreview_client.get_group(PUBLIC_GROUP_ID)


def _refusal_status(error):
    details = error.args[0] if error.args else None
    api_status = details.get('status') if isinstance(details, dict) else None
    return 403 if api_status in (401, 403) else 500


def require_auth(func):
    """Decorator that enforces Authorization header and populates flask.g clients."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        token = request.headers.get('Authorization', '').replace('Bearer ', '').strip()
        if not token:
            current_app.logger.error('No Authorization token in headers')
            return jsonify(format_error(403, 'Forbidden: No Authorization token in headers')), 403

        try:
            or_client_v2 = get_client(token)
            _verify_token(or_client_v2)
            user_id = get_user_id(or_client_v2)
        except openreview.OpenReviewException as error_handle:
            current_app.logger.error(str(error_handle), exc_info=True)
            status = _refusal_status(error_handle)
            return jsonify(format_error(status, str(error_handle))), status
        except Exception as error_handle:  # pylint: disable=broad-except
            current_app.logger.error(str(error_handle), exc_info=True)
            return jsonify(format_error(500, f'Internal server error: {error_handle}')), 500

        if not user_id:
            current_app.logger.error('No Authorization token in headers')
            return jsonify(format_error(403, 'Forbidden: No Authorization token in headers')), 403

        g.or_client_v2 = or_client_v2
        g.user_id = user_id

        return func(*args, **kwargs)

    return wrapper

