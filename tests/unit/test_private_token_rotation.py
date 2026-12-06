"""Tests for in-place private token rotation.

These tests reuse the repository's current-user, pagination and retry
fixtures from ``tests/unit/conftest.py`` and ``tests/unit/test_gitlab.py``.
"""

from __future__ import annotations

import threading
import time

import pytest
import requests
import responses

import gitlab
from gitlab import GitlabAuthenticationChangedError
from tests.unit import helpers


@pytest.fixture
def resp_get_user():
    return {
        "method": responses.GET,
        "url": "http://localhost/api/v4/user",
        "json": {
            "id": 1,
            "username": "username",
            "web_url": "http://localhost/username",
        },
        "content_type": "application/json",
        "status": 200,
    }


old_token = "old_token"
new_token = "new_token"
used_token = "used_token"


def rotation_gl(token: str = old_token, **kwargs: object) -> gitlab.Gitlab:
    return gitlab.Gitlab(
        "http://localhost", private_token=token, private_token_rotation=True, **kwargs
    )


def _project_pages() -> tuple[dict, dict]:
    """Two pages of project data with a next link."""
    page_1 = {
        "method": responses.GET,
        "url": "http://localhost/api/v4/projects",
        "json": [{"id": 1, "name": "project1"}],
        "headers": {
            "X-Page": "1",
            "X-Next-Page": "2",
            "X-Per-Page": "1",
            "X-Total-Pages": "2",
            "X-Total": "2",
            "Link": (
                '<http://localhost/api/v4/projects?per_page=1&page=2>; rel="next"'
            ),
        },
        "content_type": "application/json",
        "status": 200,
        "match": helpers.MATCH_EMPTY_QUERY_PARAMS,
    }
    page_2 = {
        "method": responses.GET,
        "url": "http://localhost/api/v4/projects",
        "json": [{"id": 2, "name": "project2"}],
        "headers": {
            "X-Page": "2",
            "X-Next-Page": "",
            "X-Per-Page": "1",
            "X-Total-Pages": "2",
            "X-Total": "2",
        },
        "content_type": "application/json",
        "status": 200,
        "match": [
            responses.matchers.query_param_matcher({"per_page": "1", "page": "2"})
        ],
    }
    return page_1, page_2


class _BlockingBackend:
    """Block one backend request so a rotation can happen mid-flight."""

    def __init__(self, gl: gitlab.Gitlab, *, exc: Exception | None = None) -> None:
        self._original = gl._backend.http_request
        self._exc = exc
        self.started = threading.Event()
        self._release = threading.Event()

    def wait_started(self) -> None:
        assert self.started.wait(timeout=5)

    def release(self) -> None:
        self._release.set()


def _run_in_thread(func, backend: _BlockingBackend | None = None, *, wait: bool = True):
    result: dict = {}

    def target():
        try:
            result["value"] = func()
        except Exception as exc:  # surfaced by the caller
            result["error"] = exc

    thread = threading.Thread(target=target)
    thread.start()
    if wait:
        assert backend is not None
        backend.wait_started()
    return thread, result


def _block(gl: gitlab.Gitlab, *, exc: Exception | None = None) -> _BlockingBackend:
    blocking = _BlockingBackend(gl, exc=exc)
    original = gl._backend.http_request

    def http_request(*args, **kwargs):
        blocking.started.set()
        assert blocking._release.wait(timeout=5)
        if blocking._exc is not None:
            raise blocking._exc
        return original(*args, **kwargs)

    gl._backend.http_request = http_request
    return blocking


# --- Configuration / API surface -------------------------------------------------


def test_rotation_flag_is_off_by_default(gl):
    assert gl._private_token_rotation is False
    with pytest.raises(ValueError, match="not enabled"):
        gl.rotate_private_token(new_token)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"oauth_token": "token"},
        {"job_token": "token"},
        {"http_username": "u", "http_password": "p"},
    ],
    ids=["oauth", "job", "http-auth"],
)
def test_rotation_only_accepts_private_token_auth(kwargs):
    with pytest.raises(ValueError, match="only supports private token"):
        gitlab.Gitlab("http://localhost", private_token_rotation=True, **kwargs)


def test_rotation_requires_an_initial_private_token():
    with pytest.raises(ValueError, match="private_token"):
        gitlab.Gitlab("http://localhost", private_token_rotation=True)


@pytest.mark.parametrize(
    "token", ["", "   ", "with space", "with\ttab", "with\nnewline"]
)
def test_rotation_initial_token_must_be_nonempty_without_whitespace(token):
    with pytest.raises(ValueError, match="private_token"):
        gitlab.Gitlab(
            "http://localhost", private_token=token, private_token_rotation=True
        )


@pytest.mark.parametrize(
    "token", ["", "   ", "with space", "with\ttab", "with\nnewline"]
)
def test_rotation_rejects_bad_new_token_without_state_change(token):
    gl = rotation_gl()
    auth_before = gl._auth
    generation_before = gl._auth_generation
    with pytest.raises(ValueError, match="new_token"):
        gl.rotate_private_token(token)
    assert gl.private_token == old_token
    assert gl._auth is auth_before
    assert gl._auth_generation == generation_before


def test_rotation_makes_no_network_call():
    with responses.RequestsMock() as rsps:
        gl = rotation_gl()
        assert gl.rotate_private_token(new_token) is None
        assert len(rsps.calls) == 0


def test_rotation_back_to_previously_used_token_counts_as_switch():
    gl = rotation_gl()
    gl.rotate_private_token(new_token)
    assert gl._auth_generation == 1
    gl.rotate_private_token(used_token)
    assert gl._auth_generation == 2
    gl.rotate_private_token(old_token)
    assert gl._auth_generation == 3
    assert gl.private_token == old_token


# --- Basic switch behaviour ------------------------------------------------------


@responses.activate
def test_rotation_success_resets_user(resp_get_user):
    responses.add(**resp_get_user)
    gl = rotation_gl()
    gl.auth()
    assert gl.user.username == "username"

    assert gl.rotate_private_token(new_token) is None
    assert gl.user is None


@responses.activate
def test_new_requests_use_new_token():
    responses.add(method=responses.GET, url="http://localhost/api/v4/user", json={})
    gl = rotation_gl()
    gl.rotate_private_token(new_token)
    gl.http_get("/user")

    assert responses.calls[0].request.headers["PRIVATE-TOKEN"] == new_token


@responses.activate
def test_top_level_managers_keep_working_after_rotation():
    """``gl.projects`` etc. follow the connection's new identity."""
    responses.add(method=responses.GET, url="http://localhost/api/v4/projects", json=[])
    gl = rotation_gl()
    gl.rotate_private_token(new_token)
    gl.projects.list()

    assert responses.calls[0].request.headers["PRIVATE-TOKEN"] == new_token


@responses.activate
def test_failed_rotation_leaves_user_in_place(resp_get_user):
    responses.add(**resp_get_user)
    gl = rotation_gl()
    gl.auth()
    user = gl.user

    with pytest.raises(ValueError):
        gl.rotate_private_token("bad token")

    assert gl.user is user


@responses.activate
def test_without_rotation_original_usage_is_unchanged():
    responses.add(method=responses.GET, url="http://localhost/api/v4/user", json={})
    gl = gitlab.Gitlab("http://localhost", private_token=old_token)
    gl.http_get("/user")
    assert responses.calls[0].request.headers["PRIVATE-TOKEN"] == old_token


# --- In-flight requests ----------------------------------------------------------


@responses.activate
def test_in_flight_response_is_discarded_after_rotation():
    responses.add(method=responses.GET, url="http://localhost/api/v4/user", json={})
    gl = rotation_gl()
    blocking = _block(gl)

    thread, result = _run_in_thread(lambda: gl.http_get("/user"), blocking)
    gl.rotate_private_token(new_token)
    blocking.release()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert isinstance(result.get("error"), GitlabAuthenticationChangedError)
    assert "value" not in result


@responses.activate
def test_in_flight_transport_error_raises_without_retry():
    responses.add(method=responses.GET, url="http://localhost/api/v4/user", json={})
    gl = rotation_gl(retry_transient_errors=True)
    blocking = _block(gl, exc=requests.ConnectionError("Connection aborted."))

    thread, result = _run_in_thread(lambda: gl.http_get("/user"), blocking)
    gl.rotate_private_token(new_token)
    blocking.release()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert isinstance(result.get("error"), GitlabAuthenticationChangedError)
    # No retry attempt reached the network.
    assert len(responses.calls) == 0


@responses.activate
def test_stale_auth_does_not_write_user(resp_get_user):
    responses.add(**resp_get_user)
    gl = rotation_gl()
    blocking = _block(gl)

    thread, result = _run_in_thread(gl.auth, blocking)
    gl.rotate_private_token(new_token)
    blocking.release()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert isinstance(result.get("error"), GitlabAuthenticationChangedError)
    assert gl.user is None


@responses.activate
def test_rotation_during_retry_sleep_does_not_retry_with_new_token(monkeypatch):
    """A retry that becomes due after the switch must not use the new token."""
    sleeping = threading.Event()
    wake = threading.Event()
    original_sleep = time.sleep

    def controlled_sleep(seconds):
        sleeping.set()
        assert wake.wait(timeout=5)
        original_sleep(0)

    monkeypatch.setattr(time, "sleep", controlled_sleep)

    url = "http://localhost/api/v4/user"

    def request_callback(request):
        return (500, {}, "[]")

    responses.add_callback(
        method=responses.GET,
        url=url,
        callback=request_callback,
        content_type="application/json",
    )

    gl = rotation_gl(retry_transient_errors=True)
    thread, result = _run_in_thread(lambda: gl.http_get("/user"), wait=False)
    assert sleeping.wait(timeout=5)
    gl.rotate_private_token(new_token)
    wake.set()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert isinstance(result.get("error"), GitlabAuthenticationChangedError)
    # Only the original request was sent; there is no retry under new_token.
    assert len(responses.calls) == 1
    assert responses.calls[0].request.headers["PRIVATE-TOKEN"] == old_token


# --- Pagination ------------------------------------------------------------------


@responses.activate
def test_iterator_raises_after_rotation_and_skips_next_page():
    page_1, page_2 = _project_pages()
    responses.add(**page_1)
    # Page 2 is intentionally registered so that a stray fetch would succeed
    # and be detectable rather than fail for the wrong reason.
    responses.add(**page_2)

    gl = rotation_gl()
    it = gl.projects.list(iterator=True)
    first = next(it)
    assert first.name == "project1"

    gl.rotate_private_token(new_token)

    with pytest.raises(GitlabAuthenticationChangedError):
        next(it)
    # Buffered items are not delivered and the next page is not requested.
    assert len(responses.calls) == 1


@responses.activate
def test_iterator_buffered_items_not_delivered_after_rotation():
    """Items still buffered on the current page are not delivered either."""
    page_1 = {
        "method": responses.GET,
        "url": "http://localhost/api/v4/projects",
        "json": [{"id": 1, "name": "project1"}, {"id": 2, "name": "project2"}],
        "headers": {
            "X-Page": "1",
            "X-Next-Page": "2",
            "X-Per-Page": "2",
            "X-Total-Pages": "2",
            "X-Total": "4",
            "Link": (
                '<http://localhost/api/v4/projects?per_page=2&page=2>; rel="next"'
            ),
        },
        "content_type": "application/json",
        "status": 200,
        "match": helpers.MATCH_EMPTY_QUERY_PARAMS,
    }
    responses.add(**page_1)

    gl = rotation_gl()
    it = gl.projects.list(iterator=True)
    assert next(it).name == "project1"
    # One item remains buffered locally, and a next page exists.

    gl.rotate_private_token(new_token)

    with pytest.raises(GitlabAuthenticationChangedError):
        next(it)
    # Neither the buffered item nor page two was delivered / requested.
    assert len(responses.calls) == 1


@responses.activate
def test_previously_returned_objects_still_readable_after_rotation():
    page_1, _ = _project_pages()
    responses.add(**page_1)

    gl = rotation_gl()
    it = gl.projects.list(iterator=True)
    project = next(it)

    gl.rotate_private_token(new_token)

    assert project.name == "project1"


@responses.activate
def test_in_flight_next_page_is_discarded_after_rotation():
    """A page fetch already in progress when the token changes is discarded."""
    page_1, page_2 = _project_pages()
    responses.add(**page_1)
    responses.add(**page_2)

    gl = rotation_gl()
    it = gl.projects.list(iterator=True)
    assert next(it).name == "project1"
    # Page 1 holds a single item, so the next next() call would fetch page 2.

    blocking = _block(gl)

    def fetch_page_two():
        return next(it)

    thread, result = _run_in_thread(fetch_page_two, blocking)
    gl.rotate_private_token(new_token)
    blocking.release()
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert isinstance(result.get("error"), GitlabAuthenticationChangedError)
    # The page-2 response was received but discarded, not delivered.
    assert result.get("error") is not None
    assert "value" not in result
    # The in-flight page-2 request still used the old token.
    assert responses.calls[-1].request.headers["PRIVATE-TOKEN"] == old_token


# --- Current user sub-managers ---------------------------------------------------


@responses.activate
def test_saved_user_emails_list_raises_before_request_after_rotation(resp_get_user):
    responses.add(**resp_get_user)
    gl = rotation_gl()
    gl.auth()
    u = gl.user
    gl.rotate_private_token(new_token)

    with pytest.raises(GitlabAuthenticationChangedError):
        u.emails.list(get_all=True)
    assert len(responses.calls) == 1  # only the initial auth request


@responses.activate
def test_prefetched_emails_manager_raises_after_rotation(resp_get_user):
    responses.add(**resp_get_user)
    gl = rotation_gl()
    gl.auth()
    u = gl.user
    emails = u.emails
    gl.rotate_private_token(new_token)

    with pytest.raises(GitlabAuthenticationChangedError):
        emails.list(get_all=True)
    assert len(responses.calls) == 1


@responses.activate
def test_reauthenticated_user_emails_list_works(resp_get_user):
    responses.add(**resp_get_user)
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/user/emails",
        json=[{"id": 1, "email": "a@example.com"}],
        match=helpers.MATCH_EMPTY_QUERY_PARAMS,
    )
    gl = rotation_gl()
    gl.rotate_private_token(new_token)
    gl.auth()
    emails = gl.user.emails.list(get_all=True)
    assert emails[0].email == "a@example.com"
    assert responses.calls[-1].request.headers["PRIVATE-TOKEN"] == new_token
