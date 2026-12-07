"""Tests for the REST origin guard (``rest_origin_guard=True``)."""

import pytest
import requests
import responses

import gitlab
from gitlab.exceptions import GitlabOriginError
from tests.unit import helpers


@pytest.fixture
def gl_guard():
    return gitlab.Gitlab(
        "http://localhost",
        private_token="private_token",
        ssl_verify=True,
        api_version="4",
        rest_origin_guard=True,
    )


@pytest.fixture
def gl_guard_retry():
    return gitlab.Gitlab(
        "http://localhost",
        private_token="private_token",
        ssl_verify=True,
        api_version="4",
        retry_transient_errors=True,
        rest_origin_guard=True,
    )


def add_projects_page(projects, *, next_url=None, match=None):
    """Register one page of a paginated ``/projects`` response."""
    headers = {}
    if next_url is not None:
        headers["Link"] = f'<{next_url}>; rel="next"'
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/projects",
        json=projects,
        headers=headers,
        status=200,
        match=match if match is not None else helpers.MATCH_EMPTY_QUERY_PARAMS,
    )


@pytest.mark.parametrize(
    "url",
    [
        "not-a-url",
        "//localhost",
        "ftp://localhost",
        "http://",
        "http://user@localhost",
        "http://user:pass@localhost",
        "http://localhost:not-a-port",
    ],
)
def test_origin_guard_invalid_base_url_raises_value_error(url):
    with pytest.raises(ValueError):
        gitlab.Gitlab(url, rest_origin_guard=True)


@pytest.mark.parametrize(
    "url",
    [
        "http://localhost",
        "http://localhost:8080",
        "https://localhost",
        "https://localhost:8443/gitlab",
        "HTTP://LOCALHOST",
    ],
)
def test_origin_guard_valid_base_url(url):
    gitlab.Gitlab(url, rest_origin_guard=True)


@pytest.mark.parametrize("url", ["not-a-url", "http://user:pass@localhost"])
def test_invalid_base_url_accepted_without_guard(url):
    gitlab.Gitlab(url)


@responses.activate
def test_http_request_same_origin_allowed(gl_guard):
    url = "http://localhost/api/v4/projects"
    responses.add(
        method=responses.GET,
        url=url,
        json=[{"name": "project1"}],
        status=200,
        match=helpers.MATCH_EMPTY_QUERY_PARAMS,
    )

    http_r = gl_guard.http_request("get", "/projects")

    assert http_r.status_code == 200
    assert responses.assert_call_count(url, 1) is True


@responses.activate
@pytest.mark.parametrize(
    "base_url,target_url,allowed",
    [
        # default ports are normalized: http is 80, https is 443
        ("http://localhost", "http://localhost:80/api/v4/projects", True),
        ("http://localhost:80", "http://localhost/api/v4/projects", True),
        ("https://localhost", "https://localhost:443/api/v4/projects", True),
        # host case is ignored
        ("http://localhost", "http://LOCALHOST/api/v4/projects", True),
        # different scheme, host or port is refused
        ("http://localhost", "https://localhost/api/v4/projects", False),
        ("http://localhost:8080", "http://localhost/api/v4/projects", False),
        ("http://localhost", "http://localhost:8080/api/v4/projects", False),
        ("http://localhost", "http://otherhost/api/v4/projects", False),
        # credentials in the address are refused
        ("http://localhost", "http://user:pass@localhost/api/v4/projects", False),
    ],
)
def test_http_request_origin_matching(base_url, target_url, allowed):
    gl = gitlab.Gitlab(base_url, rest_origin_guard=True)
    responses.add(method=responses.GET, url=target_url, json=[], status=200)

    if allowed:
        assert gl.http_request("get", target_url).status_code == 200
        assert len(responses.calls) == 1
    else:
        with pytest.raises(GitlabOriginError):
            gl.http_request("get", target_url)
        # the refused request was not sent
        assert len(responses.calls) == 0


@responses.activate
def test_refused_initial_request_not_sent(gl_guard_retry):
    responses.add(
        method=responses.GET,
        url="http://evil.example/api/v4/projects",
        json=[],
        status=200,
    )

    with pytest.raises(GitlabOriginError):
        gl_guard_retry.http_request("get", "http://evil.example/api/v4/projects")

    assert len(responses.calls) == 0


@responses.activate
def test_get_redirect_same_origin_followed(gl_guard):
    start = "http://localhost/api/v4/user"
    target = "http://localhost/api/v4/user/status"
    responses.add(
        method=responses.GET,
        url=start,
        status=302,
        headers={"Location": target},
        match=helpers.MATCH_EMPTY_QUERY_PARAMS,
    )
    responses.add(
        method=responses.GET,
        url=target,
        json={"status": "ok"},
        status=200,
        match=helpers.MATCH_EMPTY_QUERY_PARAMS,
    )

    http_r = gl_guard.http_request("get", "/user")

    assert http_r.status_code == 200
    assert http_r.json() == {"status": "ok"}
    # the method is unchanged and the intermediate response is in the history
    assert http_r.request.method == "GET"
    assert [r.status_code for r in http_r.history] == [302]
    assert http_r.history[0].url == start
    assert len(responses.calls) == 2


@responses.activate
def test_head_redirect_same_origin_followed(gl_guard):
    start = "http://localhost/api/v4/user"
    target = "http://localhost/api/v4/user/status"
    responses.add(
        method=responses.HEAD, url=start, status=301, headers={"Location": target}
    )
    responses.add(
        method=responses.HEAD, url=target, status=200, headers={"X-Total": "1"}
    )

    headers = gl_guard.http_head("/user")

    assert headers["X-Total"] == "1"
    assert [call.request.method for call in responses.calls] == ["HEAD", "HEAD"]


@responses.activate
def test_redirect_scheme_and_host_case_insensitive(gl_guard):
    start = "http://localhost/api/v4/user"
    responses.add(
        method=responses.GET,
        url=start,
        status=302,
        headers={"Location": "HTTP://LOCALHOST/api/v4/user/status"},
    )
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/user/status",
        json={"status": "ok"},
        status=200,
    )

    http_r = gl_guard.http_request("get", "/user")

    assert http_r.status_code == 200
    assert len(responses.calls) == 2


@responses.activate
def test_relative_redirects_resolved_per_hop(gl_guard):
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/chain/start",
        status=302,
        headers={"Location": "../other"},
    )
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/other",
        status=302,
        headers={"Location": "final"},
    )
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/final",
        json={"ok": True},
        status=200,
    )

    http_r = gl_guard.http_request("get", "/chain/start")

    assert http_r.status_code == 200
    # each relative Location was resolved against the hop that received it
    assert [r.url for r in http_r.history] == [
        "http://localhost/api/v4/chain/start",
        "http://localhost/api/v4/other",
    ]


@responses.activate
def test_redirect_to_other_origin_refused(gl_guard):
    start = "http://localhost/api/v4/user"
    responses.add(
        method=responses.GET,
        url=start,
        status=302,
        headers={"Location": "http://evil.example/api/v4/user"},
    )

    with pytest.raises(GitlabOriginError):
        gl_guard.http_request("get", "/user")

    # only the initial request was sent
    assert len(responses.calls) == 1
    assert responses.calls[0].request.url == start


@responses.activate
def test_redirect_to_url_with_credentials_refused(gl_guard):
    start = "http://localhost/api/v4/user"
    responses.add(
        method=responses.GET,
        url=start,
        status=302,
        headers={"Location": "http://user:pass@localhost/api/v4/user"},
    )

    with pytest.raises(GitlabOriginError):
        gl_guard.http_request("get", "/user")

    assert len(responses.calls) == 1


@responses.activate
def test_redirect_to_non_http_url_refused(gl_guard):
    start = "http://localhost/api/v4/user"
    responses.add(
        method=responses.GET,
        url=start,
        status=302,
        headers={"Location": "ftp://localhost/api/v4/user"},
    )

    with pytest.raises(GitlabOriginError):
        gl_guard.http_request("get", "/user")

    assert len(responses.calls) == 1


@responses.activate
def test_post_redirect_not_followed(gl_guard):
    url = "http://localhost/api/v4/projects"
    responses.add(
        method=responses.POST,
        url=url,
        status=302,
        headers={"Location": "http://localhost/api/v4/other"},
    )

    # only GET and HEAD follow redirects: the 302 is the final response
    with pytest.raises(gitlab.GitlabHttpError) as exc_info:
        gl_guard.http_request("post", "/projects")

    assert exc_info.value.response_code == 302
    assert len(responses.calls) == 1


@responses.activate
def test_redirect_three_hops_allowed(gl_guard):
    for hop in range(3):
        responses.add(
            method=responses.GET,
            url=f"http://localhost/api/v4/hop{hop}",
            status=302,
            headers={"Location": f"http://localhost/api/v4/hop{hop + 1}"},
        )
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/hop3",
        json={"ok": True},
        status=200,
    )

    http_r = gl_guard.http_request("get", "/hop0")

    assert http_r.status_code == 200
    assert len(http_r.history) == 3
    assert len(responses.calls) == 4


@responses.activate
def test_redirect_fourth_hop_refused(gl_guard):
    for hop in range(4):
        responses.add(
            method=responses.GET,
            url=f"http://localhost/api/v4/hop{hop}",
            status=302,
            headers={"Location": f"http://localhost/api/v4/hop{hop + 1}"},
        )

    with pytest.raises(GitlabOriginError):
        gl_guard.http_request("get", "/hop0")

    # the initial request plus the three allowed hops were sent
    assert len(responses.calls) == 4


@responses.activate
def test_redirect_hop_budget_shared_with_retries(gl_guard_retry):
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/start",
        status=302,
        headers={"Location": "http://localhost/api/v4/a"},
    )
    responses.add(
        method=responses.GET, url="http://localhost/api/v4/a", json={}, status=500
    )
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/a",
        status=302,
        headers={"Location": "http://localhost/api/v4/b"},
    )
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/b",
        status=302,
        headers={"Location": "http://localhost/api/v4/c"},
    )
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/c",
        status=302,
        headers={"Location": "http://localhost/api/v4/d"},
    )

    with pytest.raises(GitlabOriginError):
        gl_guard_retry.http_request("get", "/start", retry_transient_errors=True)

    # /start, /a (500), /a (retry), /b, /c: the redirect to /d would be the
    # fourth hop of the call and is refused
    assert [call.request.url for call in responses.calls] == [
        "http://localhost/api/v4/start",
        "http://localhost/api/v4/a",
        "http://localhost/api/v4/a",
        "http://localhost/api/v4/b",
        "http://localhost/api/v4/c",
    ]


@responses.activate
def test_origin_error_not_retried(gl_guard_retry):
    start = "http://localhost/api/v4/user"
    responses.add(
        method=responses.GET,
        url=start,
        status=302,
        headers={"Location": "http://evil.example/api/v4/user"},
    )

    with pytest.raises(GitlabOriginError):
        gl_guard_retry.http_request("get", "/user", retry_transient_errors=True)

    assert len(responses.calls) == 1


@responses.activate
def test_cross_origin_redirect_allowed_without_guard(gl):
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/user",
        status=302,
        headers={"Location": "http://elsewhere.example/api/v4/user"},
    )
    responses.add(
        method=responses.GET,
        url="http://elsewhere.example/api/v4/user",
        json={"ok": True},
        status=200,
    )

    http_r = gl.http_request("get", "/user")

    assert http_r.status_code == 200
    assert len(http_r.history) == 1


@responses.activate
def test_shared_session_clients_have_independent_guards():
    session = requests.Session()
    default_max_redirects = session.max_redirects
    gl_one = gitlab.Gitlab("http://localhost", rest_origin_guard=True, session=session)
    gl_two = gitlab.Gitlab(
        "http://other.local", rest_origin_guard=True, session=session
    )
    gl_open = gitlab.Gitlab("http://localhost", session=session)

    responses.add(method=responses.GET, url="http://localhost/api/v4/projects", json=[])
    responses.add(
        method=responses.GET, url="http://other.local/api/v4/projects", json=[]
    )

    # each guarded client only reaches its own origin
    assert gl_one.http_request("get", "/projects").status_code == 200
    assert gl_two.http_request("get", "/projects").status_code == 200
    with pytest.raises(GitlabOriginError):
        gl_one.http_request("get", "http://other.local/api/v4/projects")
    with pytest.raises(GitlabOriginError):
        gl_two.http_request("get", "http://localhost/api/v4/projects")

    # a client without the guard sharing the session is unaffected
    assert (
        gl_open.http_request("get", "http://other.local/api/v4/projects").status_code
        == 200
    )

    # the shared session's own configuration is untouched
    assert session.max_redirects == default_max_redirects
    assert len(responses.calls) == 3


@responses.activate
def test_response_hook_modified_location_is_used():
    session = requests.Session()
    hook_calls = []

    def rewrite_location(response, *args, **kwargs):
        hook_calls.append(response.url)
        if response.is_redirect:
            response.headers["Location"] = "/api/v4/user/status"
        return response

    session.hooks["response"].append(rewrite_location)
    gl = gitlab.Gitlab("http://localhost", rest_origin_guard=True, session=session)
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/user",
        status=302,
        headers={"Location": "http://evil.example/api/v4/user"},
    )
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/user/status",
        json={"status": "ok"},
        status=200,
    )

    http_r = gl.http_request("get", "/user")

    # the hook rewrote the cross-origin Location to a same-origin one
    assert http_r.status_code == 200
    # the hook ran exactly once per response, redirect included
    assert hook_calls == [
        "http://localhost/api/v4/user",
        "http://localhost/api/v4/user/status",
    ]


@responses.activate
def test_response_hook_modified_location_to_other_origin_refused():
    session = requests.Session()

    def rewrite_location(response, *args, **kwargs):
        if response.is_redirect:
            response.headers["Location"] = "http://evil.example/api/v4/user"
        return response

    session.hooks["response"].append(rewrite_location)
    gl = gitlab.Gitlab("http://localhost", rest_origin_guard=True, session=session)
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/user",
        status=302,
        headers={"Location": "/api/v4/user/status"},
    )

    with pytest.raises(GitlabOriginError):
        gl.http_request("get", "/user")

    assert len(responses.calls) == 1


@responses.activate
def test_next_link_status_end(gl_guard):
    add_projects_page([{"name": "project1"}])

    it = gl_guard.projects.list(iterator=True)

    assert it.next_link_status == "end"
    assert [project.name for project in it] == ["project1"]
    assert it.next_link_status == "end"


@responses.activate
def test_next_link_status_ready(gl_guard):
    add_projects_page(
        [{"name": "project1"}],
        next_url="http://localhost/api/v4/projects?page=2&per_page=1",
    )
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/projects",
        json=[{"name": "project2"}],
        status=200,
        match=[responses.matchers.query_param_matcher({"page": "2", "per_page": "1"})],
    )

    it = gl_guard.projects.list(iterator=True)
    assert len(responses.calls) == 1
    # checking the status performs no request
    assert it.next_link_status == "ready"
    assert len(responses.calls) == 1

    assert [project.name for project in it] == ["project1", "project2"]
    assert it.next_link_status == "end"
    assert len(responses.calls) == 2


@responses.activate
def test_next_link_status_blocked(gl_guard):
    add_projects_page(
        [{"name": "project1"}], next_url="http://evil.example/api/v4/projects?page=2"
    )

    with pytest.warns(UserWarning, match="base URL"):
        it = gl_guard.projects.list(iterator=True)
    assert it.next_link_status == "blocked"
    # the current page is still fully readable
    assert next(it).name == "project1"
    # fetching the blocked page raises and sends nothing
    with pytest.raises(GitlabOriginError):
        next(it)
    assert len(responses.calls) == 1
    # the iteration is over afterwards
    with pytest.raises(StopIteration):
        next(it)
    assert it.next_link_status == "blocked"


@responses.activate
def test_next_link_status_ready_with_keep_base_url():
    gl = gitlab.Gitlab("http://localhost", rest_origin_guard=True, keep_base_url=True)
    add_projects_page(
        [{"name": "project1"}],
        next_url="http://gitlab.internal/api/v4/projects?page=2&per_page=1",
    )
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/projects",
        json=[{"name": "project2"}],
        status=200,
        match=[responses.matchers.query_param_matcher({"page": "2", "per_page": "1"})],
    )

    it = gl.projects.list(iterator=True)

    # the next URL was rewritten to the configured base URL and is allowed
    assert it.next_link_status == "ready"
    assert [project.name for project in it] == ["project1", "project2"]


@responses.activate
def test_next_link_status_ready_without_guard(gl):
    add_projects_page(
        [{"name": "project1"}], next_url="http://evil.example/api/v4/projects?page=2"
    )

    with pytest.warns(UserWarning, match="base URL"):
        it = gl.projects.list(iterator=True)

    # without the guard no address is blocked
    assert it.next_link_status == "ready"


@responses.activate
def test_ready_page_follows_same_origin_redirect(gl_guard):
    add_projects_page(
        [{"name": "project1"}],
        next_url="http://localhost/api/v4/projects?page=2&per_page=1",
    )
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/projects",
        status=302,
        headers={
            "Location": "http://localhost/api/v4/projects"
            "?page=2&per_page=1&redirected=1"
        },
        match=[responses.matchers.query_param_matcher({"page": "2", "per_page": "1"})],
    )
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/projects",
        json=[{"name": "project2"}],
        status=200,
        match=[
            responses.matchers.query_param_matcher(
                {"page": "2", "per_page": "1", "redirected": "1"}
            )
        ],
    )

    it = gl_guard.projects.list(iterator=True)

    assert it.next_link_status == "ready"
    assert [project.name for project in it] == ["project1", "project2"]


@responses.activate
def test_ready_page_redirect_rejected(gl_guard):
    add_projects_page(
        [{"name": "project1"}],
        next_url="http://localhost/api/v4/projects?page=2&per_page=1",
    )
    responses.add(
        method=responses.GET,
        url="http://localhost/api/v4/projects",
        status=302,
        headers={"Location": "http://evil.example/api/v4/projects?page=2&per_page=1"},
        match=[responses.matchers.query_param_matcher({"page": "2", "per_page": "1"})],
    )

    it = gl_guard.projects.list(iterator=True)
    assert it.next_link_status == "ready"
    assert next(it).name == "project1"

    # the redirect target is not same-origin: the page fetch is refused
    with pytest.raises(GitlabOriginError):
        next(it)
    # no item of the refused page was delivered and the iteration is over
    assert it.next_link_status == "blocked"
    with pytest.raises(StopIteration):
        next(it)
    # only page 1 and the refused redirect response were requested
    assert len(responses.calls) == 2
