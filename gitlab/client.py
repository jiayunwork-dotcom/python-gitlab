"""Wrapper for the GitLab API."""

from __future__ import annotations

import os
import re
from typing import Any, BinaryIO, cast, TYPE_CHECKING
from urllib import parse

import requests

import gitlab
import gitlab.config
import gitlab.const
import gitlab.exceptions
from gitlab import _backends, utils

try:
    import gql
    import gql.transport.exceptions
    import graphql
    import httpx

    from ._backends.graphql import GitlabAsyncTransport, GitlabTransport

    _GQL_INSTALLED = True
except ImportError:  # pragma: no cover
    _GQL_INSTALLED = False


REDIRECT_MSG = (
    "python-gitlab detected a {status_code} ({reason!r}) redirection. You must update "
    "your GitLab URL to the correct URL to avoid issues. The redirection was from: "
    "{source!r} to {target!r}"
)


# https://docs.gitlab.com/ee/api/#offset-based-pagination
_PAGINATION_URL = (
    f"https://python-gitlab.readthedocs.io/en/v{gitlab.__version__}/"
    f"api-usage.html#pagination"
)

_AUTH_CHANGED_MSG = (
    "The GitLab authentication identity changed while this request was in "
    "progress. The response belongs to the previous authentication and is "
    "discarded."
)

#: Default port per scheme, used to compare request origins when the REST
#: origin guard is enabled.
_ORIGIN_DEFAULT_PORTS = {"http": 80, "https": 443}

#: Redirect status codes the REST origin guard follows for GET and HEAD
#: requests carrying a Location header.
_ORIGIN_GUARD_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})

#: Maximum number of redirect hops a single ``http_request`` call follows
#: when the REST origin guard is enabled. Retries share the same budget.
_ORIGIN_GUARD_MAX_HOPS = 3

# Request methods on a ``Gitlab`` instance that must be refused when used
# through an authentication-bound view whose identity is no longer current.
_REQUEST_METHODS = frozenset(
    {
        "http_request",
        "http_get",
        "http_head",
        "http_list",
        "http_post",
        "http_put",
        "http_patch",
        "http_delete",
    }
)


class _AuthBoundGitlab:
    """A restricted view of a :class:`Gitlab` connection tied to one identity.

    It behaves like the wrapped connection for configuration access but
    refuses to issue any request once the connection's authentication
    identity has changed (for example after
    :meth:`Gitlab.rotate_private_token`). This is what makes managers
    attached to objects created before a token swap fail instead of silently
    issuing requests under the new identity.
    """

    def __init__(self, gl: Gitlab, auth_generation: int) -> None:
        self._gl = gl
        self._auth_generation = auth_generation

    def __getstate__(self) -> dict[str, Any]:
        return {"_gl": self._gl, "_auth_generation": self._auth_generation}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)

    def __eq__(self, other: object) -> bool:
        return self._gl == other

    def __hash__(self) -> int:
        return hash(self._gl)

    def __repr__(self) -> str:
        return f"<{type(self).__name__} generation={self._auth_generation}>"

    def _check_auth_generation(self, generation: int) -> None:
        self._gl._check_auth_generation(generation)

    def _bind_auth_generation(self, auth_generation: int) -> _AuthBoundGitlab:
        return self._gl._bind_auth_generation(auth_generation)

    def __getattr__(self, name: str) -> Any:
        # Guard against recursion when the instance state has not been set
        # yet (for example while unpickling).
        if name == "_gl":
            raise AttributeError(name)
        target = getattr(self._gl, name)
        if name not in _REQUEST_METHODS:
            return target

        generation = self._auth_generation

        def request(*args: Any, **kwargs: Any) -> Any:
            self._gl._check_auth_generation(generation)
            return target(*args, **kwargs)

        return request


class Gitlab:
    """Represents a GitLab server connection.

    Args:
        url: The URL of the GitLab server (defaults to https://gitlab.com).
        private_token: The user private token
        oauth_token: An oauth token
        job_token: A CI job token
        ssl_verify: Whether SSL certificates should be validated. If
            the value is a string, it is the path to a CA file used for
            certificate validation.
        timeout: Timeout to use for requests to the GitLab server.
        http_username: Username for HTTP authentication
        http_password: Password for HTTP authentication
        api_version: Gitlab API version to use (support for 4 only)
        pagination: Can be set to 'keyset' to use keyset pagination
        order_by: Set order_by globally
        user_agent: A custom user agent to use for making HTTP requests.
        retry_transient_errors: Whether to retry after 500, 502, 503, 504
            or 52x responses. Defaults to False.
        keep_base_url: keep user-provided base URL for pagination if it
            differs from response headers
        rest_origin_guard: Only send REST requests to the origin (scheme,
            host and port) of ``url``. The initial request, retries and
            redirects are checked; redirects are followed for GET and HEAD
            requests only, at most 3 hops per request. Refused requests
            raise :class:`gitlab.exceptions.GitlabOriginError` and are not
            sent. Defaults to False.
        private_token_rotation: Enable in-place rotation of the private token
            via :meth:`rotate_private_token`. When enabled, only
            ``private_token`` authentication is accepted and both the initial
            and the new token must be non-empty strings without whitespace.
            Defaults to False.

    Keyword Args:
        requests.Session session: HTTP Requests Session
        RequestsBackend backend: Backend that will be used to make http requests
    """

    _auth: requests.auth.AuthBase | None

    def __init__(
        self,
        url: str | None = None,
        private_token: str | None = None,
        oauth_token: str | None = None,
        job_token: str | None = None,
        ssl_verify: bool | str = True,
        http_username: str | None = None,
        http_password: str | None = None,
        timeout: float | None = None,
        api_version: str = "4",
        per_page: int | None = None,
        pagination: str | None = None,
        order_by: str | None = None,
        user_agent: str = gitlab.const.USER_AGENT,
        retry_transient_errors: bool = False,
        keep_base_url: bool = False,
        rest_origin_guard: bool = False,
        private_token_rotation: bool = False,
        **kwargs: Any,
    ) -> None:
        self._api_version = str(api_version)
        self._server_version: str | None = None
        self._server_revision: str | None = None
        self._base_url = utils.get_base_url(url)
        self._url = f"{self._base_url}/api/v{api_version}"
        #: Timeout to use for requests to gitlab server
        self.timeout = timeout
        self.retry_transient_errors = retry_transient_errors
        self.keep_base_url = keep_base_url
        #: Whether REST requests are restricted to the origin of the base URL
        self.rest_origin_guard = rest_origin_guard
        # Precompute the origin every request must match. The base URL is
        # validated here so that an invalid one fails fast with a ValueError.
        self._rest_origin: tuple[str, str, int] | None = None
        if rest_origin_guard:
            self._rest_origin = self._origin_from_url(self._base_url)
        #: Headers that will be used in request to GitLab
        self.headers = {"User-Agent": user_agent}

        #: Whether SSL certificates should be validated
        self.ssl_verify = ssl_verify

        # Each authentication identity gets a monotonically increasing
        # generation so that in-flight requests created under a previous
        # identity can be detected and discarded when the identity changes.
        self._auth_generation = 0
        self._private_token_rotation = private_token_rotation

        self.private_token = private_token
        self.http_username = http_username
        self.http_password = http_password
        self.oauth_token = oauth_token
        self.job_token = job_token
        self._set_auth_info(private_token_rotation=private_token_rotation)

        #: Create a session object for requests
        _backend: type[_backends.DefaultBackend] = kwargs.pop(
            "backend", _backends.DefaultBackend
        )
        self._backend = _backend(**kwargs)
        self.session = self._backend.client

        self.per_page = per_page
        self.pagination = pagination
        self.order_by = order_by

        # We only support v4 API at this time
        if self._api_version not in ("4",):
            raise ModuleNotFoundError(f"gitlab.v{self._api_version}.objects")
        # NOTE: We must delay import of gitlab.v4.objects until now or
        # otherwise it will cause circular import errors
        from gitlab.v4 import objects

        self._objects = objects
        self.user: objects.CurrentUser | None = None

        self.broadcastmessages = objects.BroadcastMessageManager(self)
        """See :class:`~gitlab.v4.objects.BroadcastMessageManager`"""
        self.bulk_imports = objects.BulkImportManager(self)
        """See :class:`~gitlab.v4.objects.BulkImportManager`"""
        self.bulk_import_entities = objects.BulkImportAllEntityManager(self)
        """See :class:`~gitlab.v4.objects.BulkImportAllEntityManager`"""
        self.ci_lint = objects.CiLintManager(self)
        """See :class:`~gitlab.v4.objects.CiLintManager`"""
        self.deploykeys = objects.DeployKeyManager(self)
        """See :class:`~gitlab.v4.objects.DeployKeyManager`"""
        self.deploytokens = objects.DeployTokenManager(self)
        """See :class:`~gitlab.v4.objects.DeployTokenManager`"""
        self.geonodes = objects.GeoNodeManager(self)
        """See :class:`~gitlab.v4.objects.GeoNodeManager`"""
        self.gitlabciymls = objects.GitlabciymlManager(self)
        """See :class:`~gitlab.v4.objects.GitlabciymlManager`"""
        self.gitignores = objects.GitignoreManager(self)
        """See :class:`~gitlab.v4.objects.GitignoreManager`"""
        self.groups = objects.GroupManager(self)
        """See :class:`~gitlab.v4.objects.GroupManager`"""
        self.hooks = objects.HookManager(self)
        """See :class:`~gitlab.v4.objects.HookManager`"""
        self.issues = objects.IssueManager(self)
        """See :class:`~gitlab.v4.objects.IssueManager`"""
        self.issues_statistics = objects.IssuesStatisticsManager(self)
        """See :class:`~gitlab.v4.objects.IssuesStatisticsManager`"""
        self.keys = objects.KeyManager(self)
        """See :class:`~gitlab.v4.objects.KeyManager`"""
        self.ldapgroups = objects.LDAPGroupManager(self)
        """See :class:`~gitlab.v4.objects.LDAPGroupManager`"""
        self.licenses = objects.LicenseManager(self)
        """See :class:`~gitlab.v4.objects.LicenseManager`"""
        self.namespaces = objects.NamespaceManager(self)
        """See :class:`~gitlab.v4.objects.NamespaceManager`"""
        self.member_roles = objects.MemberRoleManager(self)
        """See :class:`~gitlab.v4.objects.MergeRequestManager`"""
        self.mergerequests = objects.MergeRequestManager(self)
        """See :class:`~gitlab.v4.objects.MergeRequestManager`"""
        self.notificationsettings = objects.NotificationSettingsManager(self)
        """See :class:`~gitlab.v4.objects.NotificationSettingsManager`"""
        self.projects = objects.ProjectManager(self)
        """See :class:`~gitlab.v4.objects.ProjectManager`"""
        self.registry_repositories = objects.RegistryRepositoryManager(self)
        """See :class:`~gitlab.v4.objects.RegistryRepositoryManager`"""
        self.runners = objects.RunnerManager(self)
        """See :class:`~gitlab.v4.objects.RunnerManager`"""
        self.runners_all = objects.RunnerAllManager(self)
        """See :class:`~gitlab.v4.objects.RunnerManager`"""
        self.settings = objects.ApplicationSettingsManager(self)
        """See :class:`~gitlab.v4.objects.ApplicationSettingsManager`"""
        self.appearance = objects.ApplicationAppearanceManager(self)
        """See :class:`~gitlab.v4.objects.ApplicationAppearanceManager`"""
        self.sidekiq = objects.SidekiqManager(self)
        """See :class:`~gitlab.v4.objects.SidekiqManager`"""
        self.snippets = objects.SnippetManager(self)
        """See :class:`~gitlab.v4.objects.SnippetManager`"""
        self.users = objects.UserManager(self)
        """See :class:`~gitlab.v4.objects.UserManager`"""
        self.todos = objects.TodoManager(self)
        """See :class:`~gitlab.v4.objects.TodoManager`"""
        self.dockerfiles = objects.DockerfileManager(self)
        """See :class:`~gitlab.v4.objects.DockerfileManager`"""
        self.events = objects.EventManager(self)
        """See :class:`~gitlab.v4.objects.EventManager`"""
        self.audit_events = objects.AuditEventManager(self)
        """See :class:`~gitlab.v4.objects.AuditEventManager`"""
        self.features = objects.FeatureManager(self)
        """See :class:`~gitlab.v4.objects.FeatureManager`"""
        self.pagesdomains = objects.PagesDomainManager(self)
        """See :class:`~gitlab.v4.objects.PagesDomainManager`"""
        self.user_activities = objects.UserActivitiesManager(self)
        """See :class:`~gitlab.v4.objects.UserActivitiesManager`"""
        self.applications = objects.ApplicationManager(self)
        """See :class:`~gitlab.v4.objects.ApplicationManager`"""
        self.variables = objects.VariableManager(self)
        """See :class:`~gitlab.v4.objects.VariableManager`"""
        self.personal_access_tokens = objects.PersonalAccessTokenManager(self)
        """See :class:`~gitlab.v4.objects.PersonalAccessTokenManager`"""
        self.topics = objects.TopicManager(self)
        """See :class:`~gitlab.v4.objects.TopicManager`"""
        self.statistics = objects.ApplicationStatisticsManager(self)
        """See :class:`~gitlab.v4.objects.ApplicationStatisticsManager`"""

    def __enter__(self) -> Gitlab:
        return self

    def __exit__(self, *args: Any) -> None:
        self.session.close()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_objects")
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        # We only support v4 API at this time
        if self._api_version not in ("4",):
            raise ModuleNotFoundError(
                f"gitlab.v{self._api_version}.objects"
            )  # pragma: no cover, dead code currently
        # NOTE: We must delay import of gitlab.v4.objects until now or
        # otherwise it will cause circular import errors
        from gitlab.v4 import objects

        self._objects = objects

    @property
    def url(self) -> str:
        """The user-provided server URL."""
        return self._base_url

    @property
    def api_url(self) -> str:
        """The computed API base URL."""
        return self._url

    @property
    def api_version(self) -> str:
        """The API version used (4 only)."""
        return self._api_version

    @classmethod
    def from_config(
        cls,
        gitlab_id: str | None = None,
        config_files: list[str] | None = None,
        **kwargs: Any,
    ) -> Gitlab:
        """Create a Gitlab connection from configuration files.

        Args:
            gitlab_id: ID of the configuration section.
            config_files list[str]: List of paths to configuration files.

        kwargs:
            session requests.Session: Custom requests Session

        Returns:
            A Gitlab connection.

        Raises:
            gitlab.config.GitlabDataError: If the configuration is not correct.
        """
        config = gitlab.config.GitlabConfigParser(
            gitlab_id=gitlab_id, config_files=config_files
        )
        return cls(
            config.url,
            private_token=config.private_token,
            oauth_token=config.oauth_token,
            job_token=config.job_token,
            ssl_verify=config.ssl_verify,
            timeout=config.timeout,
            http_username=config.http_username,
            http_password=config.http_password,
            api_version=config.api_version,
            per_page=config.per_page,
            pagination=config.pagination,
            order_by=config.order_by,
            user_agent=config.user_agent,
            retry_transient_errors=config.retry_transient_errors,
            keep_base_url=config.keep_base_url,
            **kwargs,
        )

    @classmethod
    def merge_config(
        cls,
        options: dict[str, Any],
        gitlab_id: str | None = None,
        config_files: list[str] | None = None,
    ) -> Gitlab:
        """Create a Gitlab connection by merging configuration with
        the following precedence:

        1. Explicitly provided CLI arguments,
        2. Environment variables,
        3. Configuration files:
            a. explicitly defined config files:
                i. via the `--config-file` CLI argument,
                ii. via the `PYTHON_GITLAB_CFG` environment variable,
            b. user-specific config file,
            c. system-level config file,
        4. Environment variables always present in CI (CI_SERVER_URL, CI_JOB_TOKEN).

        Args:
            options: A dictionary of explicitly provided key-value options.
            gitlab_id: ID of the configuration section.
            config_files: List of paths to configuration files.
        Returns:
            (gitlab.Gitlab): A Gitlab connection.

        Raises:
            gitlab.config.GitlabDataError: If the configuration is not correct.
        """
        config = gitlab.config.GitlabConfigParser(
            gitlab_id=gitlab_id, config_files=config_files
        )
        url = (
            options.get("server_url")
            or config.url
            or os.getenv("CI_SERVER_URL")
            or gitlab.const.DEFAULT_URL
        )
        private_token, oauth_token, job_token = cls._merge_auth(options, config)

        return cls(
            url=url,
            private_token=private_token,
            oauth_token=oauth_token,
            job_token=job_token,
            ssl_verify=options.get("ssl_verify") or config.ssl_verify,
            timeout=options.get("timeout") or config.timeout,
            api_version=options.get("api_version") or config.api_version,
            per_page=options.get("per_page") or config.per_page,
            pagination=options.get("pagination") or config.pagination,
            order_by=options.get("order_by") or config.order_by,
            user_agent=options.get("user_agent") or config.user_agent,
        )

    @staticmethod
    def _merge_auth(
        options: dict[str, Any], config: gitlab.config.GitlabConfigParser
    ) -> tuple[str | None, str | None, str | None]:
        """
        Return a tuple where at most one of 3 token types ever has a value.
        Since multiple types of tokens may be present in the environment,
        options, or config files, this precedence ensures we don't
        inadvertently cause errors when initializing the client.

        This is especially relevant when executed in CI where user and
        CI-provided values are both available.
        """
        private_token = options.get("private_token") or config.private_token
        oauth_token = options.get("oauth_token") or config.oauth_token
        job_token = (
            options.get("job_token") or config.job_token or os.getenv("CI_JOB_TOKEN")
        )

        if private_token:
            return (private_token, None, None)
        if oauth_token:
            return (None, oauth_token, None)
        if job_token:
            return (None, None, job_token)

        return (None, None, None)

    def auth(self) -> None:
        """Performs an authentication using private token. Warns the user if a
        potentially misconfigured URL is detected on the client or server side.

        The `user` attribute will hold a `gitlab.objects.CurrentUser` object on
        success.

        If the authentication identity changes while the request is in
        progress, :class:`gitlab.exceptions.GitlabAuthenticationChangedError`
        is raised and the stale user is not written to ``self.user``.
        """
        auth_generation = self._auth_generation
        user = self._objects.CurrentUserManager(self).get()
        self._check_auth_generation(auth_generation)
        self.user = user

        if hasattr(self.user, "web_url") and hasattr(self.user, "username"):
            self._check_url(self.user.web_url, path=self.user.username)

    def version(self) -> tuple[str, str]:
        """Returns the version and revision of the gitlab server.

        Note that self.version and self.revision will be set on the gitlab
        object.

        Returns:
            The server version and server revision.
                ('unknown', 'unknown') if the server doesn't perform as expected.
        """
        if self._server_version is None:
            try:
                data = self.http_get("/version")
                if isinstance(data, dict):
                    self._server_version = data["version"]
                    self._server_revision = data["revision"]
                else:
                    self._server_version = "unknown"
                    self._server_revision = "unknown"
            except Exception:
                self._server_version = "unknown"
                self._server_revision = "unknown"

        return cast(str, self._server_version), cast(str, self._server_revision)

    @gitlab.exceptions.on_http_error(gitlab.exceptions.GitlabMarkdownError)
    def markdown(
        self, text: str, gfm: bool = False, project: str | None = None, **kwargs: Any
    ) -> str:
        """Render an arbitrary Markdown document.

        Args:
            text: The markdown text to render
            gfm: Render text using GitLab Flavored Markdown. Default is False
            project: Full path of a project used a context when `gfm` is True
            **kwargs: Extra options to send to the server (e.g. sudo)

        Raises:
            GitlabAuthenticationError: If authentication is not correct
            GitlabMarkdownError: If the server cannot perform the request

        Returns:
            The HTML rendering of the markdown text.
        """
        post_data = {"text": text, "gfm": gfm}
        if project is not None:
            post_data["project"] = project
        data = self.http_post("/markdown", post_data=post_data, **kwargs)
        if TYPE_CHECKING:
            assert not isinstance(data, requests.Response)
            assert isinstance(data["html"], str)
        return data["html"]

    @gitlab.exceptions.on_http_error(gitlab.exceptions.GitlabLicenseError)
    def get_license(self, **kwargs: Any) -> dict[str, str | dict[str, str]]:
        """Retrieve information about the current license.

        Args:
            **kwargs: Extra options to send to the server (e.g. sudo)

        Raises:
            GitlabAuthenticationError: If authentication is not correct
            GitlabGetError: If the server cannot perform the request

        Returns:
            The current license information
        """
        result = self.http_get("/license", **kwargs)
        if isinstance(result, dict):
            return result
        return {}

    @gitlab.exceptions.on_http_error(gitlab.exceptions.GitlabLicenseError)
    def set_license(self, license: str, **kwargs: Any) -> dict[str, Any]:
        """Add a new license.

        Args:
            license: The license string
            **kwargs: Extra options to send to the server (e.g. sudo)

        Raises:
            GitlabAuthenticationError: If authentication is not correct
            GitlabPostError: If the server cannot perform the request

        Returns:
            The new license information
        """
        data = {"license": license}
        result = self.http_post("/license", post_data=data, **kwargs)
        if TYPE_CHECKING:
            assert not isinstance(result, requests.Response)
        return result

    @staticmethod
    def _validate_private_token(token: object, *, label: str) -> None:
        """Ensure a private token is a non-empty string without whitespace."""
        if (
            not isinstance(token, str)
            or not token
            or any(char.isspace() for char in token)
        ):
            raise ValueError(f"{label} must be a non-empty string without whitespace")

    def _set_auth_info(self, *, private_token_rotation: bool = False) -> None:
        auth: requests.auth.AuthBase | None = None
        if private_token_rotation:
            # Rotation only makes sense for private token authentication.
            if (
                self.oauth_token
                or self.job_token
                or self.http_username
                or (self.http_password)
            ):
                raise ValueError(
                    "private_token_rotation only supports private token "
                    "authentication"
                )
            self._validate_private_token(self.private_token, label="private_token")
            self._auth = _backends.PrivateTokenAuth(cast(str, self.private_token))
            return

        tokens = [
            token
            for token in [self.private_token, self.oauth_token, self.job_token]
            if token
        ]
        if len(tokens) > 1:
            raise ValueError(
                "Only one of private_token, oauth_token or job_token should "
                "be defined"
            )
        if (self.http_username and not self.http_password) or (
            not self.http_username and self.http_password
        ):
            raise ValueError("Both http_username and http_password should be defined")
        if tokens and self.http_username:
            raise ValueError(
                "Only one of token authentications or http "
                "authentication should be defined"
            )

        if self.private_token:
            auth = _backends.PrivateTokenAuth(self.private_token)

        if self.oauth_token:
            auth = _backends.OAuthTokenAuth(self.oauth_token)

        if self.job_token:
            auth = _backends.JobTokenAuth(self.job_token)

        if self.http_username and self.http_password:
            auth = requests.auth.HTTPBasicAuth(self.http_username, self.http_password)

        self._auth = auth

    def _check_auth_generation(self, generation: int) -> None:
        """Raise if the authentication identity changed since ``generation``.

        This is used to discard responses, transport errors and results that
        belong to an authentication identity which has since been replaced.
        """
        if generation != self._auth_generation:
            raise gitlab.exceptions.GitlabAuthenticationChangedError(_AUTH_CHANGED_MSG)

    def _bind_auth_generation(self, auth_generation: int) -> _AuthBoundGitlab:
        """Return a view of this connection bound to ``auth_generation``."""
        return _AuthBoundGitlab(self, auth_generation)

    def rotate_private_token(self, new_token: str) -> None:
        """Switch the client to a new private token without any network call.

        The current authentication identity is replaced immediately: in-flight
        requests that were started with the previous token raise
        :class:`gitlab.exceptions.GitlabAuthenticationChangedError` when they
        complete or fail, and objects/iterators bound to the previous identity
        refuse to make new requests. ``self.user`` is reset to ``None`` and the
        next request uses ``new_token``.

        Args:
            new_token: The new private token. Must be a non-empty string
                without whitespace.

        Raises:
            ValueError: If rotation was not enabled at initialization, if the
                new token is invalid, or if the client does not use private
                token authentication. No state is changed when this happens.

        Returns:
            None
        """
        if not self._private_token_rotation:
            raise ValueError(
                "private token rotation is not enabled for this Gitlab instance. "
                "Pass private_token_rotation=True when initializing it."
            )
        self._validate_private_token(new_token, label="new_token")

        # No state was changed before the validation. Switch the identity by
        # bumping the generation so that stale requests can be detected.
        self.private_token = new_token
        self._auth = _backends.PrivateTokenAuth(new_token)
        self._auth_generation += 1
        self.user = None

    def enable_debug(self, mask_credentials: bool = True) -> None:
        import logging
        from http import client

        client.HTTPConnection.debuglevel = 1
        logging.basicConfig()
        logger = logging.getLogger()
        logger.setLevel(logging.DEBUG)

        httpclient_log = logging.getLogger("http.client")
        httpclient_log.propagate = True
        httpclient_log.setLevel(logging.DEBUG)

        requests_log = logging.getLogger("requests.packages.urllib3")
        requests_log.setLevel(logging.DEBUG)
        requests_log.propagate = True

        # shadow http.client prints to log()
        # https://stackoverflow.com/a/16337639
        def print_as_log(*args: Any) -> None:
            httpclient_log.log(logging.DEBUG, " ".join(args))

        setattr(client, "print", print_as_log)

        if not mask_credentials:
            return

        token = self.private_token or self.oauth_token or self.job_token
        handler = logging.StreamHandler()
        handler.setFormatter(utils.MaskingFormatter(masked=token))
        logger.handlers.clear()
        logger.addHandler(handler)

    def _get_session_opts(self) -> dict[str, Any]:
        return {
            "headers": self.headers.copy(),
            "auth": self._auth,
            "timeout": self.timeout,
            "verify": self.ssl_verify,
        }

    def _build_url(self, path: str) -> str:
        """Returns the full url from path.

        If path is already a url, return it unchanged. If it's a path, append
        it to the stored url.

        Returns:
            The full URL
        """
        if path.startswith("http://") or path.startswith("https://"):
            return path
        return f"{self._url}{path}"

    def _check_url(self, url: str | None, *, path: str = "api") -> str | None:
        """
        Checks if ``url`` starts with a different base URL from the user-provided base
        URL and warns the user before returning it. If ``keep_base_url`` is set to
        ``True``, instead returns the URL massaged to match the user-provided base URL.
        """
        if not url or url.startswith(self.url):
            return url

        match = re.match(rf"(^.*?)/{path}", url)
        if not match:
            return url

        base_url = match.group(1)
        if self.keep_base_url:
            return url.replace(base_url, f"{self._base_url}")

        utils.warn(
            message=(
                f"The base URL in the server response differs from the user-provided "
                f"base URL ({self.url} -> {base_url}).\nThis is usually caused by a "
                f"misconfigured base URL on your side or a misconfigured external_url "
                f"on the server side, and can lead to broken pagination and unexpected "
                f"behavior. If this is intentional, use `keep_base_url=True` when "
                f"initializing the Gitlab instance to keep the user-provided base URL."
            ),
            category=UserWarning,
        )
        return url

    @staticmethod
    def _origin_from_url(url: str) -> tuple[str, str, int]:
        """Return the ``(scheme, host, port)`` origin of an absolute URL.

        The scheme and host are lowercased and a missing port is replaced
        with the scheme's default port (80 for HTTP, 443 for HTTPS).

        Raises:
            ValueError: If ``url`` is not an absolute HTTP(S) URL, has no
                host, or embeds a username or password.
        """
        try:
            parsed = parse.urlparse(url)
            port = parsed.port
        except ValueError as exc:
            raise ValueError(f"{url!r} is not a valid URL: {exc}") from exc
        scheme = parsed.scheme.lower()
        if scheme not in _ORIGIN_DEFAULT_PORTS:
            raise ValueError(
                f"{url!r} is not an absolute HTTP(S) URL: the scheme must "
                f"be 'http' or 'https'"
            )
        if parsed.username is not None or parsed.password is not None:
            raise ValueError(f"{url!r} must not contain a username or password")
        host = parsed.hostname
        if not host:
            raise ValueError(f"{url!r} is not an absolute HTTP(S) URL: no host")
        if port is None:
            port = _ORIGIN_DEFAULT_PORTS[scheme]
        return scheme, host.lower(), port

    def _check_request_origin(self, url: str) -> None:
        """Raise if the REST origin guard forbids requesting ``url``.

        With the guard enabled, only absolute HTTP(S) URLs without embedded
        credentials whose scheme, host and effective port match the
        configured base URL may be requested.

        Raises:
            gitlab.exceptions.GitlabOriginError: If the guard is enabled
                and ``url`` may not be requested. Nothing is sent.
        """
        if not self.rest_origin_guard:
            return
        try:
            origin = self._origin_from_url(url)
        except ValueError as exc:
            raise gitlab.exceptions.GitlabOriginError(
                f"Refused to send request to invalid URL {url!r}: {exc}"
            ) from exc
        if origin != self._rest_origin:
            raise gitlab.exceptions.GitlabOriginError(
                f"Refused to send request to {url!r}: its origin does not "
                f"match the configured base URL {self._base_url!r}"
            )

    def _origin_allows(self, url: str) -> bool:
        """Return whether the REST origin guard allows requesting ``url``."""
        try:
            self._check_request_origin(url)
        except gitlab.exceptions.GitlabOriginError:
            return False
        return True

    def _origin_guard_redirect_url(
        self, response: requests.Response, verb: str, current_url: str, hops: int
    ) -> str | None:
        """Return the validated redirect target for ``response``, if any.

        Only GET and HEAD requests follow 301/302/303/307/308 responses
        carrying a Location header, keeping the original method. A relative
        Location is resolved against the URL of the response that carried
        it.

        Raises:
            gitlab.exceptions.GitlabOriginError: If a redirect should be
                followed but its target may not be requested, or the call
                already followed the maximum number of hops.
        """
        if verb.upper() not in ("GET", "HEAD"):
            return None
        if response.status_code not in _ORIGIN_GUARD_REDIRECT_STATUSES:
            return None
        location = response.headers.get("Location")
        if not location:
            return None
        if hops >= _ORIGIN_GUARD_MAX_HOPS:
            raise gitlab.exceptions.GitlabOriginError(
                f"Refused to follow redirect from {response.url!r} to "
                f"{location!r}: a single request follows at most "
                f"{_ORIGIN_GUARD_MAX_HOPS} redirects"
            )
        target = parse.urljoin(response.url or current_url, location)
        self._check_request_origin(target)
        return target

    @staticmethod
    def _check_redirects(result: requests.Response) -> None:
        # Check the requests history to detect 301/302 redirections.
        # If the initial verb is POST or PUT, the redirected request will use a
        # GET request, leading to unwanted behaviour.
        # If we detect a redirection with a POST or a PUT request, we
        # raise an exception with a useful error message.
        if not result.history:
            return

        for item in result.history:
            if item.status_code not in (301, 302):
                continue
            # GET and HEAD methods can be redirected without issue
            if item.request.method in ("GET", "HEAD"):
                continue
            target = item.headers.get("location")
            raise gitlab.exceptions.RedirectError(
                REDIRECT_MSG.format(
                    status_code=item.status_code,
                    reason=item.reason,
                    source=item.url,
                    target=target,
                )
            )

    def http_request(
        self,
        verb: str,
        path: str,
        query_data: dict[str, Any] | None = None,
        post_data: dict[str, Any] | bytes | BinaryIO | None = None,
        raw: bool = False,
        streamed: bool = False,
        files: dict[str, Any] | None = None,
        timeout: float | None = None,
        obey_rate_limit: bool = True,
        retry_transient_errors: bool | None = None,
        max_retries: int = 10,
        extra_headers: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> requests.Response:
        """Make an HTTP request to the Gitlab server.

        Args:
            verb: The HTTP method to call ('get', 'post', 'put', 'delete')
            path: Path or full URL to query ('/projects' or
                        'http://whatever/v4/api/projecs')
            query_data: Data to send as query parameters
            post_data: Data to send in the body (will be converted to
                              json by default)
            raw: If True, do not convert post_data to json
            streamed: Whether the data should be streamed
            files: The files to send to the server
            timeout: The timeout, in seconds, for the request
            obey_rate_limit: Whether to obey 429 Too Many Request
                                    responses. Defaults to True.
            retry_transient_errors: Whether to retry after 500, 502, 503, 504
                or 52x responses. Defaults to False.
            max_retries: Max retries after 429 or transient errors,
                               set to -1 to retry forever. Defaults to 10.
            extra_headers: Add and override HTTP headers for the request.
            **kwargs: Extra options to send to the server (e.g. sudo)

        Returns:
            A requests result object.

        Raises:
            GitlabHttpError: When the return code is not 2xx
            GitlabOriginError: When ``rest_origin_guard`` is enabled and
                the request or one of its redirects may not be sent
        """
        query_data = query_data or {}
        raw_url = self._build_url(path)

        # parse user-provided URL params to ensure we don't add our own duplicates
        parsed = parse.urlparse(raw_url)
        params = parse.parse_qs(parsed.query)
        utils.copy_dict(src=query_data, dest=params)

        url = parse.urlunparse(parsed._replace(query=""))

        # Deal with kwargs: by default a user uses kwargs to send data to the
        # gitlab server, but this generates problems (python keyword conflicts
        # and python-gitlab/gitlab conflicts).
        # So we provide a `query_parameters` key: if it's there we use its dict
        # value as arguments for the gitlab server, and ignore the other
        # arguments, except pagination ones (per_page and page)
        if "query_parameters" in kwargs:
            utils.copy_dict(src=kwargs["query_parameters"], dest=params)
            for arg in ("per_page", "page"):
                if arg in kwargs:
                    params[arg] = kwargs[arg]
        else:
            utils.copy_dict(src=kwargs, dest=params)

        opts = self._get_session_opts()

        verify = opts.pop("verify")
        opts_timeout = opts.pop("timeout")
        # If timeout was passed into kwargs, allow it to override the default
        if timeout is None:
            timeout = opts_timeout
        if retry_transient_errors is None:
            retry_transient_errors = self.retry_transient_errors

        # We need to deal with json vs. data when uploading files
        send_data = self._backend.prepare_send_data(files, post_data, raw)
        opts["headers"]["Content-type"] = send_data.content_type

        if extra_headers is not None:
            opts["headers"].update(extra_headers)

        if self.rest_origin_guard:
            # Reject non same-origin requests before anything is sent, and
            # take over redirect handling so that every hop is validated
            # against the configured origin as well.
            self._check_request_origin(url)
            opts["allow_redirects"] = False

        retry = utils.Retry(
            max_retries=max_retries,
            obey_rate_limit=obey_rate_limit,
            retry_transient_errors=retry_transient_errors,
        )

        # Remember which authentication identity this request was started
        # under. If the identity changes before this request completes (for
        # example because of a token rotation), the response or transport
        # error belongs to the old identity and must be discarded rather than
        # delivered or retried.
        auth_generation = self._auth_generation

        # With the origin guard, redirects are followed manually: each hop is
        # validated before it is sent and one call follows at most
        # _ORIGIN_GUARD_MAX_HOPS hops, retries included.
        send_url = url
        send_params: dict[str, Any] | None = params
        hops = 0
        history: list[requests.Response] = []

        while True:
            # A retry (including the sleep done by ``Retry``) must still
            # belong to the identity the request was started under. If the
            # identity changed, refuse instead of retrying with the new token.
            self._check_auth_generation(auth_generation)
            try:
                result = self._backend.http_request(
                    method=verb,
                    url=send_url,
                    json=send_data.json,
                    data=send_data.data,
                    params=send_params,
                    timeout=timeout,
                    verify=verify,
                    stream=streamed,
                    **opts,
                )
            except (requests.ConnectionError, requests.exceptions.ChunkedEncodingError):
                self._check_auth_generation(auth_generation)
                if retry.handle_retry():
                    continue
                raise
            except requests.exceptions.RequestException as exc:
                # Any other transport-layer error (for example read timeouts)
                # belongs to the identity the request was started under.
                try:
                    self._check_auth_generation(auth_generation)
                except gitlab.exceptions.GitlabAuthenticationChangedError as changed:
                    raise changed from exc
                raise

            self._check_auth_generation(auth_generation)

            if self.rest_origin_guard:
                redirect_url = self._origin_guard_redirect_url(
                    result.response, verb, send_url, hops
                )
                if redirect_url is not None:
                    # Follow one redirect hop: keep the intermediate response
                    # for the final response's history and re-issue the
                    # request unchanged against the validated target. The
                    # redirect target carries its own query string.
                    history.append(result.response)
                    hops += 1
                    send_url = redirect_url
                    send_params = None
                    # Consume and release the connection, like requests does
                    # when it follows redirects itself.
                    try:
                        result.response.content
                    except requests.exceptions.RequestException:
                        pass
                    result.response.close()
                    continue
                if history:
                    result.response.history = history

            self._check_redirects(result.response)

            if 200 <= result.status_code < 300:
                return result.response

            if retry.handle_retry_on_status(
                result.status_code, result.headers, result.reason
            ):
                continue

            error_message = result.content
            try:
                error_json = result.json()
                for k in ("message", "error"):
                    if k in error_json:
                        error_message = error_json[k]
            except (KeyError, ValueError, TypeError):
                pass

            if result.status_code == 401:
                raise gitlab.exceptions.GitlabAuthenticationError(
                    response_code=result.status_code,
                    error_message=error_message,
                    response_body=result.content,
                )

            raise gitlab.exceptions.GitlabHttpError(
                response_code=result.status_code,
                error_message=error_message,
                response_body=result.content,
            )

    def http_get(
        self,
        path: str,
        query_data: dict[str, Any] | None = None,
        streamed: bool = False,
        raw: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any] | requests.Response:
        """Make a GET request to the Gitlab server.

        Args:
            path: Path or full URL to query ('/projects' or
                        'http://whatever/v4/api/projecs')
            query_data: Data to send as query parameters
            streamed: Whether the data should be streamed
            raw: If True do not try to parse the output as json
            **kwargs: Extra options to send to the server (e.g. sudo)

        Returns:
            A requests result object is streamed is True or the content type is
            not json.
            The parsed json data otherwise.

        Raises:
            GitlabHttpError: When the return code is not 2xx
            GitlabParsingError: If the json data could not be parsed
        """
        query_data = query_data or {}
        result = self.http_request(
            "get", path, query_data=query_data, streamed=streamed, **kwargs
        )
        content_type = utils.get_content_type(result.headers.get("Content-Type"))

        if content_type == "application/json" and not streamed and not raw:
            try:
                json_result = result.json()
                if TYPE_CHECKING:
                    assert isinstance(json_result, dict)
                return json_result
            except Exception as e:
                raise gitlab.exceptions.GitlabParsingError(
                    error_message="Failed to parse the server message"
                ) from e
        else:
            return result

    def http_head(
        self, path: str, query_data: dict[str, Any] | None = None, **kwargs: Any
    ) -> requests.structures.CaseInsensitiveDict[Any]:
        """Make a HEAD request to the Gitlab server.

        Args:
            path: Path or full URL to query ('/projects' or
                        'http://whatever/v4/api/projecs')
            query_data: Data to send as query parameters
            **kwargs: Extra options to send to the server (e.g. sudo, page,
                      per_page)
        Returns:
            A requests.header object
        Raises:
            GitlabHttpError: When the return code is not 2xx
        """

        query_data = query_data or {}
        result = self.http_request("head", path, query_data=query_data, **kwargs)
        return result.headers

    def http_list(
        self,
        path: str,
        query_data: dict[str, Any] | None = None,
        *,
        iterator: bool | None = None,
        message_details: utils.WarnMessageData | None = None,
        **kwargs: Any,
    ) -> GitlabList | list[dict[str, Any]]:
        """Make a GET request to the Gitlab server for list-oriented queries.

        Args:
            path: Path or full URL to query ('/projects' or
                        'http://whatever/v4/api/projects')
            query_data: Data to send as query parameters
            iterator: Indicate if should return a generator (True)
            **kwargs: Extra options to send to the server (e.g. sudo, page,
                      per_page)

        Returns:
            A list of the objects returned by the server. If `iterator` is
            True and no pagination-related arguments (`page`, `per_page`,
            `get_all`) are defined then a GitlabList object (generator) is returned
            instead. This object will make API calls when needed to fetch the
            next items from the server.

        Raises:
            GitlabHttpError: When the return code is not 2xx
            GitlabParsingError: If the json data could not be parsed
        """
        query_data = query_data or {}

        # Provide a `get_all`` param to avoid clashes with `all` API attributes.
        get_all = kwargs.pop("get_all", None)

        if get_all is None:
            # For now, keep `all` without deprecation.
            get_all = kwargs.pop("all", None)

        url = self._build_url(path)

        page = kwargs.get("page")

        if iterator:
            if page is not None:
                utils.warn(
                    message=(
                        f"`{iterator=}` and `{page=}` were both specified. "
                        f"`{page=}` will be ignored."
                    ),
                    category=UserWarning,
                )

            # Generator requested
            return GitlabList(self, url, query_data, **kwargs)

        if get_all is True:
            return list(GitlabList(self, url, query_data, **kwargs))

        # pagination requested, we return a list
        gl_list = GitlabList(self, url, query_data, get_next=False, **kwargs)
        items = list(gl_list)

        def should_emit_warning() -> bool:
            # No warning is emitted if any of the following conditions apply:
            # * `get_all=False` was set in the `list()` call.
            # * `page` was set in the `list()` call.
            # * GitLab did not return the `x-per-page` header.
            # * Number of items received is less than per-page value.
            # * Number of items received is >= total available.
            if get_all is False:
                return False
            if page is not None:
                return False
            if gl_list.per_page is None:
                return False
            if len(items) < gl_list.per_page:
                return False
            if gl_list.total is not None and len(items) >= gl_list.total:
                return False
            return True

        if not should_emit_warning():
            return items

        # Warn the user that they are only going to retrieve `per_page`
        # maximum items. This is a common cause of issues filed.
        total_items = "many" if gl_list.total is None else gl_list.total
        if message_details is not None:
            message = message_details.message.format_map(
                {
                    "len_items": len(items),
                    "per_page": gl_list.per_page,
                    "total_items": total_items,
                }
            )
            show_caller = message_details.show_caller
        else:
            message = (
                f"Calling a `list()` method without specifying `get_all=True` or "
                f"`iterator=True` will return a maximum of {gl_list.per_page} items. "
                f"Your query returned {len(items)} of {total_items} items. See "
                f"{_PAGINATION_URL} for more details. If this was done intentionally, "
                f"then this warning can be supressed by adding the argument "
                f"`get_all=False` to the `list()` call."
            )
            show_caller = True
        utils.warn(message=message, category=UserWarning, show_caller=show_caller)
        return items

    def http_post(
        self,
        path: str,
        query_data: dict[str, Any] | None = None,
        post_data: dict[str, Any] | None = None,
        raw: bool = False,
        files: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any] | requests.Response:
        """Make a POST request to the Gitlab server.

        Args:
            path: Path or full URL to query ('/projects' or
                        'http://whatever/v4/api/projecs')
            query_data: Data to send as query parameters
            post_data: Data to send in the body (will be converted to
                              json by default)
            raw: If True, do not convert post_data to json
            files: The files to send to the server
            **kwargs: Extra options to send to the server (e.g. sudo)

        Returns:
            The parsed json returned by the server if json is return, else the
            raw content

        Raises:
            GitlabHttpError: When the return code is not 2xx
            GitlabParsingError: If the json data could not be parsed
        """
        query_data = query_data or {}
        post_data = post_data or {}

        result = self.http_request(
            "post",
            path,
            query_data=query_data,
            post_data=post_data,
            files=files,
            raw=raw,
            **kwargs,
        )
        content_type = utils.get_content_type(result.headers.get("Content-Type"))

        try:
            if content_type == "application/json":
                json_result = result.json()
                if TYPE_CHECKING:
                    assert isinstance(json_result, dict)
                return json_result
        except Exception as e:
            raise gitlab.exceptions.GitlabParsingError(
                error_message="Failed to parse the server message"
            ) from e
        return result

    def http_put(
        self,
        path: str,
        query_data: dict[str, Any] | None = None,
        post_data: dict[str, Any] | bytes | BinaryIO | None = None,
        raw: bool = False,
        files: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any] | requests.Response:
        """Make a PUT request to the Gitlab server.

        Args:
            path: Path or full URL to query ('/projects' or
                        'http://whatever/v4/api/projecs')
            query_data: Data to send as query parameters
            post_data: Data to send in the body (will be converted to
                              json by default)
            raw: If True, do not convert post_data to json
            files: The files to send to the server
            **kwargs: Extra options to send to the server (e.g. sudo)

        Returns:
            The parsed json returned by the server.

        Raises:
            GitlabHttpError: When the return code is not 2xx
            GitlabParsingError: If the json data could not be parsed
        """
        query_data = query_data or {}
        post_data = post_data or {}

        result = self.http_request(
            "put",
            path,
            query_data=query_data,
            post_data=post_data,
            files=files,
            raw=raw,
            **kwargs,
        )
        if result.status_code in gitlab.const.NO_JSON_RESPONSE_CODES:
            return result
        try:
            json_result = result.json()
            if TYPE_CHECKING:
                assert isinstance(json_result, dict)
            return json_result
        except Exception as e:
            raise gitlab.exceptions.GitlabParsingError(
                error_message="Failed to parse the server message"
            ) from e

    def http_patch(
        self,
        path: str,
        *,
        query_data: dict[str, Any] | None = None,
        post_data: dict[str, Any] | bytes | None = None,
        raw: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any] | requests.Response:
        """Make a PATCH request to the Gitlab server.

        Args:
            path: Path or full URL to query ('/projects' or
                        'http://whatever/v4/api/projecs')
            query_data: Data to send as query parameters
            post_data: Data to send in the body (will be converted to
                              json by default)
            raw: If True, do not convert post_data to json
            **kwargs: Extra options to send to the server (e.g. sudo)

        Returns:
            The parsed json returned by the server.

        Raises:
            GitlabHttpError: When the return code is not 2xx
            GitlabParsingError: If the json data could not be parsed
        """
        query_data = query_data or {}
        post_data = post_data or {}

        result = self.http_request(
            "patch", path, query_data=query_data, post_data=post_data, raw=raw, **kwargs
        )
        if result.status_code in gitlab.const.NO_JSON_RESPONSE_CODES:
            return result
        try:
            json_result = result.json()
            if TYPE_CHECKING:
                assert isinstance(json_result, dict)
            return json_result
        except Exception as e:
            raise gitlab.exceptions.GitlabParsingError(
                error_message="Failed to parse the server message"
            ) from e

    def http_delete(self, path: str, **kwargs: Any) -> requests.Response:
        """Make a DELETE request to the Gitlab server.

        Args:
            path: Path or full URL to query ('/projects' or
                        'http://whatever/v4/api/projecs')
            **kwargs: Extra options to send to the server (e.g. sudo)

        Returns:
            The requests object.

        Raises:
            GitlabHttpError: When the return code is not 2xx
        """
        return self.http_request("delete", path, **kwargs)

    @gitlab.exceptions.on_http_error(gitlab.exceptions.GitlabSearchError)
    def search(
        self, scope: str, search: str, **kwargs: Any
    ) -> GitlabList | list[dict[str, Any]]:
        """Search GitLab resources matching the provided string.'

        Args:
            scope: Scope of the search
            search: Search string
            **kwargs: Extra options to send to the server (e.g. sudo)

        Raises:
            GitlabAuthenticationError: If authentication is not correct
            GitlabSearchError: If the server failed to perform the request

        Returns:
            A list of dicts describing the resources found.
        """
        data = {"scope": scope, "search": search}
        return self.http_list("/search", query_data=data, **kwargs)


class GitlabList:
    """Generator representing a list of remote objects.

    The object handles the links returned by a query to the API, and will call
    the API again when needed.
    """

    def __init__(
        self,
        gl: Gitlab,
        url: str,
        query_data: dict[str, Any],
        get_next: bool = True,
        **kwargs: Any,
    ) -> None:
        self._gl = gl
        # Bind this list to the authentication identity it was created under.
        # If the identity changes later, fetching the next page raises
        # GitlabAuthenticationChangedError through this bound view.
        self._auth_generation = gl._auth_generation
        self._request_gl = gl._bind_auth_generation(self._auth_generation)

        # Preserve kwargs for subsequent queries
        self._kwargs = kwargs.copy()

        # Set when the REST origin guard refused to fetch the next page.
        self._origin_blocked = False
        self._next_url: str | None = None

        self._query(url, query_data, **self._kwargs)
        self._get_next = get_next

        # Remove query_parameters from kwargs, which are saved via the `next` URL
        self._kwargs.pop("query_parameters", None)

    def _query(
        self, url: str, query_data: dict[str, Any] | None = None, **kwargs: Any
    ) -> None:
        query_data = query_data or {}
        result = self._request_gl.http_request(
            "get", url, query_data=query_data, **kwargs
        )
        try:
            next_url = result.links["next"]["url"]
        except KeyError:
            next_url = None

        self._next_url = self._gl._check_url(next_url)
        self._current_page: str | None = result.headers.get("X-Page")
        self._prev_page: str | None = result.headers.get("X-Prev-Page")
        self._next_page: str | None = result.headers.get("X-Next-Page")
        self._per_page: str | None = result.headers.get("X-Per-Page")
        self._total_pages: str | None = result.headers.get("X-Total-Pages")
        self._total: str | None = result.headers.get("X-Total")

        try:
            self._data: list[dict[str, Any]] = result.json()
        except Exception as e:
            raise gitlab.exceptions.GitlabParsingError(
                error_message="Failed to parse the server message"
            ) from e

        self._current = 0

    @property
    def next_link_status(self) -> str:
        """Whether the next page may be fetched: "end", "ready" or "blocked".

        "end": the last response had no ``rel="next"`` link. "ready": the
        next page address, processed with the usual ``keep_base_url``
        rules, is allowed by the REST origin guard. "blocked": the REST
        origin guard refuses the next page address, or refused a redirect
        while fetching it.

        Reading this property never performs network requests and does not
        consume the current page.
        """
        if self._origin_blocked:
            return "blocked"
        if self._next_url is None:
            return "end"
        if not self._gl._origin_allows(self._next_url):
            return "blocked"
        return "ready"

    @property
    def current_page(self) -> int:
        """The current page number."""
        if TYPE_CHECKING:
            assert self._current_page is not None
        return int(self._current_page)

    @property
    def prev_page(self) -> int | None:
        """The previous page number.

        If None, the current page is the first.
        """
        return int(self._prev_page) if self._prev_page else None

    @property
    def next_page(self) -> int | None:
        """The next page number.

        If None, the current page is the last.
        """
        return int(self._next_page) if self._next_page else None

    @property
    def per_page(self) -> int | None:
        """The number of items per page."""
        return int(self._per_page) if self._per_page is not None else None

    # NOTE(jlvillal): When a query returns more than 10,000 items, GitLab doesn't return
    # the headers 'x-total-pages' and 'x-total'. In those cases we return None.
    # https://docs.gitlab.com/ee/user/gitlab_com/index.html#pagination-response-headers
    @property
    def total_pages(self) -> int | None:
        """The total number of pages."""
        if self._total_pages is not None:
            return int(self._total_pages)
        return None

    @property
    def total(self) -> int | None:
        """The total number of items."""
        if self._total is not None:
            return int(self._total)
        return None

    def __iter__(self) -> GitlabList:
        return self

    def __len__(self) -> int:
        if self._total is None:
            return 0
        return int(self._total)

    def __next__(self) -> dict[str, Any]:
        return self.next()

    def next(self) -> dict[str, Any]:
        # Even items already buffered locally must not be delivered once the
        # authentication identity this list was created under has changed.
        self._gl._check_auth_generation(self._auth_generation)

        try:
            item = self._data[self._current]
            self._current += 1
            return item
        except IndexError:
            pass

        if self._next_url and self._get_next is True:
            try:
                self._query(self._next_url, **self._kwargs)
            except gitlab.exceptions.GitlabOriginError:
                # The REST origin guard refused to fetch this page: its
                # address is not same-origin, or a redirect was rejected on
                # the way. The refused request is not sent, no items from
                # this page are delivered, and the iteration ends after the
                # error is raised.
                self._origin_blocked = True
                self._next_url = None
                raise
            return self.next()

        raise StopIteration


class _BaseGraphQL:
    def __init__(
        self,
        url: str | None = None,
        *,
        token: str | None = None,
        ssl_verify: bool | str = True,
        timeout: float | None = None,
        user_agent: str = gitlab.const.USER_AGENT,
        fetch_schema_from_transport: bool = False,
        max_retries: int = 10,
        obey_rate_limit: bool = True,
        retry_transient_errors: bool = False,
    ) -> None:
        if not _GQL_INSTALLED:
            raise ImportError(
                "The GraphQL client could not be initialized because "
                "the gql dependencies are not installed. "
                "Install them with 'pip install python-gitlab[graphql]'"
            )
        self._base_url = utils.get_base_url(url)
        self._timeout = timeout
        self._token = token
        self._url = f"{self._base_url}/api/graphql"
        self._user_agent = user_agent
        self._ssl_verify = ssl_verify
        self._max_retries = max_retries
        self._obey_rate_limit = obey_rate_limit
        self._retry_transient_errors = retry_transient_errors
        self._client_opts = self._get_client_opts()
        self._fetch_schema_from_transport = fetch_schema_from_transport

    def _get_client_opts(self) -> dict[str, Any]:
        headers = {"User-Agent": self._user_agent}

        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"

        return {
            "headers": headers,
            "timeout": self._timeout,
            "verify": self._ssl_verify,
        }


class GraphQL(_BaseGraphQL):
    def __init__(
        self,
        url: str | None = None,
        *,
        token: str | None = None,
        ssl_verify: bool | str = True,
        client: httpx.Client | None = None,
        timeout: float | None = None,
        user_agent: str = gitlab.const.USER_AGENT,
        fetch_schema_from_transport: bool = False,
        max_retries: int = 10,
        obey_rate_limit: bool = True,
        retry_transient_errors: bool = False,
    ) -> None:
        super().__init__(
            url=url,
            token=token,
            ssl_verify=ssl_verify,
            timeout=timeout,
            user_agent=user_agent,
            fetch_schema_from_transport=fetch_schema_from_transport,
            max_retries=max_retries,
            obey_rate_limit=obey_rate_limit,
            retry_transient_errors=retry_transient_errors,
        )

        self._http_client = client or httpx.Client(**self._client_opts)
        self._transport = GitlabTransport(self._url, client=self._http_client)
        self._client = gql.Client(
            transport=self._transport,
            fetch_schema_from_transport=fetch_schema_from_transport,
        )
        self._gql = gql.gql

    def __enter__(self) -> GraphQL:
        return self

    def __exit__(self, *args: Any) -> None:
        self._http_client.close()

    def execute(self, request: str | graphql.Source, *args: Any, **kwargs: Any) -> Any:
        parsed_document = self._gql(request)
        retry = utils.Retry(
            max_retries=self._max_retries,
            obey_rate_limit=self._obey_rate_limit,
            retry_transient_errors=self._retry_transient_errors,
        )

        while True:
            try:
                result = self._client.execute(parsed_document, *args, **kwargs)
            except gql.transport.exceptions.TransportServerError as e:
                if retry.handle_retry_on_status(
                    status_code=e.code, headers=self._transport.response_headers
                ):
                    continue

                if e.code == 401:
                    raise gitlab.exceptions.GitlabAuthenticationError(
                        response_code=e.code, error_message=str(e)
                    )

                raise gitlab.exceptions.GitlabHttpError(
                    response_code=e.code, error_message=str(e)
                )

            return result


class AsyncGraphQL(_BaseGraphQL):
    def __init__(
        self,
        url: str | None = None,
        *,
        token: str | None = None,
        ssl_verify: bool | str = True,
        client: httpx.AsyncClient | None = None,
        timeout: float | None = None,
        user_agent: str = gitlab.const.USER_AGENT,
        fetch_schema_from_transport: bool = False,
        max_retries: int = 10,
        obey_rate_limit: bool = True,
        retry_transient_errors: bool = False,
    ) -> None:
        super().__init__(
            url=url,
            token=token,
            ssl_verify=ssl_verify,
            timeout=timeout,
            user_agent=user_agent,
            fetch_schema_from_transport=fetch_schema_from_transport,
            max_retries=max_retries,
            obey_rate_limit=obey_rate_limit,
            retry_transient_errors=retry_transient_errors,
        )

        self._http_client = client or httpx.AsyncClient(**self._client_opts)
        self._transport = GitlabAsyncTransport(self._url, client=self._http_client)
        self._client = gql.Client(
            transport=self._transport,
            fetch_schema_from_transport=fetch_schema_from_transport,
        )
        self._gql = gql.gql

    async def __aenter__(self) -> AsyncGraphQL:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self._http_client.aclose()

    async def execute(
        self, request: str | graphql.Source, *args: Any, **kwargs: Any
    ) -> Any:
        parsed_document = self._gql(request)
        retry = utils.Retry(
            max_retries=self._max_retries,
            obey_rate_limit=self._obey_rate_limit,
            retry_transient_errors=self._retry_transient_errors,
        )

        while True:
            try:
                result = await self._client.execute_async(
                    parsed_document, *args, **kwargs
                )
            except gql.transport.exceptions.TransportServerError as e:
                if retry.handle_retry_on_status(
                    status_code=e.code, headers=self._transport.response_headers
                ):
                    continue

                if e.code == 401:
                    raise gitlab.exceptions.GitlabAuthenticationError(
                        response_code=e.code, error_message=str(e)
                    )

                raise gitlab.exceptions.GitlabHttpError(
                    response_code=e.code, error_message=str(e)
                )

            return result
