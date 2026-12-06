"""GitHub App OAuth helpers and the agent plugin catalog.

TAUT agents get their capabilities through plugins instead of hardcoded
panels: the agent window offers a "+ plugin" picker, and the backend
advertises the available plugins through ``GET /api/plugins``.

The first plugin is the GitHub repository integration, authorized through
the EntropyApp-agent GitHub App OAuth web flow. This module intentionally
has no TAUT dependencies (only httpx and the standard library) so it stays
unit-testable without Supabase or the LLM client.
"""

import os
import secrets
import time
from urllib.parse import urlencode

import httpx

GITHUB_APP_CLIENT_ID_DEFAULT = "Iv23lig7tEzxDLjmUHKO"
GITHUB_APP_REDIRECT_URI_DEFAULT = "https://taut.twss.shop/github/app/callback"
GITHUB_APP_SLUG_DEFAULT = "entropyapp-agent"
GITHUB_AUTHORIZE_URL = "https://github.com/login/oauth/authorize"
GITHUB_TOKEN_URL = "https://github.com/login/oauth/access_token"
GITHUB_API_BASE = "https://api.github.com"
GITHUB_APP_SCOPE = "user:email repo"
AGENT_ID_PATTERN = r"[A-Za-z0-9_-]{1,128}"
MAX_INSTALLATIONS = 10
MAX_ACCESSIBLE_REPOS = 100

_http_timeout = httpx.Timeout(20.0, connect=10.0)


class GithubAppError(RuntimeError):
    """A GitHub App OAuth failure with a user-facing message."""


def github_app_client_id() -> str:
    """Client ID for the EntropyApp-agent GitHub App."""
    return (
        os.getenv("github_app_client_id")
        or os.getenv("GITHUB_APP_CLIENT_ID")
        or GITHUB_APP_CLIENT_ID_DEFAULT
    )


def github_app_client_secret() -> str | None:
    """Client secret for the GitHub App; falls back to the classic app."""
    return (
        os.getenv("github_app_client_secret")
        or os.getenv("GITHUB_APP_CLIENT_SECRET")
        or os.getenv("github_secret")
        or os.getenv("GITHUB_SECRET")
    )


def github_app_redirect_uri_config() -> str | None:
    """Explicitly configured callback URI from env vars, or None if unset."""
    value = os.getenv("github_app_redirect_uri") or os.getenv(
        "GITHUB_APP_REDIRECT_URI"
    )
    cleaned = value.strip() if value else ""
    return cleaned or None


def github_app_redirect_uri() -> str:
    """Registered user-authorization callback for the GitHub App."""
    return github_app_redirect_uri_config() or GITHUB_APP_REDIRECT_URI_DEFAULT


def github_app_slug() -> str:
    """URL slug of the GitHub App, used to build its install page link."""
    return (
        os.getenv("github_app_slug")
        or os.getenv("GITHUB_APP_SLUG")
        or GITHUB_APP_SLUG_DEFAULT
    )


def app_install_url(slug: str | None = None) -> str:
    """Install-page URL for installing the GitHub App on a repository."""
    return f"https://github.com/apps/{slug or github_app_slug()}/installations/new"


def parse_installations(payload: object) -> list[dict]:
    """Extract installation ids and the app slug from GET /user/installations."""
    if not isinstance(payload, dict) or not isinstance(payload.get("installations"), list):
        raise GithubAppError(
            "GitHub returned an unexpected installation listing; try signing in again"
        )
    installations = []
    app_slug = ""
    for entry in payload["installations"]:
        if not isinstance(entry, dict) or not entry.get("id"):
            continue
        installations.append({"id": entry["id"]})
        slug = entry.get("app_slug")
        if isinstance(slug, str) and slug and not app_slug:
            app_slug = slug
    return installations, app_slug


def parse_installation_repositories(
    payload: object, installation_id: object
) -> list[dict]:
    """Normalize GET /user/installations/{id}/repositories for the picker."""
    if not isinstance(payload, dict) or not isinstance(payload.get("repositories"), list):
        raise GithubAppError(
            "GitHub returned an unexpected repository listing; try signing in again"
        )
    repositories = []
    for entry in payload["repositories"]:
        if not isinstance(entry, dict) or not entry.get("full_name"):
            continue
        permissions = entry.get("permissions")
        repositories.append(
            {
                "full_name": str(entry["full_name"]),
                "default_branch": str(entry.get("default_branch") or "main"),
                "private": bool(entry.get("private")),
                "push": bool(
                    isinstance(permissions, dict) and permissions.get("push")
                ),
                "installation_id": installation_id,
            }
        )
    return repositories


async def list_accessible_repositories(
    access_token: str, client: httpx.AsyncClient | None = None
) -> tuple[list[dict], str]:
    """Repositories this user can reach through the installed GitHub App.

    A GitHub App user access token only reaches repositories where the App
    is installed (the 'repo' OAuth scope does not apply to GitHub Apps), so
    the picker lists those installations instead of guessing.
    """
    owned_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=_http_timeout)
    try:
        response = await client.get(
            f"{GITHUB_API_BASE}/user/installations?per_page=100",
            headers={
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/vnd.github+json",
            },
        )
        if response.status_code != 200:
            raise GithubAppError(
                "Repository listing is unavailable for this sign-in; "
                "connect with a repository owner/name and a personal access "
                "token with repo scope instead"
            )
        installations, app_slug = parse_installations(response.json())
        merged: dict[str, dict] = {}
        for installation in installations[:MAX_INSTALLATIONS]:
            repos_response = await client.get(
                f"{GITHUB_API_BASE}/user/installations/"
                f"{installation['id']}/repositories?per_page=100",
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Accept": "application/vnd.github+json",
                },
            )
            if repos_response.status_code != 200:
                continue
            for repo in parse_installation_repositories(
                repos_response.json(), installation["id"]
            ):
                merged.setdefault(repo["full_name"].casefold(), repo)
                if len(merged) >= MAX_ACCESSIBLE_REPOS:
                    break
            if len(merged) >= MAX_ACCESSIBLE_REPOS:
                break
        return list(merged.values()), app_slug
    finally:
        if owned_client:
            await client.aclose()


RETRY_STATE_PREFIX = "r."


def generate_state(retry: bool = False) -> str:
    """Random OAuth state value used to link callback to the session.

    A retry state is minted for the second sign-in attempt after a state
    mismatch. The callback can then tell "restart once" apart from looping
    forever in a browser whose cookies never round-trip. token_urlsafe
    never emits a dot, so the prefix cannot collide with plain states.
    """
    value = secrets.token_urlsafe(24)
    return RETRY_STATE_PREFIX + value if retry else value


def is_retry_state(state: str) -> bool:
    """True when state was minted for a second sign-in attempt."""
    return state.startswith(RETRY_STATE_PREFIX)


def authorize_url(state: str, redirect_uri: str | None = None) -> str:
    """Full GitHub App user authorization URL for the web flow."""
    return (
        GITHUB_AUTHORIZE_URL
        + "?"
        + urlencode(
            {
                "client_id": github_app_client_id(),
                "redirect_uri": redirect_uri or github_app_redirect_uri(),
                "scope": GITHUB_APP_SCOPE,
                "state": state,
            }
        )
    )


def plugin_catalog() -> list[dict]:
    """Plugins advertised to the agent window "+ plugin" picker."""
    return [
        {
            "id": "github",
            "name": "GitHub",
            "provider": "EntropyApp-agent",
            "description": (
                "Connect a GitHub repository so the agent can pull its files, "
                "work on them, and push verified changes back as one commit."
            ),
            "auth": {
                "kind": "oauth",
                "provider": "EntropyApp-agent GitHub App",
                "authorize_path": "/github/app/authorize",
                "client_id": github_app_client_id(),
                "scope": GITHUB_APP_SCOPE,
            },
            "tools": ["github_status", "github_pull", "github_push"],
        },
        {
            "id": "web",
            "name": "Web Search & Reader",
            "provider": "TAUT",
            "description": (
                "Search the live web and read public webpages in real time "
                "for current facts, research, documentation, and news."
            ),
            "auth": {
                "kind": "none",
            },
            "tools": ["web_search", "web_read"],
        },
    ]


def catalog_plugin_ids() -> set[str]:
    """Plugin ids advertised by the catalog.

    Everything that keys off "which plugins exist" (per-agent plugin
    validation, the generic per-plugin toggle endpoint, frontend tabs)
    derives from this, so adding a plugin to ``plugin_catalog`` is the
    only change a new plugin needs.
    """
    return {
        plugin["id"]
        for plugin in plugin_catalog()
        if isinstance(plugin.get("id"), str) and plugin["id"]
    }


def token_session_fields(token_data: dict, issued_at: float | None = None) -> dict:
    """Map a GitHub App token response onto session fields.

    GitHub App user access tokens expire (typically after 8 hours) and come
    with a refresh token, unlike classic OAuth app tokens.
    """
    access_token = token_data.get("access_token") or ""
    issued = issued_at if issued_at is not None else time.time()
    fields: dict[str, object] = {"github_token": access_token}
    expires_in = token_data.get("expires_in")
    if isinstance(expires_in, (int, float)) and expires_in > 0:
        fields["github_token_expires_at"] = issued + float(expires_in)
    refresh_token = token_data.get("refresh_token")
    if refresh_token:
        fields["github_refresh_token"] = refresh_token
    return fields


def token_expired(
    expires_at: object,
    now: float | None = None,
    margin: float = 300.0,
) -> bool:
    """Whether a token expiry timestamp is within its refresh margin."""
    if not isinstance(expires_at, (int, float)) or expires_at <= 0:
        return False
    now = now if now is not None else time.time()
    return now >= float(expires_at) - margin


async def exchange_code(code: str, redirect_uri: str | None = None) -> dict:
    """Exchange a GitHub App authorization code for a user token."""
    client_secret = github_app_client_secret()
    if not client_secret:
        raise GithubAppError(
            "The GitHub App client secret is not configured; set the "
            "github_app_client_secret environment variable to the "
            "EntropyApp-agent client secret"
        )
    async with httpx.AsyncClient(timeout=_http_timeout) as client:
        response = await client.post(
            GITHUB_TOKEN_URL,
            headers={"Accept": "application/json"},
            data={
                "client_id": github_app_client_id(),
                "client_secret": client_secret,
                "code": code,
                "redirect_uri": redirect_uri or github_app_redirect_uri(),
            },
        )
    token_data = _json_or_error(response)
    if not token_data.get("access_token"):
        detail = token_data.get("error_description") or token_data.get("error")
        if detail:
            raise GithubAppError(
                f"GitHub App sign-in could not be completed: {detail}"
            )
        raise GithubAppError(
            "GitHub App sign-in could not be completed; the code may be "
            "expired or the client secret mismatched"
        )
    return token_data


async def refresh_access_token(refresh_token: str) -> dict:
    """Refresh an expired GitHub App user access token."""
    client_secret = github_app_client_secret()
    if not client_secret:
        raise GithubAppError(
            "The GitHub App client secret is not configured; set the "
            "github_app_client_secret environment variable"
        )
    async with httpx.AsyncClient(timeout=_http_timeout) as client:
        response = await client.post(
            GITHUB_TOKEN_URL,
            headers={"Accept": "application/json"},
            data={
                "client_id": github_app_client_id(),
                "client_secret": client_secret,
                "grant_type": "refresh_token",
                "refresh_token": refresh_token,
            },
        )
    token_data = _json_or_error(response)
    if not token_data.get("access_token"):
        detail = token_data.get("error_description") or token_data.get("error")
        if detail:
            raise GithubAppError(
                f"The GitHub App session could not be refreshed: {detail}"
            )
        raise GithubAppError(
            "The GitHub App session could not be refreshed; sign in again"
        )
    return token_data


async def fetch_user_identity(access_token: str) -> dict:
    """Load the login and a verified email for a GitHub App user token."""
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/vnd.github+json",
    }
    async with httpx.AsyncClient(timeout=_http_timeout) as client:
        user_response = await client.get(f"{GITHUB_API_BASE}/user", headers=headers)
        user = _json_or_error(user_response)
        email = user.get("email")
        if not email:
            emails_response = await client.get(
                f"{GITHUB_API_BASE}/user/emails", headers=headers
            )
            emails = _json_or_error(emails_response, allow_list=True)
            email = primary_email(emails) if isinstance(emails, list) else None
        if not user.get("login") or not email:
            raise GithubAppError(
                "GitHub did not return a verified email; reauthorize with the "
                "user:email scope"
            )
        return {"login": user["login"], "email": email}


def primary_email(entries: list) -> str | None:
    """Pick the primary verified email from the GitHub emails endpoint."""
    email_entries = [entry for entry in entries if isinstance(entry, dict)]
    primary = next(
        (
            entry["email"]
            for entry in email_entries
            if entry.get("primary") and entry.get("verified") and entry.get("email")
        ),
        None,
    )
    return primary or next(
        (entry["email"] for entry in email_entries if entry.get("email")),
        None,
    )


def _json_or_error(
    response: httpx.Response, *, allow_list: bool = False
) -> dict | list:
    try:
        payload = response.json()
    except ValueError as exc:
        raise GithubAppError(
            "GitHub returned an unexpected response; try signing in again"
        ) from exc
    valid_types = (dict, list) if allow_list else (dict,)
    if not isinstance(payload, valid_types):
        raise GithubAppError(
            "GitHub returned an unexpected response; try signing in again"
        )
    return payload
