"""Unit tests for the GitHub App OAuth helpers and the plugin catalog.

Only the pure helpers are tested here; network calls to GitHub are exercised
in real usage, not in these tests.
"""

import asyncio
import urllib.parse

import httpx
import pytest

from app import github_app as github_app_module
from app.github_app import (
    AGENT_ID_PATTERN,
    GITHUB_APP_CLIENT_ID_DEFAULT,
    GITHUB_APP_REDIRECT_URI_DEFAULT,
    generate_state,
    github_app_client_id,
    github_app_redirect_uri,
    github_app_redirect_uri_config,
    authorize_url,
    exchange_code,
    plugin_catalog,
    primary_email,
    token_expired,
    token_session_fields,
)


def test_client_id_defaults_to_entropyapp_agent(monkeypatch):
    monkeypatch.delenv("github_app_client_id", raising=False)
    assert github_app_client_id() == GITHUB_APP_CLIENT_ID_DEFAULT
    monkeypatch.setenv("github_app_client_id", "Iv23test")
    assert github_app_client_id() == "Iv23test"


def test_redirect_uri_defaults_and_overrides(monkeypatch):
    monkeypatch.delenv("github_app_redirect_uri", raising=False)
    assert github_app_redirect_uri() == GITHUB_APP_REDIRECT_URI_DEFAULT
    monkeypatch.setenv("github_app_redirect_uri", "https://example.com/cb")
    assert github_app_redirect_uri() == "https://example.com/cb"


def test_redirect_uri_config_reports_env_only(monkeypatch):
    monkeypatch.delenv("github_app_redirect_uri", raising=False)
    assert github_app_redirect_uri_config() is None
    monkeypatch.setenv("github_app_redirect_uri", "https://example.com/cb")
    assert github_app_redirect_uri_config() == "https://example.com/cb"


def test_authorize_url_accepts_request_redirect_uri(monkeypatch):
    """An explicit redirect_uri (the request origin) wins over env/default."""

    monkeypatch.setenv("github_app_redirect_uri", "https://env.example/cb")
    url = authorize_url("state-1", "http://localhost:8000/github/app/callback")
    query = dict(urllib.parse.parse_qsl(url.split("?", 1)[1]))
    assert query["redirect_uri"] == "http://localhost:8000/github/app/callback"
    assert query["state"] == "state-1"


def test_generate_state_is_unique_and_long():
    states = {generate_state() for _ in range(50)}
    assert len(states) == 50
    assert all(len(state) >= 24 for state in states)


def test_authorize_url_carries_oauth_parameters(monkeypatch):
    monkeypatch.delenv("github_app_client_id", raising=False)
    monkeypatch.delenv("github_app_redirect_uri", raising=False)
    url = authorize_url("state-123")
    assert url.startswith("https://github.com/login/oauth/authorize?")
    query = dict(urllib.parse.parse_qsl(url.split("?", 1)[1]))
    assert query["client_id"] == GITHUB_APP_CLIENT_ID_DEFAULT
    assert query["redirect_uri"] == GITHUB_APP_REDIRECT_URI_DEFAULT
    assert query["scope"] == "user:email repo"
    assert query["state"] == "state-123"


def test_plugin_catalog_advertises_the_github_app():
    catalog = plugin_catalog()
    ids = [plugin["id"] for plugin in catalog]
    assert "github" in ids
    plugin = next(item for item in catalog if item["id"] == "github")
    assert plugin["provider"] == "EntropyApp-agent"
    assert plugin["tools"] == ["github_status", "github_pull", "github_push"]
    auth = plugin["auth"]
    assert auth["authorize_path"] == "/github/app/authorize"
    assert auth["client_id"] == github_app_client_id()
    assert auth["scope"] == "user:email repo"


def test_plugin_catalog_advertises_the_web_plugin():
    catalog = plugin_catalog()
    plugin = next(item for item in catalog if item["id"] == "web")
    assert plugin["tools"] == ["web_search", "web_read"]
    assert plugin["auth"] == {"kind": "none"}


def test_token_session_fields_maps_expiry_and_refresh():
    issued_at = 1000.0
    fields = token_session_fields(
        {
            "access_token": "ghu_token",
            "expires_in": 28800,
            "refresh_token": "ghr_refresh",
        },
        issued_at=issued_at,
    )
    assert fields == {
        "github_token": "ghu_token",
        "github_token_expires_at": issued_at + 28800,
        "github_refresh_token": "ghr_refresh",
    }


def test_token_session_fields_without_expiry_keeps_token_only():
    fields = token_session_fields({"access_token": "classic_token"})
    assert fields == {"github_token": "classic_token"}


def test_token_expired_respects_refresh_margin():
    assert token_expired(1000.0, now=600.0) is False
    assert token_expired(1000.0, now=701.0) is True
    assert token_expired(1000.0, now=600.0, margin=0.0) is False
    assert token_expired(1000.0, now=1001.0, margin=0.0) is True


def test_token_expired_ignores_missing_or_invalid_values():
    assert token_expired(None) is False
    assert token_expired(0) is False
    assert token_expired("soon") is False


def test_primary_email_prefers_verified_primary():
    entries = [
        {"email": "a@example.com", "primary": False, "verified": True},
        {"email": "b@example.com", "primary": True, "verified": True},
        {"email": "c@example.com", "primary": True, "verified": False},
    ]
    assert primary_email(entries) == "b@example.com"


def test_primary_email_falls_back_to_any_email():
    entries = [
        {"email": "a@example.com", "primary": True, "verified": False},
        {"email": "fallback@example.com"},
    ]
    assert primary_email(entries) == "a@example.com"
    assert primary_email([]) is None
    assert primary_email(["not-a-dict"]) is None


def test_agent_id_pattern_matches_safe_ids():
    import re

    assert re.fullmatch(AGENT_ID_PATTERN, "abc-123_ABC")
    assert not re.fullmatch(AGENT_ID_PATTERN, "../escape")
    assert not re.fullmatch(AGENT_ID_PATTERN, "")
    assert not re.fullmatch(AGENT_ID_PATTERN, "id with spaces")


def test_exchange_code_sends_request_redirect_uri(monkeypatch):
    """The token exchange must replay the redirect_uri of the authorize URL."""

    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["form"] = request.read().decode()
        return httpx.Response(200, json={"access_token": "ghu_token"})

    class MockAsyncClient(httpx.AsyncClient):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(github_app_module.httpx, "AsyncClient", MockAsyncClient)
    monkeypatch.setenv("github_app_client_secret", "test_secret")
    monkeypatch.setenv("github_app_redirect_uri", "https://env.example/cb")

    token_data = asyncio.run(
        exchange_code("code123", "http://localhost:8000/github/app/callback")
    )

    assert token_data["access_token"] == "ghu_token"
    form = dict(urllib.parse.parse_qsl(captured["form"]))
    assert form["redirect_uri"] == "http://localhost:8000/github/app/callback"
    assert form["code"] == "code123"


def test_github_app_slug_default_and_env_override(monkeypatch):
    from app.github_app import GITHUB_APP_SLUG_DEFAULT

    monkeypatch.delenv("github_app_slug", raising=False)
    monkeypatch.delenv("GITHUB_APP_SLUG", raising=False)
    assert github_app_module.github_app_slug() == GITHUB_APP_SLUG_DEFAULT
    monkeypatch.setenv("github_app_slug", "custom-slug")
    assert github_app_module.github_app_slug() == "custom-slug"


def test_app_install_url_uses_slug():
    from app.github_app import app_install_url

    assert (
        app_install_url("my-app")
        == "https://github.com/apps/my-app/installations/new"
    )
    assert app_install_url().startswith("https://github.com/apps/")
    assert app_install_url().endswith("/installations/new")


def test_parse_installations_extracts_ids_and_slug():
    from app.github_app import parse_installations

    payload = {
        "installations": [
            {"id": 1, "app_slug": "entropyapp-agent"},
            {"id": 2, "app_slug": "entropyapp-agent"},
            {"no_id": True},
            "junk",
        ]
    }
    installations, app_slug = parse_installations(payload)
    assert installations == [{"id": 1}, {"id": 2}]
    assert app_slug == "entropyapp-agent"
    with pytest.raises(github_app_module.GithubAppError):
        parse_installations({"nope": []})
    with pytest.raises(github_app_module.GithubAppError):
        parse_installations(None)


def test_parse_installation_repositories_normalizes_entries():
    from app.github_app import parse_installation_repositories

    payload = {
        "repositories": [
            {
                "full_name": "kartheekbvs/taut",
                "default_branch": "main",
                "private": False,
                "permissions": {"push": True, "pull": True},
            },
            {
                "full_name": "octocat/Hello-World",
                "private": True,
                "permissions": {"push": False},
            },
            "junk",
            {"no_name": True},
        ]
    }
    repositories = parse_installation_repositories(payload, 42)
    assert repositories == [
        {
            "full_name": "kartheekbvs/taut",
            "default_branch": "main",
            "private": False,
            "push": True,
            "installation_id": 42,
        },
        {
            "full_name": "octocat/Hello-World",
            "default_branch": "main",
            "private": True,
            "push": False,
            "installation_id": 42,
        },
    ]
    with pytest.raises(github_app_module.GithubAppError):
        parse_installation_repositories({}, 1)


def test_list_accessible_repositories_merges_installations(monkeypatch):
    """The picker lists repositories the installed App can reach."""
    from app.github_app import list_accessible_repositories

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/user/installations":
            return httpx.Response(
                200,
                json={
                    "installations": [
                        {"id": 1, "app_slug": "entropyapp-agent"},
                        {"id": 2, "app_slug": "entropyapp-agent"},
                    ]
                },
            )
        if path == "/user/installations/1/repositories":
            return httpx.Response(
                200,
                json={
                    "repositories": [
                        {
                            "full_name": "kartheekbvs/taut",
                            "default_branch": "main",
                            "private": False,
                            "permissions": {"push": True},
                        }
                    ]
                },
            )
        if path == "/user/installations/2/repositories":
            return httpx.Response(
                200,
                json={
                    "repositories": [
                        {
                            "full_name": "KARTHEEKBVS/taut",
                            "default_branch": "main",
                            "private": False,
                            "permissions": {"push": True},
                        },
                        {
                            "full_name": "kartheekbvs/other",
                            "private": True,
                            "permissions": {"push": True},
                        },
                    ]
                },
            )
        return httpx.Response(404, json={"message": "Not Found"})

    class MockAsyncClient(httpx.AsyncClient):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(github_app_module.httpx, "AsyncClient", MockAsyncClient)

    repositories, app_slug = asyncio.run(
        list_accessible_repositories("ghu_token")
    )
    names = sorted(repo["full_name"] for repo in repositories)
    # Duplicate repos across installations are merged case-insensitively.
    assert names == ["kartheekbvs/other", "kartheekbvs/taut"]
    assert app_slug == "entropyapp-agent"
    assert all(repo["installation_id"] in (1, 2) for repo in repositories)


def test_list_accessible_repositories_rejects_non_listing_signin(monkeypatch):
    """Classic tokens cannot list installations; the failure is graceful."""
    from app.github_app import list_accessible_repositories

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"message": "Forbidden"})

    class MockAsyncClient(httpx.AsyncClient):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(github_app_module.httpx, "AsyncClient", MockAsyncClient)

    with pytest.raises(github_app_module.GithubAppError):
        asyncio.run(list_accessible_repositories("gho_classic_token"))
