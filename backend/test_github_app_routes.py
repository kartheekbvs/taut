"""Unit tests for the GitHub App redirect URI derivation in the web flow.

GitHub matches the OAuth redirect_uri against the callback URLs registered
on the App, so the backend derives it from the origin of each incoming
request: http://localhost:8000 while developing locally and
https://taut.twss.shop (via proxy headers) in production.

The callback tests cover the post-install redirect GitHub makes after
someone installs the App: it carries installation_id + setup_action but no
OAuth state, because that flow starts on github.com.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from fastapi.responses import RedirectResponse

from app import server as server_module


def _fake_request(scheme, host, headers=None, session=None):
    return SimpleNamespace(
        headers=headers or {},
        url=SimpleNamespace(scheme=scheme, netloc=host),
        session=session if session is not None else {},
    )


class GithubAppRedirectUriTests(unittest.TestCase):
    def test_derives_local_callback_from_plain_request(self):
        request = _fake_request("http", "localhost:8000")
        self.assertEqual(
            server_module._github_app_request_redirect_uri(request),
            "http://localhost:8000/github/app/callback",
        )

    def test_uses_forwarded_proto_and_host_behind_proxy(self):
        request = _fake_request(
            "http",
            "internal:8000",
            headers={"x-forwarded-proto": "https", "host": "taut.twss.shop"},
        )
        self.assertEqual(
            server_module._github_app_request_redirect_uri(request),
            "https://taut.twss.shop/github/app/callback",
        )

    def test_first_value_of_forwarded_proto_wins(self):
        request = _fake_request(
            "http",
            "internal:8000",
            headers={"x-forwarded-proto": "https,http", "host": "taut.twss.shop"},
        )
        self.assertEqual(
            server_module._github_app_request_redirect_uri(request),
            "https://taut.twss.shop/github/app/callback",
        )

    def test_explicit_env_override_wins_over_request_origin(self):
        import os

        request = _fake_request(
            "http",
            "localhost:8000",
            headers={"x-forwarded-proto": "https", "host": "taut.twss.shop"},
        )
        previous = os.environ.pop("github_app_redirect_uri", None)
        try:
            os.environ["github_app_redirect_uri"] = "https://env.example/cb"
            self.assertEqual(
                server_module._github_app_request_redirect_uri(request),
                "https://env.example/cb",
            )
        finally:
            os.environ.pop("github_app_redirect_uri", None)
            if previous is not None:
                os.environ["github_app_redirect_uri"] = previous


class GithubAppCallbackTests(unittest.IsolatedAsyncioTestCase):
    """Behavior of GET /github/app/callback, including install redirects."""

    async def test_setup_redirect_for_signed_in_user_returns_home(self):
        request = _fake_request(
            "https",
            "taut.twss.shop",
            session={
                "github_auth": "github_app",
                "github_token": "user-token",
            },
        )
        response = await server_module.github_app_callback(
            request,
            code="",
            state="",
            installation_id="189422753",
            setup_action="install",
        )
        self.assertIsInstance(response, RedirectResponse)
        self.assertEqual(response.headers["location"], "/")
        self.assertEqual(
            request.session["github_installation_id"], "189422753"
        )

    async def test_setup_redirect_for_signed_in_user_keeps_agent_page(self):
        request = _fake_request(
            "https",
            "taut.twss.shop",
            session={
                "github_auth": "github_app",
                "github_token": "user-token",
                "github_app_return": "/agent/agent-42",
            },
        )
        response = await server_module.github_app_callback(
            request,
            code="",
            state="",
            installation_id="189422753",
            setup_action="install",
        )
        self.assertEqual(response.headers["location"], "/agent/agent-42")
        self.assertNotIn("github_app_return", request.session)

    async def test_setup_redirect_for_new_user_starts_authorize_flow(self):
        request = _fake_request("https", "taut.twss.shop")
        response = await server_module.github_app_callback(
            request,
            code="",
            state="",
            installation_id="189422753",
            setup_action="install",
        )
        self.assertEqual(
            response.headers["location"], "/github/app/authorize"
        )
        self.assertEqual(
            request.session["github_installation_id"], "189422753"
        )

    async def test_setup_redirect_preserves_the_agent_return_page(self):
        request = _fake_request(
            "https",
            "taut.twss.shop",
            session={"github_app_return": "/agent/agent-7"},
        )
        response = await server_module.github_app_callback(
            request,
            code="",
            state="",
            installation_id="189422753",
            setup_action="install",
        )
        self.assertEqual(
            response.headers["location"], "/github/app/authorize?agent=agent-7"
        )
        self.assertEqual(
            request.session["github_app_return"], "/agent/agent-7"
        )

    async def test_setup_redirect_never_exchanges_a_stateless_code(self):
        request = _fake_request("https", "taut.twss.shop")
        with patch.object(
            server_module.github_app,
            "exchange_code",
            new=AsyncMock(side_effect=AssertionError("must not exchange")),
        ):
            response = await server_module.github_app_callback(
                request,
                code="crafted-code",
                state="",
                installation_id="189422753",
                setup_action="install",
            )
        self.assertEqual(
            response.headers["location"], "/github/app/authorize"
        )

    async def test_stateless_code_without_install_is_rejected(self):
        request = _fake_request("https", "taut.twss.shop")
        with self.assertRaises(HTTPException) as ctx:
            await server_module.github_app_callback(
                request, code="crafted-code", state=""
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("state mismatch", ctx.exception.detail)

    async def test_missing_code_is_rejected(self):
        request = _fake_request("https", "taut.twss.shop")
        with self.assertRaises(HTTPException) as ctx:
            await server_module.github_app_callback(
                request, code="", state="", installation_id=None
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("authorization code", ctx.exception.detail)

    async def test_matching_state_still_signs_the_user_in(self):
        request = _fake_request(
            "https",
            "taut.twss.shop",
            session={
                "github_app_state": "state-1",
                "github_app_redirect_uri": "https://taut.twss.shop/github/app/callback",
            },
        )
        exchange = AsyncMock(
            return_value={
                "access_token": "user-token",
                "expires_in": 28800,
                "refresh_token": "refresh-token",
            }
        )
        identity = AsyncMock(
            return_value={"login": "octocat", "email": "octo@example.com"}
        )
        with patch.object(
            server_module.github_app, "exchange_code", new=exchange
        ), patch.object(
            server_module.github_app, "fetch_user_identity", new=identity
        ):
            response = await server_module.github_app_callback(
                request,
                code="the-code",
                state="state-1",
                installation_id="189422753",
            )
        self.assertEqual(response.headers["location"], "/")
        exchange.assert_awaited_once_with(
            "the-code", "https://taut.twss.shop/github/app/callback"
        )
        self.assertEqual(request.session["email"], "octo@example.com")
        self.assertEqual(request.session["github_token"], "user-token")
        self.assertEqual(request.session["github_auth"], "github_app")
        self.assertEqual(
            request.session["github_installation_id"], "189422753"
        )


if __name__ == "__main__":
    unittest.main()
