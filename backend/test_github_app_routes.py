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

    async def test_setup_redirect_exchanges_the_install_code_and_signs_in(self):
        request = _fake_request("https", "taut.twss.shop")
        exchange = AsyncMock(
            return_value={
                "access_token": "install-token",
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
                code="install-code",
                state="",
                installation_id="189422753",
                setup_action="install",
            )
        self.assertEqual(response.headers["location"], "/")
        exchange.assert_awaited_once_with(
            "install-code", "https://taut.twss.shop/github/app/callback"
        )
        self.assertEqual(request.session["email"], "octo@example.com")
        self.assertEqual(request.session["github_token"], "install-token")
        self.assertEqual(request.session["github_auth"], "github_app")
        self.assertEqual(
            request.session["github_installation_id"], "189422753"
        )

    async def test_setup_redirect_keeps_agent_page_when_signing_in_from_install_code(self):
        request = _fake_request(
            "https",
            "taut.twss.shop",
            session={"github_app_return": "/agent/agent-7"},
        )
        exchange = AsyncMock(return_value={"access_token": "install-token"})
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
                code="install-code",
                state="",
                installation_id="189422753",
                setup_action="install",
            )
        self.assertEqual(response.headers["location"], "/agent/agent-7")
        self.assertNotIn("github_app_return", request.session)

    async def test_setup_redirect_falls_back_to_authorize_when_exchange_fails(self):
        request = _fake_request(
            "https",
            "taut.twss.shop",
            session={"github_app_return": "/agent/agent-7"},
        )
        with patch.object(
            server_module.github_app,
            "exchange_code",
            new=AsyncMock(side_effect=server_module.github_app.GithubAppError("bad code")),
        ):
            response = await server_module.github_app_callback(
                request,
                code="expired-code",
                state="",
                installation_id="189422753",
                setup_action="install",
            )
        self.assertEqual(
            response.headers["location"], "/github/app/authorize?agent=agent-7"
        )
        self.assertEqual(
            request.session["github_installation_id"], "189422753"
        )

    async def test_stateless_code_restarts_the_state_based_sign_in(self):
        # GitHub itself started the authorization (install-time interstitial
        # for an account that had the App installed but not authorized), so
        # the callback carries a code with no state and no install params.
        # The code is never exchanged; our own sign-in is restarted and
        # GitHub bounces the now-authorized user straight back.
        request = _fake_request("https", "taut.twss.shop")
        exchange = AsyncMock()
        with patch.object(
            server_module.github_app, "exchange_code", new=exchange
        ):
            response = await server_module.github_app_callback(
                request, code="stateless-code", state=""
            )
        self.assertIsInstance(response, RedirectResponse)
        self.assertEqual(
            response.headers["location"], "/github/app/authorize"
        )
        exchange.assert_not_awaited()
        self.assertNotIn("github_installation_id", request.session)

    async def test_bare_installation_id_without_setup_action_starts_sign_in(
        self,
    ):
        request = _fake_request(
            "https",
            "taut.twss.shop",
            session={"github_app_return": "/agent/agent-9"},
        )
        response = await server_module.github_app_callback(
            request, code="", state="", installation_id="189422753"
        )
        self.assertEqual(
            response.headers["location"], "/github/app/authorize?agent=agent-9"
        )
        self.assertEqual(
            request.session["github_installation_id"], "189422753"
        )

    async def test_state_mismatch_restarts_the_sign_in_once(self):
        # Session cookie did not survive the GitHub redirect: the state
        # came back but the session does not know it.
        request = _fake_request("https", "taut.twss.shop")
        response = await server_module.github_app_callback(
            request, code="the-code", state="plain-state"
        )
        self.assertIsInstance(response, RedirectResponse)
        self.assertEqual(
            response.headers["location"], "/github/app/authorize?retry=1"
        )

    async def test_state_mismatch_restart_keeps_agent_page_when_session_survived(
        self,
    ):
        # Two authorize tabs: the session lives on but its stored state was
        # overwritten by the newer tab, so the older tab's callback mismatches.
        request = _fake_request(
            "https",
            "taut.twss.shop",
            session={
                "github_app_state": "newer-state",
                "github_app_return": "/agent/agent-7",
            },
        )
        response = await server_module.github_app_callback(
            request, code="the-code", state="older-state"
        )
        self.assertIsInstance(response, RedirectResponse)
        self.assertEqual(
            response.headers["location"],
            "/github/app/authorize?agent=agent-7&retry=1",
        )

    async def test_retried_state_mismatch_shows_friendly_error_page(self):
        request = _fake_request("https", "taut.twss.shop")
        response = await server_module.github_app_callback(
            request, code="the-code", state="r.already-retried"
        )
        self.assertEqual(response.status_code, 400)
        body = response.body.decode("utf-8")
        self.assertIn("could not be verified", body)
        self.assertIn("cookies", body)
        self.assertIn('href="/github/app/authorize"', body)

    async def test_matching_retry_state_still_signs_the_user_in(self):
        request = _fake_request(
            "https",
            "taut.twss.shop",
            session={
                "github_app_state": "r.retry-state",
                "github_app_redirect_uri": (
                    "https://taut.twss.shop/github/app/callback"
                ),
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
                request, code="the-code", state="r.retry-state"
            )
        self.assertEqual(response.headers["location"], "/")
        self.assertEqual(request.session["email"], "octo@example.com")
        self.assertEqual(request.session["github_token"], "user-token")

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


class GithubAppStateTests(unittest.TestCase):
    """State minting for the once-only sign-in self-heal."""

    def test_retry_state_is_recognized_and_plain_state_is_not(self):
        retry_state = server_module.github_app.generate_state(retry=True)
        plain_state = server_module.github_app.generate_state()
        self.assertTrue(server_module.github_app.is_retry_state(retry_state))
        self.assertFalse(server_module.github_app.is_retry_state(plain_state))
        self.assertNotEqual(retry_state, plain_state)

    def test_generated_states_differ(self):
        states = {server_module.github_app.generate_state() for _ in range(8)}
        self.assertEqual(len(states), 8)


class GithubAppAuthorizeTests(unittest.IsolatedAsyncioTestCase):
    """GET /github/app/authorize state minting."""

    async def test_plain_authorize_mints_unmarked_state(self):
        request = _fake_request("https", "taut.twss.shop")
        await server_module.github_app_authorize(request)
        state = request.session["github_app_state"]
        self.assertFalse(server_module.github_app.is_retry_state(state))

    async def test_retry_authorize_mints_retry_state(self):
        request = _fake_request("https", "taut.twss.shop")
        await server_module.github_app_authorize(request, retry=True)
        state = request.session["github_app_state"]
        self.assertTrue(server_module.github_app.is_retry_state(state))
        self.assertEqual(
            request.session["github_app_redirect_uri"],
            "https://taut.twss.shop/github/app/callback",
        )


class GithubAppRepositoriesTests(unittest.IsolatedAsyncioTestCase):
    """GET /api/github/app/repositories self-serve states."""

    @staticmethod
    def _signed_in_request():
        return _fake_request(
            "https", "taut.twss.shop", session={"email": "octo@example.com"}
        )

    async def test_without_token_reports_needs_install(self):
        request = self._signed_in_request()
        with patch.object(
            server_module,
            "session_github_token",
            new=AsyncMock(return_value=None),
        ):
            response = await server_module.github_app_repositories(request)
        self.assertFalse(response["signed_in"])
        self.assertTrue(response["needs_install"])
        self.assertEqual(response["repositories"], [])
        self.assertIn("installations/new", response["install_url"])

    async def test_without_installations_reports_needs_install(self):
        request = self._signed_in_request()
        with patch.object(
            server_module,
            "session_github_token",
            new=AsyncMock(return_value="user-token"),
        ), patch.object(
            server_module.github_app,
            "list_accessible_repositories",
            new=AsyncMock(return_value=([], "entropyapp-agent")),
        ):
            response = await server_module.github_app_repositories(request)
        self.assertTrue(response["signed_in"])
        self.assertTrue(response["needs_install"])
        self.assertTrue(response["listing_available"])
        self.assertIn("installations/new", response["install_url"])

    async def test_with_repositories_reports_install_done(self):
        request = self._signed_in_request()
        with patch.object(
            server_module,
            "session_github_token",
            new=AsyncMock(return_value="user-token"),
        ), patch.object(
            server_module.github_app,
            "list_accessible_repositories",
            new=AsyncMock(
                return_value=([{"full_name": "octocat/hello"}], "entropyapp-agent")
            ),
        ):
            response = await server_module.github_app_repositories(request)
        self.assertTrue(response["signed_in"])
        self.assertFalse(response["needs_install"])
        self.assertEqual(
            response["repositories"], [{"full_name": "octocat/hello"}]
        )

    async def test_requires_authentication(self):
        request = _fake_request("https", "taut.twss.shop")
        with self.assertRaises(HTTPException) as ctx:
            await server_module.github_app_repositories(request)
        self.assertEqual(ctx.exception.status_code, 401)


class _StubAgentManager:
    """Minimal agent_manager stand-in for the toggle endpoint tests."""

    def __init__(self):
        self.saved = None

    async def get_plugins(self, agent_id, email):
        return {"agent_id": agent_id, "plugins": ["web"]}

    async def save_plugins(self, agent_id, email, plugins):
        self.saved = list(plugins)
        return {"agent_id": agent_id, "plugins": self.saved}


class ToggleAgentPluginTests(unittest.IsolatedAsyncioTestCase):
    """POST /api/agents/{agent_id}/plugins/{plugin_id} behavior."""

    @staticmethod
    def _request():
        return _fake_request(
            "https", "taut.twss.shop", session={"email": "octo@example.com"}
        )

    async def test_enabling_adds_catalog_plugin_to_selection(self):
        stub = _StubAgentManager()
        with patch.object(server_module, "agent_manager", stub):
            response = await server_module.toggle_agent_plugin(
                "agent-1",
                "github",
                server_module.AgentPluginToggleRequest(enabled=True),
                self._request(),
            )
        self.assertEqual(stub.saved, ["github", "web"])
        self.assertEqual(response["plugins"], stub.saved)

    async def test_disabling_removes_plugin_from_selection(self):
        stub = _StubAgentManager()
        with patch.object(server_module, "agent_manager", stub):
            response = await server_module.toggle_agent_plugin(
                "agent-1",
                "web",
                server_module.AgentPluginToggleRequest(enabled=False),
                self._request(),
            )
        self.assertEqual(stub.saved, [])
        self.assertEqual(response["plugins"], stub.saved)

    async def test_unknown_plugin_is_rejected_without_touching_the_agent(self):
        stub = _StubAgentManager()
        with patch.object(server_module, "agent_manager", stub):
            with self.assertRaises(HTTPException) as ctx:
                await server_module.toggle_agent_plugin(
                    "agent-1",
                    "does-not-exist",
                    server_module.AgentPluginToggleRequest(enabled=True),
                    self._request(),
                )
        self.assertEqual(ctx.exception.status_code, 404)
        self.assertIsNone(stub.saved)

    async def test_requires_authentication(self):
        request = _fake_request("https", "taut.twss.shop")
        with self.assertRaises(HTTPException) as ctx:
            await server_module.toggle_agent_plugin(
                "agent-1",
                "github",
                server_module.AgentPluginToggleRequest(enabled=True),
                request,
            )
        self.assertEqual(ctx.exception.status_code, 401)


if __name__ == "__main__":
    unittest.main()
