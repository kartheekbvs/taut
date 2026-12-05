"""Unit tests for the GitHub App redirect URI derivation in the web flow.

GitHub matches the OAuth redirect_uri against the callback URLs registered
on the App, so the backend derives it from the origin of each incoming
request: http://localhost:8000 while developing locally and
https://taut.twss.shop (via proxy headers) in production.
"""

import unittest
from types import SimpleNamespace

from app import server as server_module


def _fake_request(scheme, host, headers=None):
    return SimpleNamespace(
        headers=headers or {},
        url=SimpleNamespace(scheme=scheme, netloc=host),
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


if __name__ == "__main__":
    unittest.main()
