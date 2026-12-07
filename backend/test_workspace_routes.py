"""Unit tests for the local workspace cache routes.

The routes expose the on-disk workspace cache: a health listing of the
user's workspaces and a prune endpoint that drops the user's
least-recently-used ones (their checkpoints live in Supabase, so eviction
only removes the local cache copy).
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from app import server as server_module


def _fake_request(session=None):
    return SimpleNamespace(session=session if session is not None else {})


class StubManager:
    """Records calls and returns canned manager payloads."""

    def __init__(self, list_payload=None, prune_payload=None):
        self.calls = []
        self._list_payload = list_payload
        self._prune_payload = prune_payload

    def list_local_workspaces(self, email):
        self.calls.append(("list", email))
        if self._list_payload is None:
            raise AssertionError("unexpected list call")
        return self._list_payload

    def prune_local_workspaces(self, email, max_workspaces):
        self.calls.append(("prune", email, max_workspaces))
        if self._prune_payload is None:
            raise AssertionError("unexpected prune call")
        return self._prune_payload


class ListWorkspacesRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_requires_authentication(self):
        with self.assertRaises(HTTPException) as ctx:
            await server_module.list_local_workspaces(_fake_request())
        self.assertEqual(ctx.exception.status_code, 401)

    async def test_returns_the_manager_listing(self):
        stub = StubManager(
            list_payload={
                "max_local": 5,
                "workspaces": [
                    {
                        "agent_id": "agent-1",
                        "bytes": 128,
                        "last_used": "2026-12-01T00:00:00+00:00",
                        "protected": False,
                    }
                ],
            }
        )
        with patch.object(server_module, "agent_manager", stub):
            response = await server_module.list_local_workspaces(
                _fake_request({"email": "octo@example.com"})
            )
        self.assertEqual(stub.calls, [("list", "octo@example.com")])
        self.assertEqual(response["max_local"], 5)
        self.assertEqual(
            [item["agent_id"] for item in response["workspaces"]],
            ["agent-1"],
        )


class PruneWorkspacesRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_requires_authentication(self):
        with self.assertRaises(HTTPException) as ctx:
            await server_module.prune_local_workspaces(_fake_request())
        self.assertEqual(ctx.exception.status_code, 401)

    async def test_prunes_with_the_instance_default_limit(self):
        stub = StubManager(
            prune_payload={"evicted": ["agent-old"], "remaining": 4, "max_local": 5}
        )
        with patch.object(server_module, "agent_manager", stub):
            response = await server_module.prune_local_workspaces(
                _fake_request({"email": "octo@example.com"})
            )
        self.assertEqual(
            stub.calls, [("prune", "octo@example.com", None)]
        )
        self.assertEqual(response["evicted"], ["agent-old"])
        self.assertEqual(response["remaining"], 4)

    async def test_prunes_with_an_explicit_limit(self):
        stub = StubManager(
            prune_payload={"evicted": ["agent-old"], "remaining": 0, "max_local": 0}
        )
        request = server_module.WorkspacePruneRequest(max_workspaces=0)
        with patch.object(server_module, "agent_manager", stub):
            response = await server_module.prune_local_workspaces(
                _fake_request({"email": "octo@example.com"}),
                request,
            )
        self.assertEqual(stub.calls, [("prune", "octo@example.com", 0)])
        self.assertEqual(response["max_local"], 0)


if __name__ == "__main__":
    unittest.main()
