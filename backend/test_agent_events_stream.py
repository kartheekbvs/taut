"""Regression tests for the agent SSE event stream.

Covers the fixes for the disturbed agent loop:
- replayed stored events must not be re-delivered live or by the final flush
- a reconnect with from_event must only deliver events the client missed
"""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app import server as server_module


def parse_frames(chunks):
    events = []
    for chunk in chunks:
        text = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
        for line in text.split("\n\n"):
            line = line.strip()
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


class AgentEventsStreamTests(unittest.IsolatedAsyncioTestCase):
    def _fake_manager(self, project, running):
        manager = SimpleNamespace()
        manager._get_project = lambda agent_id, email: project
        manager._load_responses = staticmethod(
            lambda project: project["responses"]
        )
        manager._is_agent_running = lambda agent_id: running["value"]
        return manager

    async def _collect(self, agent_id, from_event):
        request = SimpleNamespace(session={"email": "user@example.test"})
        response = await server_module.agent_events(
            agent_id, request, from_event=from_event
        )
        chunks = []
        async for chunk in response.body_iterator:
            chunks.append(chunk)
        return parse_frames(chunks)

    async def test_live_events_are_delivered_once(self):
        stored = [
            {"type": "status", "payload": {"text": "old one"}},
            {"type": "status", "payload": {"text": "old two"}},
        ]
        project = {
            "id": "agent-1",
            "responses": {
                "messages": [],
                "task_outputs": {},
                "events": stored,
                "selected_files": [],
                "workspace_snapshot": None,
                "preview": None,
            },
        }
        running = {"value": True}
        manager = self._fake_manager(project, running)
        queue = asyncio.Queue()
        server_module._agent_event_queues["agent-1"] = queue

        async def run_agent():
            await queue.put({"type": "status", "text": "live one"})
            await queue.put({"type": "status", "text": "live two"})
            stored.append({"type": "status", "payload": {"text": "live one"}})
            stored.append({"type": "status", "payload": {"text": "live two"}})
            running["value"] = False

        agent_task = asyncio.create_task(run_agent())
        with patch.object(server_module, "agent_manager", manager):
            events = await self._collect("agent-1", from_event=2)
        await agent_task
        server_module._agent_event_queues.pop("agent-1", None)

        # Replayed nothing (from_event covers stored), live delivered once,
        # final flush must not repeat the live events.
        self.assertEqual(
            [event.get("text") for event in events],
            ["live one", "live two"],
        )

    async def test_replay_only_delivers_missed_events(self):
        stored = [
            {"type": "assistant_message", "payload": {"content": "answer one"}},
            {"type": "assistant_message", "payload": {"content": "answer two"}},
            {"type": "assistant_message", "payload": {"content": "answer three"}},
        ]
        project = {
            "id": "agent-1",
            "responses": {
                "messages": [],
                "task_outputs": {},
                "events": stored,
                "selected_files": [],
                "workspace_snapshot": None,
                "preview": None,
            },
        }
        running = {"value": False}
        manager = self._fake_manager(project, running)

        with patch.object(server_module, "agent_manager", manager):
            events = await self._collect("agent-1", from_event=2)

        self.assertEqual(
            [event.get("content") for event in events],
            ["answer three"],
        )

    async def test_mid_run_reconnect_drains_queue_backlog(self):
        stored = [
            {"type": "assistant_message", "payload": {"content": "answer one"}},
            {"type": "assistant_message", "payload": {"content": "answer two"}},
        ]
        project = {
            "id": "agent-1",
            "responses": {
                "messages": [],
                "task_outputs": {},
                "events": stored,
                "selected_files": [],
                "workspace_snapshot": None,
                "preview": None,
            },
        }
        running = {"value": True}
        manager = self._fake_manager(project, running)
        queue = asyncio.Queue()
        # Backlog from before the reconnect: already persisted.
        queue.put_nowait({"type": "assistant_message", "content": "answer two"})
        server_module._agent_event_queues["agent-1"] = queue

        async def run_agent():
            await asyncio.sleep(0.01)
            stored.append(
                {"type": "assistant_message", "payload": {"content": "answer three"}}
            )
            await queue.put({"type": "assistant_message", "content": "answer three"})
            running["value"] = False

        agent_task = asyncio.create_task(run_agent())
        with patch.object(server_module, "agent_manager", manager):
            events = await self._collect("agent-1", from_event=0)
        await agent_task
        server_module._agent_event_queues.pop("agent-1", None)

        # The persisted backlog is replayed once and not re-delivered from
        # the queue; the new live event arrives exactly once.
        self.assertEqual(
            [event.get("content") for event in events],
            ["answer one", "answer two", "answer three"],
        )


if __name__ == "__main__":
    unittest.main()
