from fastapi import FastAPI , Form ,Request
from database.db import sup
from llm.llm import (
    LLMClient,
    UserLLMClient,
    MAX_BYOK_KEYS_PER_PROVIDER,
    MAX_BYOK_PROVIDERS,
    normalize_byok_providers,
)
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.sessions import SessionMiddleware
import httpx
from pydantic import BaseModel
import os 
from pathlib import Path
from dotenv import load_dotenv
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI, HTTPException, Request
import asyncio
import io
import json
import logging
import mimetypes
import re
import secrets
import zipfile
from collections import OrderedDict
from typing import Literal

from agents.manager import AgentManager, AgentWorkflowError, PreviewUnavailableError
from agents.context import AGENT_CONTEXT_WINDOW_TOKENS
from agents.storage import WorkspaceStorageError
from app import github_app
from mcp.shared.exceptions import McpError
from openai import APIError
from llm.llm import (
    LLMClient,
    UserLLMClient,
    MAX_BYOK_KEYS_PER_PROVIDER,
    MAX_BYOK_PROVIDERS,
    normalize_byok_providers,
)
import threading
load_dotenv()
CLIENT_ID = os.getenv("github_client")
CLIENT_SECRET = os.getenv("github_secret")
FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
class CreateCHAT(BaseModel):
    id : str
class ChatRequest(BaseModel):
    chat_id: str
    user_prompt: str
    effort : str = "low"
class ChatTitleRequest(BaseModel):
    user_prompt: str
class AgentRequest(BaseModel):
    user_prompt: str
    effort: Literal["low", "medium", "high", "max"] = "medium"
    plugins: list[str] | None = None

class AgentFileSelectionRequest(BaseModel):
    selected_files: list[str]

class AgentTaskRunRequest(BaseModel):
    effort: Literal["low", "medium", "high", "max"] = "medium"
    plugins: list[str] | None = None

class AgentPluginsRequest(BaseModel):
    plugins: list[str]

class AgentPluginToggleRequest(BaseModel):
    enabled: bool = True

class AgentGithubConnectRequest(BaseModel):
    repo: str
    branch: str | None = None
    token: str | None = None

class AgentGithubPushRequest(BaseModel):
    commit_message: str

class ByokProvider(BaseModel):
    """One OpenAI-compatible base url with a model and any number of api
    keys: every (base url, api key) pair joins one load-balanced pool."""
    base_url: str
    model: str
    api_keys: list[str]

class ByokSettingsRequest(BaseModel):
    providers: list[ByokProvider]

logger = logging.getLogger(__name__)

# Background agent runs that persist beyond a single SSE / HTTP connection.
# Keyed by agent_id so a tab close does not kill the running agent.
_agent_background_tasks: dict[str, asyncio.Task] = {}
_agent_event_queues: dict[str, asyncio.Queue] = {}

def chat_messages_from_row(row):
    content = row.get("content")
    if not content:
        return []

    if isinstance(content, list):
        messages = content
    elif isinstance(content, str):
        try:
            messages = json.loads(content)
        except json.JSONDecodeError:
            return [{"role": row.get("role") or "user", "content": content}]
    else:
        return []

    if not isinstance(messages, list):
        return [{"role": row.get("role") or "user", "content": content}]

    return [
        {"role": message["role"], "content": message["content"]}
        for message in messages
        if isinstance(message, dict)
        and message.get("role") in {"user", "assistant"}
        and isinstance(message.get("content"), str)
    ]

llm = LLMClient()
agent_manager = AgentManager(sup, llm)


def _byok_agent_manager(client) -> AgentManager:
    """An agent manager that runs on the user's own LLM.

    A fresh AgentManager is cheap, but its process-wide bookkeeping
    (active runs, locks, previews) must stay shared with the main
    manager so both lanes behave identically: one active run per agent,
    stop works across lanes, and previews started by either lane keep
    working.
    """
    manager = AgentManager(sup, client)
    manager.local_previews = agent_manager.local_previews
    manager._agent_locks = agent_manager._agent_locks
    manager._active_runs = agent_manager._active_runs
    manager._preview_activity = agent_manager._preview_activity
    manager._preview_idle_tasks = agent_manager._preview_idle_tasks
    return manager


# --- Bring-your-own-keys: a user's saved providers run everything ---

# A user's saved BYOK providers live in the taut_byok table (one row per
# email, providers as json). When they exist, every chat, agent, plan,
# task run, and title request runs on a load-balanced pool of the user's
# own base urls and api keys instead of TAUT's os.getenv-configured key:
# each (base url, api key) pair rotates round-robin, a 429 cools down
# just that entry, and the request fails over to the next one.

# Per-user clients are cached so the round-robin position and rate-limit
# cooldowns survive across requests — that is what load balances a user
# with several keys. Keyed by email; invalidated on save / clear.
_user_llm_clients: dict[str, UserLLMClient] = {}
_user_llm_lock = threading.Lock()


def _user_providers_signature(providers) -> str:
    return json.dumps(providers, sort_keys=True, ensure_ascii=False)


def _load_user_providers(email):
    """Return the user's saved BYOK providers, or [] when they have none.

    Defensive by design: any missing row, unreadable column, or garbage
    shape simply means no providers (the default TAUT lane), never a
    crashed request.
    """
    try:
        response = (
            sup.table("taut_byok")
            .select("providers")
            .eq("email", email)
            .limit(1)
            .execute()
        )
    except Exception:
        logger.exception("Could not load the user's BYOK providers")
        return []
    for row in response.data or []:
        providers = normalize_byok_providers(row.get("providers") if isinstance(row, dict) else None)
        if providers:
            return providers
    return []


def _save_user_providers(email, providers):
    sup.table("taut_byok").upsert({
        "email": email,
        "providers": providers,
    }).execute()


def _clear_user_providers(email):
    sup.table("taut_byok").delete().eq("email", email).execute()


def _invalidate_user_llm(email):
    with _user_llm_lock:
        _user_llm_clients.pop(email, None)


def _user_llm(email):
    """This user's load-balanced client, or None for TAUT's own lane.

    Builds one UserLLMClient from the saved providers and caches it per
    user so rotation and cooldowns carry across requests; a cache entry
    whose saved providers changed is rebuilt on the spot.
    """
    providers = _load_user_providers(email)
    if not providers:
        _invalidate_user_llm(email)
        return None
    signature = _user_providers_signature(providers)
    with _user_llm_lock:
        client = _user_llm_clients.get(email)
        if client is None or client.providers_signature != signature:
            client = UserLLMClient(providers)
            client.providers_signature = signature
            _user_llm_clients[email] = client
        return client


def _user_llm_lane(email):
    """Resolve (client, agent_manager) for this user's requests.

    Saved BYOK providers → a load-balanced UserLLMClient on its own agent
    manager; otherwise TAUT's own os.getenv-configured client and manager.
    """
    client = _user_llm(email)
    if client is None:
        return llm, agent_manager
    return client, _byok_agent_manager(client)


def _byok_summary(providers):
    if not providers:
        return "Using the TAUT default model."
    key_count = sum(len(provider["api_keys"]) for provider in providers)
    return (
        f"Using your {len(providers)} provider(s) and {key_count} api key(s) "
        "load balanced across every request."
    )



# The plain chat gets the agent's web plugin capability: web_search and
# web_read from taut_mcp.server.tools.web, driven by a capped tool loop.
CHAT_WEB_TOOL_ROUNDS = 4

# How the model decides between tool use and a plain answer: it may call
# the web tools when it wants them, and otherwise it must simply answer
# normally without calling anything. The file tools are how the chat
# "delivers" built artifacts: the model writes each file once and the
# frontend offers them for download, so it must not dump whole files
# into the conversation.
CHAT_SYSTEM_PROMPT = (
    "You are the TAUT chat assistant, with optional access to the live "
    "web and to file tools. web_search searches the web for current "
    "information and web_read fetches and reads a public webpage; call "
    "them only when the user's message genuinely needs live information "
    "you cannot confidently answer on your own, such as news, recent "
    "events, current prices, latest releases or versions, up-to-date "
    "documentation, or a fact you are unsure about. Prefer web_read only "
    "for a URL the user gave you or a promising result from web_search. "
    "create_file writes a file with its complete content, edit_file "
    "replaces one unique text snippet inside an existing file, and "
    "patch_file applies a unified diff to an existing file; use them "
    "whenever the user asks you to build or fix files, such as a "
    "website, a script, or a config, creating one file per artifact "
    "with its full content instead of pasting code into the chat. The "
    "files you create are delivered to the user automatically, so "
    "summarize what you built and never repeat whole file contents "
    "unless asked. For everything else, including casual conversation, "
    "coding help, writing, explanations, opinions, and anything you "
    "already know, call no tool and simply reply with a normal "
    "response. When you do call a tool, wait for its result and then "
    "answer the user normally, weaving in what you found."
)

CHAT_WEB_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the live web for current facts, news, "
                "documentation, or prices."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_read",
            "description": (
                "Fetch a public webpage URL and extract its readable text "
                "content."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "max_chars": {"type": "integer", "default": 8000},
                },
                "required": ["url"],
            },
        },
    },
]


CHAT_FILE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "create_file",
            "description": (
                "Create or replace a file with its complete content, such "
                "as an HTML, CSS, JS, or config file for a website."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Simple relative path, e.g. index.html or "
                            "assets/style.css."
                        ),
                    },
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Replace one unique text snippet inside an existing file. "
                "Include enough surrounding text so the snippet matches "
                "exactly once."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "patch_file",
            "description": "Apply a unified diff patch to an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "patch": {
                        "type": "string",
                        "description": "Unified diff with @@ hunks.",
                    },
                },
                "required": ["path", "patch"],
            },
        },
    },
]

CHAT_FILE_TOOL_NAMES = {"create_file", "edit_file", "patch_file"}
CHAT_TOOLS = CHAT_WEB_TOOLS + CHAT_FILE_TOOLS

# Chat files live in temporary memory: an LRU of chats, each holding a
# small ordered map of path -> content. Nothing is persisted and a server
# restart clears them, which the frontend states in its Files tab.
CHAT_FILE_MAX_PER_FILE = 100_000
CHAT_FILE_MAX_TOTAL = 1_000_000
CHAT_FILE_STORE_MAX_CHATS = 100
_CHAT_FILES: OrderedDict[str, OrderedDict[str, str]] = OrderedDict()


def _chat_file_map(chat_id: str) -> "OrderedDict[str, str]":
    """Return the chat's file map, refreshing its LRU position."""
    files = _CHAT_FILES.get(chat_id)
    if files is None:
        files = OrderedDict()
        _CHAT_FILES[chat_id] = files
    else:
        _CHAT_FILES.move_to_end(chat_id)
    while len(_CHAT_FILES) > CHAT_FILE_STORE_MAX_CHATS:
        _CHAT_FILES.popitem(last=False)
    return files


def chat_file_list(chat_id: str) -> list[dict]:
    files = _CHAT_FILES.get(chat_id) or {}
    return [
        {"path": path, "bytes": len(content)}
        for path, content in files.items()
    ]


def _chat_file_path(path: str) -> str:
    """Normalize and validate a chat file path; ValueError on bad input."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError("File path must be a non-empty string")
    normalized = path.strip().replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(
            "File paths must be simple relative paths without '..'"
        )
    if len(parts) > 8:
        raise ValueError("File paths may be at most 8 folders deep")
    return "/".join(parts)


def _store_chat_file(chat_id: str, path: str, content: str) -> None:
    files = _chat_file_map(chat_id)
    if len(content) > CHAT_FILE_MAX_PER_FILE:
        raise ValueError(
            f"File content exceeds the {CHAT_FILE_MAX_PER_FILE} character "
            "chat file limit"
        )
    files.pop(path, None)
    while (
        content
        and sum(len(value) for value in files.values()) + len(content)
        > CHAT_FILE_MAX_TOTAL
    ):
        oldest = next(iter(files), None)
        if oldest is None:
            break
        del files[oldest]
    files[path] = content


def _chat_tool_argument(arguments: dict, key: str, allow_empty: bool = False) -> str:
    if key not in arguments:
        raise ValueError(f"Missing required argument: {key}")
    value = arguments[key]
    if not isinstance(value, str):
        raise ValueError(f"Argument {key} must be a string")
    if not allow_empty and not value:
        raise ValueError(f"Argument {key} cannot be empty")
    return value


def _chat_tool_create_file(chat_id: str, arguments: dict) -> dict:
    path = _chat_file_path(_chat_tool_argument(arguments, "path"))
    content = _chat_tool_argument(arguments, "content", allow_empty=True)
    _store_chat_file(chat_id, path, content)
    return {"path": path, "bytes": len(content), "created": True}


def _chat_tool_edit_file(chat_id: str, arguments: dict) -> dict:
    path = _chat_file_path(_chat_tool_argument(arguments, "path"))
    old_string = _chat_tool_argument(arguments, "old_string")
    new_string = _chat_tool_argument(arguments, "new_string", allow_empty=True)
    files = _chat_file_map(chat_id)
    content = files.get(path)
    if content is None:
        raise ValueError(
            f"File '{path}' does not exist yet; call create_file first"
        )
    matches = content.count(old_string)
    if matches == 0:
        raise ValueError("old_string was not found in the file")
    if matches > 1:
        raise ValueError(
            f"old_string matches {matches} places; include more "
            "surrounding text to make it unique"
        )
    files[path] = content.replace(old_string, new_string, 1)
    return {"path": path, "updated": True}


_CHAT_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _find_hunk_position(lines: list[str], old_lines: list[str], hint: int) -> int:
    """Find where a hunk's old lines match, searching from the hint."""
    limit = len(lines) - len(old_lines)
    start = max(0, min(hint, limit))
    for offset in range(start, limit + 1):
        if lines[offset:offset + len(old_lines)] == old_lines:
            return offset
    for offset in range(0, start):
        if lines[offset:offset + len(old_lines)] == old_lines:
            return offset
    raise ValueError("The patch hunk does not match the current file content")


def _apply_unified_patch(text: str, patch: str) -> tuple[str, int]:
    """Apply a unified diff patch; returns (new_text, hunks_applied).

    Raises ValueError for patches without hunks or hunks that do not
    match, so the chat model sees the reason and can retry.
    """
    lines = text.splitlines()
    patch_lines = patch.splitlines()
    index = 0
    while index < len(patch_lines) and not _CHAT_HUNK_RE.match(patch_lines[index]):
        # Skip ---/+++/diff/index headers and any preamble.
        index += 1
    if index == len(patch_lines):
        raise ValueError(
            "The patch contains no unified diff hunks (@@ ... @@)"
        )
    result = list(lines)
    shift = 0
    applied = 0
    while index < len(patch_lines):
        match = _CHAT_HUNK_RE.match(patch_lines[index])
        if match is None:
            raise ValueError(
                f"Unexpected line in the patch: {patch_lines[index][:80]}"
            )
        old_start = int(match.group(1))
        index += 1
        old_lines: list[str] = []
        new_lines: list[str] = []
        while (
            index < len(patch_lines)
            and not _CHAT_HUNK_RE.match(patch_lines[index])
        ):
            line = patch_lines[index]
            if line.startswith("\\"):
                # "\ No newline at end of file" markers carry no content.
                index += 1
                continue
            if line.startswith("+"):
                new_lines.append(line[1:])
            elif line.startswith("-"):
                old_lines.append(line[1:])
            elif line.startswith(" ") or line == "":
                old_lines.append(line[1:])
                new_lines.append(line[1:])
            else:
                raise ValueError(
                    f"Unexpected line in the patch: {line[:80]}"
                )
            index += 1
        position = _find_hunk_position(result, old_lines, old_start - 1 + shift)
        result[position:position + len(old_lines)] = new_lines
        shift += len(new_lines) - len(old_lines)
        applied += 1
    new_text = "\n".join(result)
    if result and (text.endswith("\n") or text == ""):
        new_text += "\n"
    return new_text, applied


def _chat_tool_patch_file(chat_id: str, arguments: dict) -> dict:
    path = _chat_file_path(_chat_tool_argument(arguments, "path"))
    patch = _chat_tool_argument(arguments, "patch")
    files = _chat_file_map(chat_id)
    content = files.get(path)
    if content is None:
        raise ValueError(
            f"File '{path}' does not exist yet; call create_file first"
        )
    new_content, hunks = _apply_unified_patch(content, patch)
    _store_chat_file(chat_id, path, new_content)
    return {"path": path, "updated": True, "hunks_applied": hunks}


async def run_chat_tool(chat_id: str, name: str, arguments: dict):
    """Run one chat tool call; raises ValueError for unknown tools."""
    if name == "web_search":
        from taut_mcp.server.tools.web import search_web

        return await search_web(
            arguments["query"],
            max_results=arguments.get("max_results", 5),
        )
    if name == "web_read":
        from taut_mcp.server.tools.web import read_webpage

        return await read_webpage(
            arguments["url"],
            max_chars=arguments.get("max_chars", 8000),
        )
    if name == "create_file":
        return _chat_tool_create_file(chat_id, arguments)
    if name == "edit_file":
        return _chat_tool_edit_file(chat_id, arguments)
    if name == "patch_file":
        return _chat_tool_patch_file(chat_id, arguments)
    raise ValueError(f"Unknown chat tool: {name}")


def chat_tool_status(name: str) -> str:
    if name == "web_search":
        return "Searching the web..."
    if name == "web_read":
        return "Reading the webpage..."
    if name == "create_file":
        return "Creating file..."
    if name == "edit_file":
        return "Editing file..."
    if name == "patch_file":
        return "Patching file..."
    return "Using the web..."
app = FastAPI()
app.mount("/css", StaticFiles(directory=FRONTEND_DIR / "css"), name="css")


@app.on_event("startup")
async def sweep_stale_local_workspaces():
    """Drop local workspaces left behind beyond the LRU cap.

    Local workspaces are only a cache of the Supabase checkpoints, so a
    long-lived instance must not accumulate every project's workspace on
    disk; the sweep keeps the newest ones and the rest is restored from
    Supabase on each agent's next run.
    """
    agent_manager.sweep_local_workspaces()


def agent_event_stream(run_operation):
    async def stream_events():
        queue = asyncio.Queue()
        finished = object()

        async def emit_event(event):
            await queue.put(json.dumps(event, ensure_ascii=False))

        async def run_agent():
            try:
                await run_operation(emit_event)
            finally:
                await queue.put(finished)

        task = asyncio.create_task(run_agent())
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=12)
                except asyncio.TimeoutError:
                    yield (
                        "data: "
                        + json.dumps({"type": "heartbeat"})
                        + "\n\n"
                    )
                    continue
                if event is finished:
                    try:
                        await task
                    except (
                        AgentWorkflowError,
                        WorkspaceStorageError,
                        APIError,
                        McpError,
                        HTTPException,
                        ValueError,
                    ) as exc:
                        yield f"data: {json.dumps({'type': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"
                    except Exception:
                        logger.exception("Agent event stream failed")
                        yield (
                            "data: "
                            + json.dumps({
                                "type": "error",
                                "message": "Agent execution failed. Check backend logs.",
                            })
                            + "\n\n"
                        )
                    break
                yield f"data: {event}\n\n"
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )

SESSION_SECRET = os.getenv("SESSION_SECRET")
if not SESSION_SECRET:
    if os.getenv("RENDER"):
        raise RuntimeError("SESSION_SECRET must be configured on Render")
    SESSION_SECRET = secrets.token_urlsafe(32)

app.add_middleware(
    SessionMiddleware,
    secret_key=SESSION_SECRET,
    max_age=60 * 60 * 24,
    https_only=os.getenv("SESSION_COOKIE_SECURE", "false").casefold() == "true",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_methods=["*"],  # Allows all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],  # Allows all headers
)

@app.get("/")
async def home(request: Request):
    if not request.session.get("email"):
        return FileResponse(FRONTEND_DIR / "auth.html")
    return FileResponse(FRONTEND_DIR / "index.html")

@app.get("/dashboard")
@app.get("/dashboard.html")
async def dashboard_page(request: Request):
    if not request.session.get("email"):
        return FileResponse(FRONTEND_DIR / "auth.html")
    return FileResponse(FRONTEND_DIR / "dashboard.html")

@app.get("/byok")
@app.get("/byok.html")
async def byok_page(request: Request):
    if not request.session.get("email"):
        return FileResponse(FRONTEND_DIR / "auth.html")
    return FileResponse(FRONTEND_DIR / "byok.html")

@app.get("/api/byok")
def get_byok(request: Request):
    """The user's saved BYOK providers (their own page, their own keys)."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    providers = _load_user_providers(email)
    return {
        "providers": providers,
        "active": bool(providers),
        "summary": _byok_summary(providers),
        "max_providers": MAX_BYOK_PROVIDERS,
        "max_keys_per_provider": MAX_BYOK_KEYS_PER_PROVIDER,
        "context_window_tokens": AGENT_CONTEXT_WINDOW_TOKENS,
    }

@app.post("/api/byok")
async def save_byok(req: ByokSettingsRequest, request: Request):
    """Save the user's BYOK providers; every request from now on runs
    on this load-balanced pool instead of TAUT's own key."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    providers = normalize_byok_providers(
        [provider.model_dump() for provider in req.providers]
    )
    if providers is None:
        raise HTTPException(
            status_code=422,
            detail="Each provider needs a base url, a model name, and at "
                   "least one api key.",
        )
    try:
        _save_user_providers(email, providers)
    except Exception as exc:
        logger.exception("Could not save BYOK providers")
        raise HTTPException(
            status_code=500, detail="Could not save your providers"
        ) from exc
    _invalidate_user_llm(email)
    return {
        "providers": providers,
        "active": True,
        "summary": _byok_summary(providers),
    }

@app.delete("/api/byok")
def clear_byok(request: Request):
    """Forget the saved providers; TAUT's own key runs everything again."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        _clear_user_providers(email)
    except Exception as exc:
        logger.exception("Could not clear BYOK providers")
        raise HTTPException(
            status_code=500, detail="Could not clear your providers"
        ) from exc
    _invalidate_user_llm(email)
    return {
        "providers": [],
        "active": False,
        "summary": _byok_summary([]),
    }

@app.get("/ping")
async def ping():
    return {"status": "ok"}


@app.get("/api/token_count")
def token_count(request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    response = (
        sup.table("taut_projects")
        .select("active_tokens")
        .eq("email", email)
        .execute()
    )
    token_total = sum(
        int(row.get("active_tokens") or 0)
        for row in response.data or []
        if isinstance(row, dict)
    )
    return {"token_count": token_total}


async def _chat_stream(req, email, client, byok=False):
    """The shared chat stream behind /chat: one system prompt, one tool
    loop, one saved history — whichever LLM client the caller resolved
    (TAUT's own or the user's saved BYOK pool) serves the completions.
    """
    chat_result = (
        sup.table("taut_chats")
        .select("chat_id, chat_name, role, content")
        .eq("chat_id", req.chat_id)
        .eq("email", email)
        .limit(1)
        .execute()
    )
    if not chat_result.data:
        raise HTTPException(status_code=404, detail="Chat not found")

    chat_row = chat_result.data[0]
    # The system prompt steers the model between the two modes: call the
    # web or file tools when it wants them, otherwise just answer
    # normally. It is injected fresh on every request and the persistence
    # filter below keeps it out of the saved chat history.
    messages = [
        {"role": "system", "content": CHAT_SYSTEM_PROMPT},
        *chat_messages_from_row(chat_row),
        {"role": "user", "content": req.user_prompt},
    ]

    async def stream_chat():
        parts = []
        try:
            # Give the chat the agent's web and file capability: the model
            # may call web_search / web_read / create_file / edit_file /
            # patch_file before it answers, over a small capped tool loop
            # (a plain chat must never spin forever).
            for _round in range(CHAT_WEB_TOOL_ROUNDS + 1):
                stream = await client.create_completion(
                    model=client.model,
                    messages=messages,
                    tools=CHAT_TOOLS,
                    tool_choice="auto",
                    reasoning_effort=req.effort,
                    stream=True,
                )
                round_content = []
                tool_calls_by_index = {}
                async for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if delta.content:
                        text = delta.content
                        parts.append(text)
                        round_content.append(text)
                        yield f"data: {json.dumps({'type': 'delta', 'text': text}, ensure_ascii=False)}\n\n"
                    for call_delta in delta.tool_calls or []:
                        call = tool_calls_by_index.setdefault(
                            call_delta.index,
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if call_delta.id:
                            call["id"] = call_delta.id
                        if call_delta.function and call_delta.function.name:
                            call["function"]["name"] += call_delta.function.name
                        if call_delta.function and call_delta.function.arguments:
                            call["function"]["arguments"] += call_delta.function.arguments

                tool_calls = [
                    call for _, call in sorted(tool_calls_by_index.items())
                ]
                messages.append({
                    "role": "assistant",
                    "content": "".join(round_content) or None,
                    **({"tool_calls": tool_calls} if tool_calls else {}),
                })
                if not tool_calls:
                    break

                for call in tool_calls:
                    name = call["function"]["name"]
                    yield f"data: {json.dumps({'type': 'status', 'text': chat_tool_status(name)}, ensure_ascii=False)}\n\n"
                    try:
                        arguments = json.loads(call["function"]["arguments"])
                        if not isinstance(arguments, dict):
                            raise ValueError("Tool arguments must be a JSON object")
                        result = await run_chat_tool(req.chat_id, name, arguments)
                    except Exception as exc:
                        result = {"error": str(exc) or "The tool failed"}
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps(result, ensure_ascii=False)[:8000],
                    })
                    if name in CHAT_FILE_TOOL_NAMES and not (
                        isinstance(result, dict) and "error" in result
                    ):
                        # Deliver the fresh file list so the frontend can
                        # offer downloads while the chat is still streaming.
                        yield f"data: {json.dumps({'type': 'files', 'files': chat_file_list(req.chat_id)}, ensure_ascii=False)}\n\n"

            response_text = "".join(parts)
            persisted = [
                {"role": message["role"], "content": message["content"]}
                for message in messages
                if message["role"] in {"user", "assistant"}
                and message.get("content")
            ]
            sup.table("taut_chats").update({
                "content": json.dumps(persisted, ensure_ascii=False),
            }).eq("chat_id", req.chat_id).eq("email", email).execute()
            yield f"data: {json.dumps({'type': 'complete'}, ensure_ascii=False)}\n\n"
        except asyncio.CancelledError:
            raise
        except APIError as exc:
            logger.exception("Chat response stream failed")
            message = "The response could not be completed. Please try again."
            if byok:
                # The user typed their own key / base url / model, so a
                # provider rejection is theirs to fix — tell them what the
                # provider actually said.
                message = (
                    "Your LLM provider rejected the request "
                    f"({' '.join(str(exc).split())[:300]}). "
                    "Check your api key, base url, and model."
                )
            yield f"data: {json.dumps({'type': 'error', 'message': message}, ensure_ascii=False)}\n\n"
        except Exception:
            logger.exception("Chat response stream failed")
            yield f"data: {json.dumps({'type': 'error', 'message': 'The response could not be completed. Please try again.'})}\n\n"

    return StreamingResponse(
        stream_chat(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/chat")
async def get_response(req: ChatRequest, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not req.user_prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    # Saved BYOK providers run the chat on the user's own load-balanced
    # pool; without them TAUT's own configured key does.
    client, _manager = _user_llm_lane(email)
    return await _chat_stream(req, email, client, byok=client is not llm)

@app.post("/api/create_chat")
def create_chat(req: CreateCHAT, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")

    response = sup.table("taut_chats").insert({
        "chat_id": req.id,
        "chat_name": "New Chat",
        "role": "user",
        "content": "",
        "email": email,
    }).execute()
    return {"Status" : response}
@app.get("/api/load_chats")
def load_chats(request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")

    response = (
        sup.table("taut_chats")
        .select("chat_id", "chat_name")
        .eq("email", email)
        .execute()
    )
    chat_data=[]
    seen = set()
    for row in response.data:
        cid = row["chat_id"]
        if cid not in seen:
            seen.add(cid)
            chat_data.append(
                {
                    "chat_id" : cid,
                    "chat_name" : row["chat_name"] or "New Chat"
                }
            )
    return {"chat_data" :chat_data}
@app.get("/api/get_chat/{chat_id}")
def get_chat(chat_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")

    response = (
        sup.table("taut_chats")
        .select("role, content")
        .eq("chat_id", chat_id)
        .eq("email", email)
        .limit(1)
        .execute()
    )
    if not response.data:
        raise HTTPException(status_code=404, detail="Chat not found")
    return {"messages": chat_messages_from_row(response.data[0])}

@app.get("/chat/{chat_id}")
async def chat_page(chat_id: str, request: Request):
    if not request.session.get("email"):
        return FileResponse(FRONTEND_DIR / "auth.html")
    return FileResponse(FRONTEND_DIR / "index.html")


def _chat_owned_by(chat_id: str, email: str) -> bool:
    result = (
        sup.table("taut_chats")
        .select("chat_id")
        .eq("chat_id", chat_id)
        .eq("email", email)
        .limit(1)
        .execute()
    )
    return bool(result.data)


@app.get("/api/chat/{chat_id}/files")
def list_chat_files(chat_id: str, request: Request):
    """List the files the chat model built in temporary memory."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not _chat_owned_by(chat_id, email):
        raise HTTPException(status_code=404, detail="Chat not found")
    return {"files": chat_file_list(chat_id)}


@app.get("/api/chat/{chat_id}/file/{file_path:path}")
def download_chat_file(chat_id: str, file_path: str, request: Request):
    """Deliver one file the chat model built."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not _chat_owned_by(chat_id, email):
        raise HTTPException(status_code=404, detail="Chat not found")
    try:
        normalized = _chat_file_path(file_path)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="File not found") from exc
    content = (_CHAT_FILES.get(chat_id) or {}).get(normalized)
    if content is None:
        raise HTTPException(status_code=404, detail="File not found")
    return Response(
        content,
        media_type=mimetypes.guess_type(normalized)[0] or "text/plain",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{normalized.rsplit("/", 1)[-1]}"'
            ),
        },
    )


@app.get("/api/chat/{chat_id}/files.zip")
def download_chat_files_zip(chat_id: str, request: Request):
    """Deliver every file the chat model built as one ZIP."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not _chat_owned_by(chat_id, email):
        raise HTTPException(status_code=404, detail="Chat not found")
    files = _CHAT_FILES.get(chat_id) or {}
    if not files:
        raise HTTPException(status_code=404, detail="No files in this chat yet")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, content in files.items():
            archive.writestr(path, content)
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", chat_id).strip("-") or "chat"
    return Response(
        buffer.getvalue(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_name}-files.zip"',
        },
    )

@app.get("/agent/{agent_id}")
async def agent_page(agent_id: str, request: Request):
    if not request.session.get("email"):
        return FileResponse(FRONTEND_DIR / "auth.html")
    return FileResponse(FRONTEND_DIR / "index.html")

@app.get("/api/agents/{agent_id}/state")
async def get_agent_state(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.get_state(agent_id, email)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

async def _start_agent_run(manager, agent_id, email, user_prompt, effort, plugins):
    """The shared body of the background agent-run endpoints."""
    manager._get_project(agent_id, email)

    # If an agent run is already active, do not start a duplicate.
    if manager._is_agent_running(agent_id):
        return {"status": "running", "agent_id": agent_id}

    # Persist the plugin selection sent with the run request so the MCP
    # server registers the plugin tools (for example web_search / web_read).
    if plugins is not None:
        await manager.save_plugins(agent_id, email, plugins)

    # Create an event queue so the /events endpoint can stream live updates.
    event_queue: asyncio.Queue = asyncio.Queue()
    _agent_event_queues[agent_id] = event_queue

    async def on_event(event: dict):
        try:
            await event_queue.put(event)
        except Exception:
            pass

    # Start the agent as a background task. It is NOT cancelled when the
    # HTTP request / SSE connection ends, so closing the browser tab does
    # not stop the agent. It keeps running until the task is complete.
    task = asyncio.create_task(
        manager.run_prompt(
            agent_id,
            email,
            user_prompt,
            effort,
            on_event=on_event,
        )
    )
    _agent_background_tasks[agent_id] = task

    def _cleanup(_t: asyncio.Task):
        _agent_background_tasks.pop(agent_id, None)
        _agent_event_queues.pop(agent_id, None)

    task.add_done_callback(_cleanup)

    return {"status": "started", "agent_id": agent_id}


@app.post("/agent/{agent_id}")
async def send_agent_message(agent_id: str, req: AgentRequest, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not req.user_prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    # Saved BYOK providers run the agent on the user's own
    # load-balanced pool; without them TAUT's own key does.
    _client, manager = _user_llm_lane(email)
    return await _start_agent_run(
        manager,
        agent_id,
        email,
        req.user_prompt,
        req.effort,
        req.plugins,
    )


@app.get("/api/agents/{agent_id}/events")
async def agent_events(agent_id: str, request: Request, from_event: int = 0):
    """Server-sent events for an agent run.

    Replays stored events from `from_event`, then tails live events from the
    background run queue. Closing the tab does not stop the agent; reopen the
    tab and reconnect to this endpoint to resume receiving updates.
    """
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")

    agent_manager._get_project(agent_id, email)

    async def stream_events():
        project = agent_manager._get_project(agent_id, email)
        responses = agent_manager._load_responses(project)
        stored_events = responses.get("events") or []
        if not isinstance(stored_events, list):
            stored_events = []
        # Snapshot the stored length now: the manager appends to this list
        # while the stream runs, so len(stored_events) at flush time would
        # already include events the queue delivered live (and would skip
        # them a second time, dropping the tail of the run).
        stored_count = len(stored_events)

        # Replay any stored events the client missed while disconnected.
        # Stored events wrap fields under "payload"; unwrap them to match
        # the live event format the frontend expects.
        for i in range(from_event, len(stored_events)):
            stored = stored_events[i]
            if not isinstance(stored, dict):
                continue
            payload = stored.get("payload", {}) or {}
            live_event = {"type": stored.get("type", ""), **payload}
            yield f"data: {json.dumps(live_event, ensure_ascii=False)}\n\n"

        # Tail live events while the agent is still running. Events are
        # persisted before they are queued, so any queue backlog was already
        # replayed above (or covered by the final flush below); drain it so a
        # mid-run reconnect does not re-deliver old events.
        queue = _agent_event_queues.get(agent_id)
        tailed = 0
        if queue and agent_manager._is_agent_running(agent_id):
            while True:
                try:
                    drained = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                _ = drained
            while agent_manager._is_agent_running(agent_id):
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                    tailed += 1
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                except asyncio.TimeoutError:
                    yield f"data: {json.dumps({'type': 'heartbeat'})}\n\n"

        # Final flush of events stored after tailing stopped. Skip the
        # events already delivered live from the queue (stored snapshot
        # length + tailed count) so they are not sent twice within one
        # connection.
        project = agent_manager._get_project(agent_id, email)
        responses = agent_manager._load_responses(project)
        final_events = responses.get("events") or []
        if not isinstance(final_events, list):
            final_events = []
        for i in range(stored_count + tailed, len(final_events)):
            stored = final_events[i]
            if not isinstance(stored, dict):
                continue
            payload = stored.get("payload", {}) or {}
            live_event = {"type": stored.get("type", ""), **payload}
            yield f"data: {json.dumps(live_event, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        stream_events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


async def _plan_agent_flow(manager, agent_id, email, req):
    manager._get_project(agent_id, email)
    # Sync the plugin selection sent with the request before the run starts.
    if req.plugins is not None:
        await manager.save_plugins(agent_id, email, req.plugins)
    return agent_event_stream(
        lambda emit: manager.create_plan(
            agent_id,
            email,
            req.user_prompt,
            req.effort,
            on_event=emit,
        )
    )


@app.post("/api/agents/{agent_id}/plan")
async def plan_agent(agent_id: str, req: AgentRequest, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not req.user_prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    _client, manager = _user_llm_lane(email)
    return await _plan_agent_flow(manager, agent_id, email, req)


async def _run_agent_task_flow(manager, agent_id, task_id, email, req):
    manager._get_project(agent_id, email)
    # Sync the plugin selection sent with the request before the task runs.
    if req.plugins is not None:
        await manager.save_plugins(agent_id, email, req.plugins)
    return agent_event_stream(
        lambda emit: manager.run_task(
            agent_id,
            email,
            task_id,
            req.effort,
            on_event=emit,
        )
    )


@app.post("/api/agents/{agent_id}/tasks/{task_id}/run")
async def run_agent_task(
    agent_id: str,
    task_id: str,
    req: AgentTaskRunRequest,
    request: Request,
):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    _client, manager = _user_llm_lane(email)
    return await _run_agent_task_flow(manager, agent_id, task_id, email, req)

@app.post("/api/agents/{agent_id}/stop")
async def stop_agent(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return await agent_manager.stop_run(agent_id, email)

@app.post("/api/agents/{agent_id}/files/selection")
async def save_agent_file_selection(
    agent_id: str,
    req: AgentFileSelectionRequest,
    request: Request,
):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.save_file_selection(
            agent_id,
            email,
            req.selected_files,
        )
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.post("/api/agents/{agent_id}/checkpoint")
async def checkpoint_agent_workspace(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.create_checkpoint(agent_id, email)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.get("/api/agents/{agent_id}/files/{path:path}")
async def get_agent_saved_file(agent_id: str, path: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        content = await agent_manager.read_saved_file(agent_id, email, path)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return Response(
        content=content,
        media_type=mimetypes.guess_type(path)[0] or "application/octet-stream",
    )

@app.get("/api/agents/{agent_id}/checkpoints/{checkpoint_id}/files/{path:path}")
async def get_agent_checkpoint_file(
    agent_id: str,
    checkpoint_id: str,
    path: str,
    request: Request,
):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        content = await agent_manager.read_checkpoint_file(
            agent_id,
            email,
            checkpoint_id,
            path,
        )
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return Response(
        content=content,
        media_type=mimetypes.guess_type(path)[0] or "application/octet-stream",
    )

@app.get("/api/agents/{agent_id}/files.zip")
async def download_agent_workspace_zip(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        archive, filename = await agent_manager.download_workspace_zip(agent_id, email)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return Response(
        content=archive,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Length": str(len(archive)),
        },
    )

@app.post("/api/agents/{agent_id}/preview/auto")
async def ensure_agent_preview(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.ensure_preview(agent_id, email)
    except PreviewUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.delete("/api/agents/{agent_id}/preview")
async def stop_agent_preview(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.stop_preview(agent_id, email)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.post("/api/agents/{agent_id}/preview/activity")
async def agent_preview_activity(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.preview_activity(agent_id, email)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.get("/preview/{agent_id}", include_in_schema=False)
async def open_agent_preview(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    destination = agent_manager.get_preview_redirect_url(agent_id, email)
    return RedirectResponse(
        destination,
        status_code=307,
        headers={"Cache-Control": "no-store"},
    )

@app.get("/api/github")
async def github_login():
    return RedirectResponse(
        "https://github.com/login/oauth/authorize"
        "?client_id={}".format(CLIENT_ID)
        + "&scope=user%3Aemail+repo"
    )


@app.get("/api/callback")
async def github_callback(code: str, request: Request):
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(20.0, connect=10.0)
        ) as client:
            token_res = await client.post(
                "https://github.com/login/oauth/access_token",
                headers={"Accept": "application/json"},
                data={
                    "client_id": CLIENT_ID,
                    "client_secret": CLIENT_SECRET,
                    "code": code,
                },
            )
            token_data = token_res.json()
            access_token = token_data.get("access_token")
            if not access_token:
                raise HTTPException(status_code=400, detail=token_data)

            gh_headers = {
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/vnd.github+json",
            }

            user_res = await client.get(
                "https://api.github.com/user",
                headers=gh_headers,
            )
            github_user = user_res.json()
            email = github_user.get("email")

            if not email:
                emails_res = await client.get(
                    "https://api.github.com/user/emails",
                    headers=gh_headers,
                )
                if not emails_res.is_success:
                    raise HTTPException(
                        status_code=502,
                        detail="GitHub email lookup failed; reauthorize with the user:email scope.",
                    )
                emails = emails_res.json()
                if not isinstance(emails, list):
                    raise HTTPException(
                        status_code=502,
                        detail="GitHub returned an unexpected email response.",
                    )
                email_entries = [entry for entry in emails if isinstance(entry, dict)]
                primary = next(
                    (
                        e["email"]
                        for e in email_entries
                        if e.get("primary") and e.get("verified") and e.get("email")
                    ),
                    None,
                )
                email = primary or next(
                    (e["email"] for e in email_entries if e.get("email")),
                    None,
                )
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="GitHub request timed out. Check your internet connection and try again.",
        ) from exc

    if not email:
        raise HTTPException(status_code=400, detail="No verified GitHub email found")

    request.session["email"] = email
    request.session["user"] = github_user.get("login")
    request.session["github_token"] = access_token

    return RedirectResponse("/")

@app.get("/api/plugins")
def list_plugins():
    return {"plugins": github_app.plugin_catalog()}

@app.get("/api/github/app/repositories")
async def github_app_repositories(request: Request):
    """Repositories the signed-in user can reach through the GitHub App.

    A GitHub App user access token only reaches repositories where the App
    is installed (the OAuth 'repo' scope does not apply to GitHub Apps), so
    the GitHub plugin panel offers this list after sign-in instead of a
    blind owner/name guess. ``needs_install`` tells the UI to point the user
    at ``install_url`` (the install page runs install plus user
    authorization in one pass when "Request user authorization during
    installation" is enabled on the App), so a brand-new user self-serves
    without any manual setup.
    """
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    token = await session_github_token(request)
    if not token:
        return {
            "signed_in": False,
            "needs_install": True,
            "repositories": [],
            "listing_available": False,
            "install_url": github_app.app_install_url(),
        }
    try:
        repositories, app_slug = await github_app.list_accessible_repositories(token)
    except github_app.GithubAppError:
        # Classic OAuth tokens cannot list installations; the manual form
        # with a personal access token still works for those sessions.
        return {
            "signed_in": True,
            "needs_install": False,
            "repositories": [],
            "listing_available": False,
            "install_url": github_app.app_install_url(),
        }
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="GitHub request timed out. Check your internet connection and try again.",
        ) from exc
    return {
        "signed_in": True,
        "needs_install": not repositories,
        "repositories": repositories,
        "listing_available": True,
        "install_url": github_app.app_install_url(
            app_slug or github_app.github_app_slug()
        ),
    }


@app.get("/api/agents/{agent_id}/plugins")
async def get_agent_plugins(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.get_plugins(agent_id, email)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/agents/{agent_id}/plugins/{plugin_id}")
async def toggle_agent_plugin(
    agent_id: str,
    plugin_id: str,
    req: AgentPluginToggleRequest,
    request: Request,
):
    """Enable or disable one catalog plugin for this agent.

    Any plugin advertised by ``plugin_catalog()`` toggles through this one
    generic endpoint, so adding a plugin to the catalog is the only change a
    new plugin needs — no per-plugin routes or frontend handlers.
    """
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if plugin_id not in github_app.catalog_plugin_ids():
        raise HTTPException(
            status_code=404,
            detail=f"Unknown plugin: {plugin_id}",
        )
    try:
        current = await agent_manager.get_plugins(agent_id, email)
        plugins = set(current.get("plugins", []))
        if req.enabled:
            plugins.add(plugin_id)
        else:
            plugins.discard(plugin_id)
        return await agent_manager.save_plugins(agent_id, email, sorted(plugins))
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.post("/api/agents/{agent_id}/plugins")
async def save_agent_plugins(
    agent_id: str,
    req: AgentPluginsRequest,
    request: Request,
):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.save_plugins(agent_id, email, req.plugins)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


class WorkspacePruneRequest(BaseModel):
    max_workspaces: int | None = None


@app.get("/api/workspaces")
async def list_local_workspaces(request: Request):
    """Health view of this user's local workspace cache on the server."""
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return agent_manager.list_local_workspaces(email)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/workspaces/prune")
async def prune_local_workspaces(
    request: Request,
    req: WorkspacePruneRequest | None = None,
):
    """Drop this user's least-recently-used local workspaces.

    Local workspaces are a cache of the Supabase checkpoints: eviction
    removes only the on-disk copy, and any evicted agent's workspace is
    restored from its checkpoint on the next run. Keeps the newest
    ``max_workspaces`` (the instance-wide default when omitted, everything
    unused when 0); workspaces of running agents and live previews are
    never evicted.
    """
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    max_workspaces = req.max_workspaces if req is not None else None
    try:
        return agent_manager.prune_local_workspaces(email, max_workspaces)
    except (AgentWorkflowError, WorkspaceStorageError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


def _github_app_request_redirect_uri(request: Request) -> str:
    """GitHub App redirect URI for the origin of this HTTP request.

    GitHub matches the redirect_uri against the callback URLs registered on
    the App, so it must follow the origin the user is actually visiting:
    local development signs in from http://localhost:8000 while production
    signs in from https://taut.twss.shop. An explicit
    github_app_redirect_uri environment override still wins.
    """

    configured = github_app.github_app_redirect_uri_config()
    if configured:
        return configured
    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    scheme = forwarded_proto.split(",")[0].strip() or request.url.scheme
    host = request.headers.get("host") or request.url.netloc
    return f"{scheme}://{host}/github/app/callback"


@app.get("/github/app/authorize")
async def github_app_authorize(
    request: Request, agent: str | None = None, retry: bool = False
):
    state = github_app.generate_state(retry)
    redirect_uri = _github_app_request_redirect_uri(request)
    request.session["github_app_state"] = state
    request.session["github_app_redirect_uri"] = redirect_uri
    if agent and re.fullmatch(github_app.AGENT_ID_PATTERN, agent):
        request.session["github_app_return"] = f"/agent/{agent}"
    else:
        request.session.pop("github_app_return", None)
    return RedirectResponse(github_app.authorize_url(state, redirect_uri))


def _github_app_agent_from_return(return_url: object) -> str | None:
    """Agent id from a stored '/agent/{id}' return path, if any."""
    if not isinstance(return_url, str):
        return None
    match = re.fullmatch(r"/agent/([A-Za-z0-9_-]{1,128})", return_url)
    return match.group(1) if match else None


def _github_app_start_authorize(
    request: Request, retry: bool = False
) -> RedirectResponse:
    """Restart the state-based user-token sign-in, keeping the return page.

    retry=True is used to self-heal a state mismatch (lost session cookie):
    it makes the authorize route mint a retry state so the next mismatch
    stops instead of bouncing the user through GitHub forever.
    """
    agent = _github_app_agent_from_return(
        request.session.get("github_app_return")
    )
    if not agent:
        request.session.pop("github_app_return", None)
    params = []
    if agent:
        params.append(f"agent={agent}")
    if retry:
        params.append("retry=1")
    suffix = "?" + "&".join(params) if params else ""
    return RedirectResponse("/github/app/authorize" + suffix)


def _github_app_sign_in_error() -> HTMLResponse:
    """Browser page for a sign-in that cannot be verified even on retry."""
    return HTMLResponse(
        """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GitHub sign-in could not be verified</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; margin: 0;
         display: flex; min-height: 100vh; align-items: center;
         justify-content: center; background: #f6f8fa; color: #1f2328; }
  .card { background: #fff; border: 1px solid #d0d7de; border-radius: 12px;
          padding: 32px 40px; max-width: 480px; margin: 16px; }
  h1 { font-size: 20px; margin: 0 0 12px; }
  p { line-height: 1.6; margin: 0 0 12px; }
  a.button { display: inline-block; background: #1f2328; color: #fff;
             padding: 10px 20px; border-radius: 8px; text-decoration: none;
             font-weight: 600; }
  code { background: #f6f8fa; padding: 1px 6px; border-radius: 4px; }
</style>
</head>
<body>
<div class="card">
  <h1>GitHub sign-in could not be verified</h1>
  <p>The sign-in session could not be matched when GitHub redirected
     back to the app. This almost always means cookies for this site
     were blocked or dropped while you were on github.com.</p>
  <p>Allow cookies for this site (also in private or incognito windows)
     and start the sign-in again. Developers: a server reachable over
     plain <code>http://localhost</code> must not set
     <code>SESSION_COOKIE_SECURE=true</code>, or every session cookie is
     silently dropped.</p>
  <a class="button" href="/github/app/authorize">Start the sign-in again</a>
</div>
</body>
</html>""",
        status_code=400,
    )


def _github_app_sign_in(
    request: Request,
    token_data: dict,
    identity: dict,
    installation_id: str | None,
) -> RedirectResponse:
    """Store the GitHub App session and return the user to their agent."""
    request.session["email"] = identity["email"]
    request.session["user"] = identity["login"]
    for field, value in github_app.token_session_fields(token_data).items():
        request.session[field] = value
    request.session["github_auth"] = "github_app"
    if installation_id:
        request.session["github_installation_id"] = installation_id
    destination = request.session.pop("github_app_return", None) or "/"
    return RedirectResponse(destination)


@app.get("/github/app/callback")
async def github_app_callback(
    request: Request,
    code: str = "",
    state: str = "",
    installation_id: str | None = None,
    setup_action: str | None = None,
):
    expected_state = request.session.pop("github_app_state", None)
    if not code and not installation_id:
        raise HTTPException(
            status_code=400,
            detail="GitHub App sign-in was missing the authorization code",
        )
    if not expected_state or expected_state != state:
        # GitHub redirects here right after the App is installed or updated.
        # That redirect starts on github.com, so it carries no OAuth state of
        # ours; with "Request user authorization during installation"
        # enabled on the App it also carries a one-time code, so a brand-new
        # user is signed in in the same pass instead of authorizing twice.
        if installation_id and setup_action:
            request.session["github_installation_id"] = installation_id
            if (
                request.session.get("github_auth") == "github_app"
                and request.session.get("github_token")
            ):
                # Already signed in through the App: the fresh installation
                # just widens repository access, so go straight back in.
                destination = (
                    request.session.pop("github_app_return", None) or "/"
                )
                return RedirectResponse(destination)
            if code:
                # Exchange the install-time code now. If that fails (for
                # example when the derived redirect URI misses the
                # registered callback URL), fall back to the state-based
                # flow rather than failing the whole onboarding.
                try:
                    token_data = await github_app.exchange_code(
                        code, _github_app_request_redirect_uri(request)
                    )
                    identity = await github_app.fetch_user_identity(
                        token_data["access_token"]
                    )
                except (github_app.GithubAppError, httpx.TimeoutException):
                    return _github_app_start_authorize(request)
                return _github_app_sign_in(
                    request, token_data, identity, installation_id
                )
            return _github_app_start_authorize(request)
        if not state:
            # A stateless code or bare installation id comes from a flow
            # GitHub itself started (install-time user authorization: the
            # account already had the App installed but had not authorized
            # it, so GitHub's interstitial redirects with a code only, and
            # a configuration redirect can arrive without setup_action).
            # Never exchange such a code: restart our own state-based
            # sign-in instead. GitHub sends an already-authorized user
            # straight back with a fresh code plus state, so this completes
            # with one invisible bounce and no login-CSRF surface.
            if installation_id:
                request.session["github_installation_id"] = installation_id
            return _github_app_start_authorize(request)
        if github_app.is_retry_state(state):
            # We already restarted once and the session cookie still did not
            # round-trip through github.com. Stop instead of looping and tell
            # the user what to fix in plain HTML, not raw JSON.
            return _github_app_sign_in_error()
        # The state exists but the session does not know it (dropped cookie,
        # server restart, or a second authorize tab overwrote it). Restart
        # the sign-in once: GitHub sends an already-authorized user straight
        # back, so this usually completes silently.
        return _github_app_start_authorize(request, retry=True)
    redirect_uri = request.session.pop(
        "github_app_redirect_uri", None
    ) or _github_app_request_redirect_uri(request)
    try:
        token_data = await github_app.exchange_code(code, redirect_uri)
        identity = await github_app.fetch_user_identity(token_data["access_token"])
    except github_app.GithubAppError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except httpx.TimeoutException as exc:
        raise HTTPException(
            status_code=504,
            detail="GitHub request timed out. Check your internet connection and try again.",
        ) from exc

    return _github_app_sign_in(request, token_data, identity, installation_id)


async def session_github_token(request: Request) -> str | None:
    """Session GitHub token, refreshed through the GitHub App when expired."""

    token = request.session.get("github_token")
    if not token or not github_app.token_expired(
        request.session.get("github_token_expires_at")
    ):
        return token
    refresh_token = request.session.get("github_refresh_token")
    if not refresh_token:
        return token
    try:
        token_data = await github_app.refresh_access_token(refresh_token)
    except (github_app.GithubAppError, httpx.TimeoutException):
        return token
    for field, value in github_app.token_session_fields(token_data).items():
        request.session[field] = value
    return token_data["access_token"]

@app.get("/api/me")
def get_username(request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return {
        "email": email,
        "user": request.session.get("user"),
    }
async def _create_chat_name_flow(chat_id, email, user_prompt, client):
    chat_result = (
        sup.table("taut_chats")
        .select("chat_name")
        .eq("chat_id", chat_id)
        .eq("email", email)
        .limit(1)
        .execute()
    )
    if not chat_result.data:
        raise HTTPException(status_code=404, detail="Chat not found")

    chat_name = chat_result.data[0].get("chat_name") or "New Chat"
    if chat_name.strip().casefold() != "new chat":
        return {"chat_name": chat_name}

    new_name = (await client.helper_llm(user_prompt)).strip()
    if not new_name:
        raise HTTPException(status_code=502, detail="Could not generate a chat name")

    update_result = (
        sup.table("taut_chats")
        .update({"chat_name": new_name})
        .eq("chat_id", chat_id)
        .eq("email", email)
        .select("chat_name")
        .execute()
    )
    if not update_result.data:
        raise HTTPException(status_code=500, detail="Could not save the chat name")
    return {"chat_name": update_result.data[0]["chat_name"]}


@app.post("/api/create_chat_name/{chat_id}")
async def create_chat_name(
    chat_id: str,
    req: ChatTitleRequest,
    request: Request,
):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not req.user_prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    client, _manager = _user_llm_lane(email)
    return await _create_chat_name_flow(chat_id, email, req.user_prompt, client)


@app.post("/api/create_agent/{agent_id}")
def create_agent(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")

    response = sup.table("taut_projects").insert(
        {
            "id": agent_id,
            "title": "New Agent",
            "email": email,
        }
    ).select("id", "title").execute()
    if not response.data:
        raise HTTPException(status_code=500, detail="Could not create agent")

    created_agent = response.data[0]
    return {
        "agent_id": created_agent["id"],
        "agent_name": created_agent["title"],
    }

async def _create_agent_name_flow(agent_id, email, user_prompt, client):
    agent_result = (
        sup.table("taut_projects")
        .select("title")
        .eq("id", agent_id)
        .eq("email", email)
        .limit(1)
        .execute()
    )
    if not agent_result.data:
        raise HTTPException(status_code=404, detail="Agent not found")

    title = agent_result.data[0].get("title") or "New Agent"
    if title.strip().casefold() != "new agent":
        return {"agent_name": title}

    new_title = (await client.helper_llm(user_prompt)).strip()
    if not new_title:
        raise HTTPException(status_code=502, detail="Could not generate an agent name")
    update_result = (
        sup.table("taut_projects")
        .update({"title": new_title})
        .eq("id", agent_id)
        .eq("email", email)
        .select("title")
        .execute()
    )
    if not update_result.data:
        raise HTTPException(status_code=500, detail="Could not save the agent name")
    return {"agent_name": update_result.data[0]["title"]}


@app.post("/api/create_agent_name/{agent_id}")
async def create_agent_name(
    agent_id: str,
    req: ChatTitleRequest,
    request: Request,
):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not req.user_prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")

    client, _manager = _user_llm_lane(email)
    return await _create_agent_name_flow(agent_id, email, req.user_prompt, client)

@app.get("/api/load_agents")
def load_agents(request: Request):
    if not request.session.get("email"):
        raise HTTPException(status_code=401, detail="Not authenticated")

    response = (
        sup.table("taut_projects")
        .select("id, title")
        .eq("email", request.session["email"])
        .execute()
    )
    agent_data = []
    seen = set()
    for row in response.data or []:
        agent_id = row.get("id")
        if agent_id and agent_id not in seen:
            seen.add(agent_id)
            agent_data.append({
                "agent_id": agent_id,
                "agent_name": row.get("title") or "Agent",
            })
    return {"agent_data": agent_data}

@app.get("/api/agent_name")
def get_agent_name(request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    # The model label above the chat and agent text areas: the user's
    # saved BYOK models (with the load-balanced key count), otherwise
    # TAUT's own configured model.
    client = _user_llm(email)
    if client is not None:
        label = (
            f"{client.model_label} "
            f"(yours, {client.key_count} keys load balanced)"
        )
    else:
        label = llm.model or "unknown"
    return {"agent_name": label}

@app.get("/api/agents/{agent_id}/github")
async def get_agent_github(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.github_status(agent_id, email)
    except AgentWorkflowError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.post("/api/agents/{agent_id}/github/connect")
async def connect_agent_github(agent_id: str, req: AgentGithubConnectRequest, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    token = req.token or await session_github_token(request)
    if not token:
        raise HTTPException(
            status_code=400,
            detail="No GitHub token is available; sign in again to grant repo "
            "access, or paste a personal access token with repo scope",
        )
    if not req.token:
        # GitHub App session token: the App must be installed on the target
        # repository for the token to reach it at all. Check the accessible
        # list first so the failure message tells the user what to do.
        try:
            repositories, _slug = await github_app.list_accessible_repositories(token)
        except (github_app.GithubAppError, httpx.TimeoutException):
            repositories = None
        if repositories is not None:
            names = {repo["full_name"].casefold() for repo in repositories}
            if req.repo.strip().strip("/").casefold() not in names:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "The EntropyApp-agent GitHub App is not installed on "
                        f"{req.repo.strip().strip('/')}; open the install page "
                        "for the GitHub App, install it on that repository, and "
                        "refresh the repository list — or paste a personal "
                        "access token with repo scope below"
                    ),
                )
    try:
        return await agent_manager.connect_github(
            agent_id,
            email,
            req.repo,
            token,
            req.branch,
        )
    except AgentWorkflowError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.post("/api/agents/{agent_id}/github/disconnect")
async def disconnect_agent_github(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.disconnect_github(agent_id, email)
    except AgentWorkflowError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.post("/api/agents/{agent_id}/github/pull")
async def pull_agent_github(agent_id: str, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    try:
        return await agent_manager.github_pull(agent_id, email)
    except AgentWorkflowError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

@app.post("/api/agents/{agent_id}/github/push")
async def push_agent_github(agent_id: str, req: AgentGithubPushRequest, request: Request):
    email = request.session.get("email")
    if not email:
        raise HTTPException(status_code=401, detail="Not authenticated")
    if not req.commit_message.strip():
        raise HTTPException(status_code=400, detail="Commit message cannot be empty")
    try:
        return await agent_manager.github_push(
            agent_id,
            email,
            req.commit_message,
        )
    except AgentWorkflowError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
