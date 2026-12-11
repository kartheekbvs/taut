import json
import os


def _configured_context_window() -> int:
    value = os.getenv("TAUT_AGENT_CONTEXT_WINDOW_TOKENS", "48000")
    try:
        token_budget = int(value)
    except ValueError as exc:
        raise RuntimeError(
            "TAUT_AGENT_CONTEXT_WINDOW_TOKENS must be an integer"
        ) from exc
    if not 4096 <= token_budget <= 128000:
        raise RuntimeError(
            "TAUT_AGENT_CONTEXT_WINDOW_TOKENS must be between 4096 and 128000"
        )
    return token_budget


AGENT_CONTEXT_WINDOW_TOKENS = _configured_context_window()
MAX_TOOL_OUTPUT_CHARS = 10000


PREVIEW_RUNTIME_GUIDANCE = (
    "Preview runtime: After implementation, the backend detects a project start "
    "command and launches it from the agent workspace. In hosted deployments the "
    "workspace is copied into /workspace in a Vercel Sandbox; locally the project "
    "runs from its workspace directory. The launcher provides PORT and HOST, sets "
    "HOST to 0.0.0.0, substitutes {port} and {host} in detected commands, exposes "
    "the selected port, and serves the app through a sandbox preview URL. The UI "
    "opens that URL in an iframe via /preview/{agent_id}; the app is served at the "
    "preview origin's root. Do not hard-code localhost or a fixed port. Configure "
    "the dev/start server to bind to 0.0.0.0 and honor PORT. Use root-relative or "
    "relative asset paths that work from the preview origin, and configure SPA "
    "history fallback when client-side routes need it. Keep app routes and assets "
    "inside the project; do not add a separate preview proxy or attempt to launch "
    "the preview yourself. When diagnosing missing preview content, check the "
    "detected command, working directory, bind host, port, root route, asset paths, "
    "and SPA fallback."
)


def estimate_tokens(value) -> int:
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return max(1, (len(value.encode("utf-8")) + 3) // 4)


def truncate_text(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value

    marker = f"\n...[content truncated to {max_chars} characters]...\n"
    available = max(0, max_chars - len(marker))
    head_length = available * 3 // 4
    tail_length = available - head_length
    tail = value[-tail_length:] if tail_length else ""
    return value[:head_length] + marker + tail


def build_execution_context(
    user_prompt: str,
    task: dict,
    conversation_history: list[dict],
    previous_outputs: list[dict],
    plan_state: list[dict] | None = None,
) -> str:
    history = [
        {
            "role": message.get("role"),
            "content": truncate_text(str(message.get("content", "")), 1800),
        }
        for message in conversation_history[-8:]
    ]
    outputs = [
        {
            "title": item.get("title", "Completed task"),
            "output": truncate_text(str(item.get("output", "")), 1200),
        }
        for item in previous_outputs
    ]
    outputs_text = truncate_text(
        json.dumps(outputs, ensure_ascii=False),
        24000,
    )
    saved_tasks = [
        {
            "title": truncate_text(str(item.get("title", "")), 300),
            "status": item.get("status", "unknown"),
            **(
                {"error": truncate_text(str(item["error"]), 500)}
                if item.get("error")
                else {}
            ),
        }
        for item in (plan_state or [])
    ]
    saved_requests = list(dict.fromkeys(
        str(item["source_prompt"])
        for item in (plan_state or [])
        if item.get("source_prompt")
    ))[-6:]
    plan_text = truncate_text(
        json.dumps({
            "original_requests": [
                truncate_text(request, 1600)
                for request in saved_requests
            ],
            "tasks": saved_tasks,
        }, ensure_ascii=False),
        12000,
    ) or "[]"
    return (
        f"Overall user request:\n{truncate_text(user_prompt, 20000)}\n\n"
        f"Assigned task: {truncate_text(str(task['title']), 1000)}\n"
        f"Instructions: {truncate_text(str(task['instructions']), 14000)}\n\n"
        "Persistent agent memory (saved plan and task status; do not repeat "
        "completed tasks):\n"
        f"{plan_text}\n\n"
        "Recent conversation context (older entries may be omitted):\n"
        f"{json.dumps(history, ensure_ascii=False)}\n\n"
        f"Outputs from completed tasks:\n{outputs_text}"
        f"\n\n{PREVIEW_RUNTIME_GUIDANCE}"
    )


def fit_messages_to_budget(
    messages: list[dict],
    tools: list[dict],
    token_budget: int = AGENT_CONTEXT_WINDOW_TOKENS,
) -> tuple[int, bool]:
    def estimate():
        return estimate_tokens({"messages": messages, "tools": tools})

    trimmed = False
    while estimate() > token_budget:
        round_start = next(
            (
                index
                for index in range(2, len(messages))
                if messages[index].get("role") == "assistant"
                and messages[index].get("tool_calls")
            ),
            None,
        )
        if round_start is None:
            break
        round_end = next(
            (
                index
                for index in range(round_start + 1, len(messages))
                if messages[index].get("role") != "tool"
            ),
            len(messages),
        )
        del messages[round_start:round_end]
        trimmed = True

    if trimmed:
        note = (
            "\n\nContext note: older tool-call details were omitted to stay within "
            "the context budget. Re-read files or search the workspace if needed."
        )
        messages[1]["content"] += note

    used_tokens = estimate()
    while used_tokens > token_budget and len(messages[1]["content"]) > 512:
        excess_chars = (used_tokens - token_budget) * 4
        current = messages[1]["content"]
        new_limit = max(512, len(current) - max(excess_chars, 256))
        if new_limit >= len(current):
            break
        messages[1]["content"] = truncate_text(current, new_limit)
        trimmed = True
        used_tokens = estimate()

    if used_tokens > token_budget:
        raise ValueError(
            "The configured agent context window is too small for the task and tool definitions"
        )
    return used_tokens, trimmed
