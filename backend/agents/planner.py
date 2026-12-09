import json
from uuid import uuid4

from agents.context import (
    AGENT_CONTEXT_WINDOW_TOKENS,
    PREVIEW_RUNTIME_GUIDANCE,
    fit_messages_to_budget,
    truncate_text,
)

class AgentPlanningError(RuntimeError):
    pass


class AgentPlanner:
    def __init__(self, llm):
        self.llm = llm

    async def create_plan(
        self,
        user_prompt: str,
        workspace_files: list[str],
        conversation_history: list[dict],
        effort: str,
        on_context=None,
        on_retry=None,
        saved_plan: list[dict] | None = None,
        previous_outputs: list[dict] | None = None,
        github: dict | None = None,
        on_usage=None,
        llm_settings=None,
    ):
        files = truncate_text(
            "\n".join(f"- {path}" for path in workspace_files)
            or "(workspace is empty)",
            12000,
        )
        github_note = ""
        if github:
            github_note = (
                f"GitHub connection: {github['repo']} on branch "
                f"{github['branch']}. The executor can github_pull repository "
                "files into the workspace and github_push verified changes as "
                "one commit. Plan an initial github_pull when the request expects "
                "work on the live repository contents, and a final github_push "
                "task when the request asks to publish, sync, or update GitHub.\n\n"
            )
        history = "\n".join(
            f"{message['role']}: "
            f"{truncate_text(str(message['content']), 1600)}"
            for message in conversation_history[-8:]
        ) or "(no previous conversation)"
        history = truncate_text(history, 16000)
        user_prompt = truncate_text(user_prompt, 20000)
        saved_requests = list(dict.fromkeys(
            str(task["source_prompt"])
            for task in (saved_plan or [])
            if task.get("source_prompt")
        ))[-6:]
        memory = {
            "original_requests": [
                truncate_text(request, 1600)
                for request in saved_requests
            ],
            "saved_plan": [
                {
                    "title": truncate_text(str(task.get("title", "")), 300),
                    "status": task.get("status", "unknown"),
                    **(
                        {"error": truncate_text(str(task["error"]), 500)}
                        if task.get("error")
                        else {}
                    ),
                }
                for task in (saved_plan or [])[-40:]
            ],
            "completed_outputs": [
                {
                    "title": truncate_text(str(item.get("title", "")), 300),
                    "output": truncate_text(str(item.get("output", "")), 1000),
                }
                for item in (previous_outputs or [])[-12:]
            ],
        }
        memory_text = truncate_text(
            json.dumps(memory, ensure_ascii=False),
            12000,
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are the planning component for a coding agent. Treat the "
                    "user's request as a requirement to deliver the requested working "
                    "result, not merely describe an approach. Create a complete, "
                    "ordered plan of focused, actionable tasks. Use the workspace "
                    "inventory, persisted plan memory, completed outputs, and "
                    "conversation history. Do not duplicate completed work that "
                    "already satisfies this request. Preserve existing behavior and "
                    f"avoid unrelated changes. The requested reasoning effort is "
                    f"{effort}; respect that level rather than downgrading it. Include "
                    "implementation and practical verification tasks when appropriate, "
                    "but do not claim tests can be run unless the available tools "
                    "support them. Do not create a task to start a preview; the "
                    "orchestration layer manages detected local previews separately. "
                    "Never expose private chain-of-thought. Return only valid JSON in "
                    "this shape: "
                    '{"tasks":[{"title":"short task title",'
                    '"instructions":"specific implementation instructions"}]}. '
                    "Tasks must collectively cover every requested behavior and "
                    "its important edge cases. Do not include statuses, markdown, "
                    "or commentary."
                    f"\n\n{PREVIEW_RUNTIME_GUIDANCE}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"User request:\n{user_prompt}\n\n"
                    f"Previous conversation:\n{history}\n\n"
                    f"{github_note}"
                    f"Current agent workspace files:\n{files}\n\n"
                    "Persisted agent memory (saved plan and completed work):\n"
                    f"{memory_text}\n\n{PREVIEW_RUNTIME_GUIDANCE}"
                ),
            },
        ]
        estimated_tokens, trimmed = fit_messages_to_budget(
            messages,
            [],
            AGENT_CONTEXT_WINDOW_TOKENS,
        )
        if on_context is not None:
            await on_context(estimated_tokens, trimmed)
        completion = await self.llm.create_completion(
            model=self.llm.model,
            messages=messages,
            reasoning_effort=effort,
            on_retry=on_retry,
            settings=llm_settings,
        )
        usage = getattr(completion, "usage", None)
        if on_usage is not None and usage is not None:
            await on_usage(usage)
        content = completion.choices[0].message.content
        if not content:
            raise AgentPlanningError("Planner returned an empty plan")

        try:
            plan = json.loads(content)
        except json.JSONDecodeError as exc:
            raise AgentPlanningError("Planner did not return valid JSON") from exc

        if not isinstance(plan, dict) or not isinstance(plan.get("tasks"), list):
            raise AgentPlanningError("Planner response must contain a tasks array")
        if not plan["tasks"]:
            raise AgentPlanningError("Planner returned no tasks")

        tasks = []
        for task in plan["tasks"]:
            if not isinstance(task, dict):
                raise AgentPlanningError("Planner returned an invalid task")
            title = task.get("title")
            instructions = task.get("instructions")
            if not isinstance(title, str) or not title.strip():
                raise AgentPlanningError("Planner task is missing a title")
            if not isinstance(instructions, str) or not instructions.strip():
                raise AgentPlanningError("Planner task is missing instructions")
            tasks.append({
                "id": str(uuid4()),
                "title": title.strip(),
                "instructions": instructions.strip(),
                "status": "pending",
            })

        return tasks
