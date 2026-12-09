import asyncio
import os
import threading
import time

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, AsyncOpenAI

load_dotenv()


class LLMClient:
    def __init__(self):
        self.base_url = os.getenv("base_url")
        self.model = os.getenv("LLM_MODEL")
        api_keys = list(dict.fromkeys(
            key.strip()
            for key in (
                os.getenv("api_key"),
                os.getenv("api_key1"),
                os.getenv("api_key2"),
            )
            if key and key.strip()
        ))
        if api_keys:
            self.clients = [
                AsyncOpenAI(base_url=self.base_url, api_key=key)
                for key in api_keys
            ]
        else:
            self.clients = [AsyncOpenAI(base_url=self.base_url)]
        self.client = self.clients[0]
        self._client_index = 0
        self._client_lock = threading.Lock()
        self._rate_limited_until = [0.0] * len(self.clients)

    def next_client(self):
        with self._client_lock:
            client = self.clients[self._client_index]
            self._client_index = (self._client_index + 1) % len(self.clients)
        return client

    async def _next_available_client(self, excluded: set[int]):
        while True:
            now = time.monotonic()
            with self._client_lock:
                indices = [
                    (self._client_index + offset) % len(self.clients)
                    for offset in range(len(self.clients))
                ]
                available = next(
                    (
                        index
                        for index in indices
                        if index not in excluded
                        and self._rate_limited_until[index] <= now
                    ),
                    None,
                )
                if available is not None:
                    self._client_index = (available + 1) % len(self.clients)
                    return available, self.clients[available]
                wait_until = [
                    self._rate_limited_until[index]
                    for index in indices
                    if index not in excluded
                ]
            if not wait_until:
                return None
            await asyncio.sleep(max(0, min(wait_until) - now))

    def _mark_rate_limited(self, index: int, error: Exception):
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", {})
        try:
            retry_after = float(headers.get("retry-after", 2))
        except (TypeError, ValueError):
            retry_after = 2
        cooldown = min(max(retry_after, 1), 60)
        with self._client_lock:
            self._rate_limited_until[index] = max(
                self._rate_limited_until[index],
                time.monotonic() + cooldown,
            )

    @staticmethod
    def _is_retryable_rate_limit(error: Exception) -> bool:
        if getattr(error, "status_code", None) != 429:
            return False
        body = getattr(error, "body", None)
        details = body.get("error", body) if isinstance(body, dict) else {}
        code = str(details.get("code", "")) if isinstance(details, dict) else ""
        error_type = str(details.get("type", "")) if isinstance(details, dict) else ""
        message = (
            str(details.get("message") or error)
            if isinstance(details, dict)
            else str(body or error)
        )
        description = " ".join((code, error_type, message)).casefold()

        quota_markers = (
            "insufficient_quota",
            "quota",
            "billing",
            "free tier",
            "free allowance",
            "free credits",
            "allowance exhausted",
            "usage limit",
            "credit balance",
            "out of credits",
        )
        if any(marker in description for marker in quota_markers):
            return False
        return any(
            marker in description
            for marker in (
                "rate_limit",
                "rate limit",
                "rate_limited",
                "too_many_requests",
                "throttl",
                "requests_per_minute",
                "tokens_per_minute",
            )
        )

    async def create_completion(self, *, on_retry=None, **request):
        attempted = set()
        for attempt in range(1, len(self.clients) + 1):
            selected = await self._next_available_client(attempted)
            if selected is None:
                break
            index, client = selected
            attempted.add(index)
            try:
                return await client.chat.completions.create(**request)
            except APIConnectionError as exc:
                cause = exc.__cause__ or exc.__context__
                cause_text = str(cause).casefold() if cause else ""
                if "getaddrinfo failed" in cause_text:
                    raise APIConnectionError(
                        message=(
                            "DNS could not resolve the configured LLM service. "
                            "Check the base_url hostname and network/DNS connectivity."
                        ),
                        request=exc.request,
                    ) from exc
                raise
            except APIStatusError as exc:
                if not self._is_retryable_rate_limit(exc):
                    raise
                self._mark_rate_limited(index, exc)
                if attempt == len(self.clients):
                    raise
                if on_retry is not None:
                    await on_retry(attempt, len(self.clients))

        raise RuntimeError("No configured LLM client was available")

    async def generate(self, content: str, effort: str = "low") -> str:
        response = await self.create_completion(
            model=self.model,
            messages=[
                {"role": "user", "content": content}
            ],
            reasoning_effort=effort
        )
        return response.choices[0].message.content
    async def helper_llm(self, user_prompt: str, effort: str = "medium") -> str:
        system_prompt = (
        "Generate a concise chat title (2 to 5 words) summarizing the user's prompt. "
        "Examples: 'hi' -> 'Greetings', 'build a login page in html' -> 'Building a Login Page'. "
        "Return ONLY the title with no quotes, punctuation, or extra text."
    )

        response = await self.create_completion(
            model=self.model,
            messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            ],
            reasoning_effort=effort,
            )
        return response.choices[0].message.content.strip()


def normalize_llm_settings(settings):
    """Return validated bring-your-own LLM details, or None if unusable.

    A usable override needs all three fields: api key, base url, and
    model name. The details are temporary — they are passed along one
    request at a time and are never stored server side.
    """
    if not isinstance(settings, dict):
        return None
    api_key = str(settings.get("api_key") or "").strip()
    base_url = str(settings.get("base_url") or "").strip()
    model = str(settings.get("model") or "").strip()
    if not api_key or not base_url or not model:
        return None
    return {"api_key": api_key, "base_url": base_url, "model": model}


class UserLLMClient:
    """A one-request client for a user's own OpenAI-compatible provider.

    Deliberately separate from LLMClient: bring-your-own-key requests run
    on one dedicated client with the user's model and never touch TAUT's
    configured keys, key rotation, or rate-limit cooldowns. The details
    live for a single request and are never stored.
    """

    def __init__(self, api_key: str, base_url: str, model: str):
        self.model = model
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key)

    async def create_completion(self, *, on_retry=None, **request):
        # on_retry is accepted for interface parity with LLMClient and
        # ignored: one client, one attempt (their key, their quota).
        request.setdefault("model", self.model)
        try:
            return await self._client.chat.completions.create(**request)
        except APIStatusError as exc:
            # Plenty of OpenAI-compatible providers reject reasoning_effort;
            # retry once without it so those providers work too.
            if exc.status_code == 400 and "reasoning_effort" in request:
                request.pop("reasoning_effort", None)
                return await self._client.chat.completions.create(**request)
            raise

    async def generate(self, content: str, effort: str = "low") -> str:
        response = await self.create_completion(
            messages=[
                {"role": "user", "content": content}
            ],
            reasoning_effort=effort
        )
        return response.choices[0].message.content

    async def helper_llm(self, user_prompt: str, effort: str = "medium") -> str:
        system_prompt = (
        "Generate a concise chat title (2 to 5 words) summarizing the user's prompt. "
        "Examples: 'hi' -> 'Greetings', 'build a login page in html' -> 'Building a Login Page'. "
        "Return ONLY the title with no quotes, punctuation, or extra text."
    )

        response = await self.create_completion(
            messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            ],
            reasoning_effort=effort,
            )
        return response.choices[0].message.content.strip()

