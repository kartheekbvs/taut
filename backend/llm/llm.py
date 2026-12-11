import asyncio
import os
import threading
import time

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, AsyncOpenAI

load_dotenv()


MAX_BYOK_PROVIDERS = 10
MAX_BYOK_KEYS_PER_PROVIDER = 20


class _RotatingLLMPool:
    """Round-robin rotation, rate-limit cooldowns, and failover across a
    pool of OpenAI-compatible clients.

    The pool entries are (client, model) pairs so a pool can mix providers
    with different model names: whichever entry serves a request also
    supplies the model for it. Rotation is a plain round-robin (each key and
    base url takes an equal share of the traffic), a 429 puts just that one
    entry on a retry-after cooldown, and the request fails over to the next
    available entry so one exhausted key never stalls the app.
    """

    def __init__(self, entries):
        if not entries:
            raise ValueError("At least one LLM pool entry is required")
        self.entries = entries
        self._entry_index = 0
        self._entry_lock = threading.Lock()
        self._rate_limited_until = [0.0] * len(entries)

    @property
    def model(self):
        # Display label only: every request sets its model from whichever
        # pool entry serves it, so mixed providers stay correct.
        return self.entries[0][1]

    def next_client(self):
        """Round-robin to the next pool client, ignoring cooldowns.

        Kept for callers that only want the rotation (tests, probing):
        load-balanced requests go through create_completion, which skips
        entries that are on a rate-limit cooldown.
        """
        with self._entry_lock:
            entry = self.entries[self._entry_index]
            self._entry_index = (self._entry_index + 1) % len(self.entries)
        return entry[0]

    async def _next_available_entry(self, excluded: set[int]):
        while True:
            now = time.monotonic()
            with self._entry_lock:
                indices = [
                    (self._entry_index + offset) % len(self.entries)
                    for offset in range(len(self.entries))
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
                    self._entry_index = (available + 1) % len(self.entries)
                    return available, self.entries[available][0], self.entries[available][1]
                wait_until = [
                    self._rate_limited_until[index]
                    for index in indices
                    if index not in excluded
                ]
            if not wait_until:
                return None
            await asyncio.sleep(max(0, min(wait_until) - now))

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

    def _mark_rate_limited(self, index: int, error: Exception):
        response = getattr(error, "response", None)
        headers = getattr(response, "headers", {})
        try:
            retry_after = float(headers.get("retry-after", 2))
        except (TypeError, ValueError):
            retry_after = 2
        cooldown = min(max(retry_after, 1), 60)
        with self._entry_lock:
            self._rate_limited_until[index] = max(
                self._rate_limited_until[index],
                time.monotonic() + cooldown,
            )


class LLMClient(_RotatingLLMPool):
    def __init__(self):
        self.base_url = os.getenv("base_url")
        model = os.getenv("LLM_MODEL")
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
            clients = [
                AsyncOpenAI(base_url=self.base_url, api_key=key)
                for key in api_keys
            ]
        else:
            clients = [AsyncOpenAI(base_url=self.base_url)]
        super().__init__([
            (client, model) for client in clients
        ])

    async def create_completion(self, *, on_retry=None, **request):
        attempted = set()
        for attempt in range(1, len(self.entries) + 1):
            selected = await self._next_available_entry(attempted)
            if selected is None:
                break
            index, client, _model = selected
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
                if attempt == len(self.entries):
                    raise
                if on_retry is not None:
                    await on_retry(attempt, len(self.entries))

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


def normalize_byok_providers(providers):
    """Return a clean list of a user's bring-your-own LLM providers, or None
    when the payload is not a usable provider list.

    A provider is one OpenAI-compatible base url with a model name and one or
    more api keys: {"base_url", "model", "api_keys": [...]}. Empty entries,
    blank fields, and duplicate keys are dropped so the pool never carries a
    dead entry; the counts are capped so one user cannot balloon the pool.
    """
    if not isinstance(providers, list) or not providers:
        return None
    cleaned = []
    for item in providers:
        if not isinstance(item, dict):
            return None
        base_url = str(item.get("base_url") or "").strip()
        model = str(item.get("model") or "").strip()
        keys = item.get("api_keys")
        if not isinstance(keys, list):
            return None
        api_keys = list(dict.fromkeys(
            str(key).strip()
            for key in keys
            if str(key or "").strip()
        ))
        if not base_url or not model or not api_keys:
            return None
        cleaned.append({
            "base_url": base_url,
            "model": model,
            "api_keys": api_keys[:MAX_BYOK_KEYS_PER_PROVIDER],
        })
    if not cleaned:
        return None
    return cleaned[:MAX_BYOK_PROVIDERS]


class UserLLMClient(_RotatingLLMPool):
    """A load-balanced client built from a user's saved BYOK providers.

    Every (base url, api key) pair becomes one pool entry, so any number of
    keys at a base url — and any number of base urls — join a single
    round-robin pool: each entry takes an equal share of the traffic, a 429
    cools down just that entry while the request fails over to the next one,
    and more keys / more providers means more parallel capacity and faster
    runs. Whichever entry serves a request also supplies its provider's
    model name, so mixed providers stay correct.
    """

    def __init__(self, providers):
        cleaned = normalize_byok_providers(providers)
        if cleaned is None:
            raise ValueError("A provider needs a base url, a model, and at least one api key")
        self.providers = cleaned
        self.key_count = sum(
            len(provider["api_keys"]) for provider in cleaned
        )
        super().__init__([
            (
                AsyncOpenAI(
                    base_url=provider["base_url"],
                    api_key=api_key,
                ),
                provider["model"],
            )
            for provider in cleaned
            for api_key in provider["api_keys"]
        ])

    @property
    def model_label(self):
        """Every distinct model the user saved, in provider order.

        The chat and agent composers show this above their text areas so
        the user sees exactly which model(s) their keys run on, even when
        the pool mixes several providers with different models.
        """
        models = list(dict.fromkeys(
            provider["model"] for provider in self.providers
        ))
        return " · ".join(models)

    async def create_completion(self, *, on_retry=None, **request):
        attempted = set()
        rate_limited = False
        for attempt in range(1, len(self.entries) + 1):
            selected = await self._next_available_entry(attempted)
            if selected is None:
                break
            index, client, model = selected
            attempted.add(index)
            request.setdefault("model", model)
            try:
                return await client.chat.completions.create(**request)
            except APIStatusError as exc:
                retryable = self._is_retryable_rate_limit(exc)
                if retryable:
                    self._mark_rate_limited(index, exc)
                    rate_limited = True
                    if attempt < len(self.entries):
                        if on_retry is not None:
                            await on_retry(attempt, len(self.entries))
                        continue
                    # Every entry is on cooldown: surface the last 429
                    # so the user knows to add keys or wait.
                elif exc.status_code == 400 and "reasoning_effort" in request:
                    # Plenty of OpenAI-compatible providers reject
                    # reasoning_effort; retry once without it.
                    request.pop("reasoning_effort", None)
                    return await client.chat.completions.create(**request)
                raise
        if rate_limited:
            raise RuntimeError(
                "Every configured api key is rate limited right now; "
                "add more keys or wait a moment and try again"
            )
        raise RuntimeError("No configured LLM client was available")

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

