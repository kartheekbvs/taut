import ipaddress
import os
import re
from html import unescape
from urllib.parse import urlparse

import httpx

_TIMEOUT = httpx.Timeout(15.0, connect=8.0)
_USER_AGENT = "TAUT-Agent/1.0 (+https://taut.twss.shop)"


def _is_safe_public_url(url: str) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        return not (ip.is_private or ip.is_loopback or ip.is_link_local)
    except ValueError:
        return True  # Standard domain name


def _html_to_text(html: str) -> str:
    cleaned = re.sub(
        r"<(script|style|noscript|svg)[^>]*>.*?</\1>",
        " ",
        html,
        flags=re.DOTALL | re.IGNORECASE,
    )
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    return re.sub(r"\s+", " ", unescape(cleaned)).strip()


async def web_search(query: str, max_results: int = 5) -> dict:
    """Search the live web and return top titles, URLs, and snippets."""
    tavily_key = "tvly-BaaVW-xyyaIajFfsCa0trwTSTBM3UtiMMtRwmBZaVQsbowca"
    if not tavily_key:
        return {"error": "TAVILY_API_KEY is not configured on the server."}

    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.post(
            "https://api.tavily.com/search",
            json={
                "api_key": tavily_key,
                "query": query,
                "max_results": min(max(max_results, 1), 10),
            },
        )
        resp.raise_for_status()
        data = resp.json()

    results = [
        {
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "snippet": item.get("content", ""),
        }
        for item in data.get("results", [])
    ]
    return {"query": query, "results": results}


async def web_read(url: str, max_chars: int = 8000) -> dict:
    """Fetch a public webpage and extract clean readable text."""
    if not _is_safe_public_url(url):
        return {"error": "Blocked URL: only public http/https pages are allowed."}

    async with httpx.AsyncClient(
        timeout=_TIMEOUT,
        follow_redirects=True,
        max_redirects=5,
        headers={"User-Agent": _USER_AGENT},
    ) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        text = _html_to_text(resp.text)[:max_chars]

    return {"url": str(resp.url), "content": text}
