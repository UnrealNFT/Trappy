"""The LLM: any OpenAI-compatible chat endpoint with tool calling. Uses the model set in LLM_MODEL env var.

Trappy calls OpenRouter directly for the LLM. Images, remove-background and token creation
still go through TrappistAI x402 — but the LLM is local for speed.
"""

from __future__ import annotations

import logging

import httpx

from .config import Settings

log = logging.getLogger(__name__)


class LLMError(Exception):
    """The LLM could not answer. The message is safe to show to the user."""


class LLM:
    def __init__(self, settings: Settings, http: httpx.AsyncClient | None = None):
        self.settings = settings
        self.http = http or httpx.AsyncClient(timeout=120)

    async def chat(self, messages: list, tools: list, max_tokens: int = 3000) -> dict:
        """One completion via OpenRouter. Returns the assistant message: ``content`` and, when the model calls
        tools, ``tool_calls`` (each with an id, a function name and JSON arguments)."""
        payload = {
            "model": self.settings.llm_model,
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key}",
            "Content-Type": "application/json",
        }
        url = f"{self.settings.llm_base_url}/chat/completions"
        try:
            response = await self.http.post(url, json=payload, headers=headers, timeout=90)
        except httpx.HTTPError as exc:
            raise LLMError(f"The LLM is unreachable ({type(exc).__name__})") from exc

        if response.status_code != 200:
            raise LLMError(f"The LLM answered HTTP {response.status_code}: {response.text[:200]}")

        try:
            body = response.json()
        except ValueError as exc:
            raise LLMError("The LLM returned an unreadable answer") from exc

        # Some providers return 200 with an error body (e.g. "no credits", rate limited)
        if body.get("error"):
            err_msg = body["error"].get("message", str(body["error"])) if isinstance(body["error"], dict) else str(body["error"])
            raise LLMError(f"The LLM refused to answer: {err_msg}")

        choices = body.get("choices") or []
        if not choices:
            raise LLMError("The LLM returned no choices (the model may be unavailable or out of credits)")

        message = choices[0].get("message", {})
        message["content"] = message.get("content") or ""
        # Some models (e.g. GLM 5.3 Flash) use reasoning tokens before answering.
        # If content is empty but reasoning exists, use the reasoning as content
        # (better than empty — the caller can decide what to do with it).
        if not message["content"].strip() and not message.get("tool_calls"):
            reasoning = message.get("reasoning") or ""
            if reasoning.strip():
                message["content"] = reasoning
            else:
                message["content"] = "(the model returned an empty answer, please rephrase)"
        return message

    async def _deny(self, offer: x402.Offer) -> bool:
        return False
