"""Conversation memory, one JSON file per chat. The message cleaning comes from tcboty: a tool result must never
appear without the call that produced it, and tool ids must be valid for every provider."""

from __future__ import annotations

import json
import re
from pathlib import Path


def _safe_tool_id(raw) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]", "_", str(raw or ""))
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return (cleaned or "call")[:64]


def prepare_messages(messages: list) -> list:
    """Valid tool ids, and no orphan tool call or tool result"""
    mapping: dict = {}
    used: set = set()

    def assign(old):
        old = str(old or "")
        if old not in mapping:
            base, new, i = _safe_tool_id(old), None, 2
            new = base
            while new in used:
                new = f"{base}_{i}"[:64]
                i += 1
            mapping[old] = new
            used.add(new)
        return mapping[old]

    cleaned = []
    for message in messages:
        message = dict(message)
        if message.get("tool_calls"):
            message["tool_calls"] = [{**call, "id": assign(call.get("id"))} for call in message["tool_calls"]]
        if message.get("role") == "tool" and "tool_call_id" in message:
            message["tool_call_id"] = assign(message["tool_call_id"])
        cleaned.append(message)

    out, i = [], 0
    while i < len(cleaned):
        message = cleaned[i]
        calls = message.get("tool_calls") or []
        if not calls:
            if message.get("role") != "tool":  # a tool result without its call is dropped
                out.append(message)
            i += 1
            continue
        needed = [call["id"] for call in calls]
        j, results = i + 1, {}
        while j < len(cleaned) and cleaned[j].get("role") == "tool":
            results[cleaned[j].get("tool_call_id")] = cleaned[j]
            j += 1
        if all(n in results for n in needed):
            out.append(message)
            out.extend(results[n] for n in needed)
        elif (message.get("content") or "").strip():  # keep the words, drop the unanswered calls
            out.append({"role": "assistant", "content": message["content"]})
        i = j
    return out


def trim(messages: list, max_chars: int = 40_000, tools_chars: int = 0) -> list:
    """Keep the system prompt and the most recent exchanges that fit (tools_chars reserved for tool definitions)."""
    if not messages:
        return messages
    # Reserve space for tool definitions that will be added to the request
    effective_max = max(2000, max_chars - tools_chars)
    system = messages[0] if messages[0].get("role") == "system" else None
    body = messages[1:] if system else list(messages)
    groups: list = []
    for message in body:
        if message.get("role") == "tool" and groups:
            groups[-1].append(message)
        else:
            groups.append([message])
    kept, total = [], len(str((system or {}).get("content", "")))
    for group in reversed(groups):
        size = len(json.dumps(group, ensure_ascii=False))
        if kept and total + size > effective_max:
            break
        kept.append(group)
        total += size
    kept.reverse()
    out = [system] if system else []
    for group in kept:
        out.extend(group)
    return prepare_messages(out)


class Memory:
    def __init__(self, directory: Path, system_prompt: str):
        self.directory = directory
        self.system_prompt = system_prompt

    def _path(self, chat_id: int) -> Path:
        return self.directory / f"{int(chat_id)}.json"

    def load(self, chat_id: int) -> list:
        try:
            messages = json.loads(self._path(chat_id).read_text(encoding="utf-8"))["messages"]
        except (OSError, ValueError, KeyError):
            messages = []
        # always run with the CURRENT system prompt, even if the file holds an older one
        return [{"role": "system", "content": self.system_prompt}] + [m for m in messages if m.get("role") != "system"]

    def save(self, chat_id: int, messages: list, tools_chars: int = 0) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        self._path(chat_id).write_text(
            json.dumps({"messages": trim(messages, tools_chars=tools_chars)}, ensure_ascii=False, indent=1), encoding="utf-8"
        )

    def reset(self, chat_id: int) -> None:
        self._path(chat_id).unlink(missing_ok=True)
