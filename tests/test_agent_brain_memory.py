import json

import httpx
import pytest

from trappy.agent import MAX_STEPS, Agent
from trappy.brain import LLM, LLMError
from trappy.config import Settings
from trappy.memory import Memory, prepare_messages, trim


def settings(tmp_path):
    return Settings("t", frozenset({1}), "https://api", "k", None, "llm-key", "https://llm.test/v1", "z-ai/glm-4.7-flash",
                    "testnet", 0.05, 1.0, tmp_path)


# --- the LLM client -------------------------------------------------------------------------------------------
def llm_with(tmp_path, handler):
    return LLM(settings(tmp_path), httpx.AsyncClient(transport=httpx.MockTransport(handler)))


async def test_chat_sends_the_model_tools_and_key_and_returns_the_message(tmp_path):
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "hi"}}]})

    message = await llm_with(tmp_path, handler).chat([{"role": "user", "content": "yo"}], [{"type": "function"}])
    body = json.loads(seen[0].content)
    assert message["content"] == "hi" and body["model"] == "z-ai/glm-4.7-flash" and body["tools"] == [{"type": "function"}]
    assert seen[0].headers["authorization"] == "Bearer llm-key" and str(seen[0].url) == "https://llm.test/v1/chat/completions"


async def test_tool_calls_are_passed_through(tmp_path):
    calls = [{"id": "c1", "type": "function", "function": {"name": "wallet_info", "arguments": "{}"}}]
    llm = llm_with(tmp_path, lambda r: httpx.Response(200, json={"choices": [{"message": {"content": None, "tool_calls": calls}}]}))
    message = await llm.chat([], [])
    assert message["tool_calls"] == calls and message["content"] == ""


@pytest.mark.parametrize("response", [
    httpx.Response(429, json={"error": {"message": "rate limited"}}),
    httpx.Response(200, json={"error": {"message": "no credits"}}),
    httpx.Response(200, json={"choices": []}),
    httpx.Response(500, text="boom"),
])
async def test_llm_errors_become_a_readable_error(tmp_path, response):
    with pytest.raises(LLMError):
        await llm_with(tmp_path, lambda r: response).chat([], [])


async def test_an_empty_answer_is_replaced_by_a_hint(tmp_path):
    llm = llm_with(tmp_path, lambda r: httpx.Response(200, json={"choices": [{"message": {"content": ""}}]}))
    assert "empty" in (await llm.chat([], []))["content"]


async def test_the_api_key_never_appears_in_an_error(tmp_path):
    def boom(request):
        raise httpx.ConnectError("failed")

    with pytest.raises(LLMError) as exc:
        await llm_with(tmp_path, boom).chat([], [])
    assert "llm-key" not in str(exc.value)


# --- the agent loop -------------------------------------------------------------------------------------------
class ScriptedLLM:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    async def chat(self, messages, tools):
        self.seen.append(messages)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


class FakeToolbox:
    def __init__(self):
        self.calls = []

    async def run(self, name, args, **kwargs):
        self.calls.append((name, args))
        return {"ok": True}


def call(name, args="{}", id="call_1"):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": args}}


async def test_the_agent_runs_a_tool_then_answers_and_remembers(tmp_path):
    llm = ScriptedLLM([{"content": "", "tool_calls": [call("generate_image", '{"prompt": "cat"}')]},
                       {"content": "Here is your cat"}])
    toolbox, memory = FakeToolbox(), Memory(tmp_path, "SYSTEM")
    answer = await Agent(llm, toolbox, memory).handle("make a cat", chat_id=5, user_id=1, chat=None)
    assert answer == "Here is your cat" and toolbox.calls == [("generate_image", {"prompt": "cat"})]
    saved = memory.load(5)
    assert [m["role"] for m in saved] == ["system", "user", "assistant", "tool", "assistant"]
    assert saved[0]["content"] == "SYSTEM"


async def test_bad_tool_arguments_do_not_crash_the_agent(tmp_path):
    llm = ScriptedLLM([{"content": "", "tool_calls": [call("wallet_info", "{not json")]}, {"content": "done"}])
    toolbox = FakeToolbox()
    assert await Agent(llm, toolbox, Memory(tmp_path, "S")).handle("x", chat_id=1, user_id=1, chat=None) == "done"
    assert toolbox.calls == [("wallet_info", {})]


async def test_a_model_stuck_in_a_loop_is_stopped(tmp_path):
    llm = ScriptedLLM([{"content": "", "tool_calls": [call("wallet_info")]}])
    toolbox = FakeToolbox()
    answer = await Agent(llm, toolbox, Memory(tmp_path, "S")).handle("x", chat_id=1, user_id=1, chat=None)
    assert "too many steps" in answer and len(toolbox.calls) == MAX_STEPS


async def test_the_conversation_continues_from_memory_and_can_be_reset(tmp_path):
    memory = Memory(tmp_path, "S")
    agent = Agent(ScriptedLLM([{"content": "first"}, {"content": "second"}]), FakeToolbox(), memory)
    await agent.handle("one", chat_id=1, user_id=1, chat=None)
    await agent.handle("two", chat_id=1, user_id=1, chat=None)
    assert [m["content"] for m in agent.llm.seen[1] if m["role"] == "user"] == ["one", "two"]
    agent.remember(1, "Token created")
    assert memory.load(1)[-1]["content"] == "Token created"
    memory.reset(1)
    assert len(memory.load(1)) == 1


# --- memory hygiene -------------------------------------------------------------------------------------------
def test_orphan_tool_calls_and_results_are_dropped():
    messages = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "", "tool_calls": [call("x", id="no-answer")]},
        {"role": "assistant", "content": "ok", "tool_calls": [call("y", id="ok id!")]},
        {"role": "tool", "tool_call_id": "ok id!", "content": "{}"},
        {"role": "tool", "tool_call_id": "stray", "content": "{}"},
    ]
    cleaned = prepare_messages(messages)
    assert [m["role"] for m in cleaned] == ["user", "assistant", "tool"]
    assert cleaned[1]["tool_calls"][0]["id"] == cleaned[2]["tool_call_id"] == "ok_id"


def test_trim_keeps_the_system_prompt_and_the_latest_exchanges():
    messages = [{"role": "system", "content": "S"}] + [{"role": "user", "content": f"{i}" * 1000} for i in range(50)]
    trimmed = trim(messages, max_chars=5000)
    assert trimmed[0]["role"] == "system" and 2 <= len(trimmed) < 10
    assert trimmed[-1]["content"].startswith("49")


def test_memory_always_uses_the_current_system_prompt(tmp_path):
    Memory(tmp_path, "OLD").save(3, [{"role": "system", "content": "OLD"}, {"role": "user", "content": "hi"}])
    assert Memory(tmp_path, "NEW").load(3)[0]["content"] == "NEW"
