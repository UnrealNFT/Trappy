"""Telegram side: only the listed users are answered, and a button works once."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from trappy import casper
from trappy.bot import TrappyBot
from trappy.brain import LLMError
from trappy.config import Settings


class FakeAgent:
    def __init__(self):
        self.handled, self.remembered, self.answer = [], [], "answer"
        self.memory = SimpleNamespace(reset=lambda chat_id: self.remembered.append(("reset", chat_id)))

    async def handle(self, text, **kwargs):
        self.handled.append(text)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def remember(self, chat_id, note):
        self.remembered.append((chat_id, note))


class FakeToolbox:
    def __init__(self):
        self.confirmed, self.cancelled, self.report = [], [], "Token created"

    async def confirm(self, pending_id, user_id, chat):
        self.confirmed.append((pending_id, user_id))
        return self.report

    def cancel(self, pending_id, user_id):
        self.cancelled.append(pending_id)

    async def run(self, *args, **kwargs):
        return {}


@pytest.fixture
def bot(tmp_path):
    settings = Settings("t", frozenset({1}), "https://api", "k", None, "llm", "https://llm", "m", "testnet", 0.05, 1.0, tmp_path)
    return TrappyBot(settings, casper.load_key("11" * 32), FakeAgent(), FakeToolbox())


def update(user_id=1, text="hello", data=None, chat_id=10):
    message = SimpleNamespace(text=text, reply_text=AsyncMock())
    query = SimpleNamespace(data=data, answer=AsyncMock(), edit_message_text=AsyncMock(), edit_message_reply_markup=AsyncMock())
    chat = SimpleNamespace(id=chat_id, send_action=AsyncMock())
    user = SimpleNamespace(id=user_id, first_name="Dj")
    return SimpleNamespace(effective_user=user, effective_chat=chat, message=message, callback_query=query)


def context():
    return SimpleNamespace(bot=SimpleNamespace(send_message=AsyncMock(), send_photo=AsyncMock()), args=[])


async def test_a_stranger_gets_no_answer_at_all(bot):
    up, ctx = update(user_id=999), context()
    for handler in (bot.message, bot.start, bot.help, bot.wallet, bot.network, bot.reset, bot.image):
        await handler(up, ctx)
    assert bot.agent.handled == [] and ctx.bot.send_message.await_count == 0
    up.message.reply_text.assert_not_awaited()


async def test_a_stranger_cannot_press_the_buttons(bot):
    up, ctx = update(user_id=999, data="ok:abc"), context()
    await bot.button(up, ctx)
    assert bot.toolbox.confirmed == [] and bot.agent.remembered == []


async def test_the_owner_talks_to_the_agent(bot):
    up, ctx = update(text="make me a token"), context()
    await bot.message(up, ctx)
    assert bot.agent.handled == ["make me a token"]
    ctx.bot.send_message.assert_awaited_once_with(10, "answer")


async def test_llm_trouble_is_explained_not_crashed(bot):
    bot.agent.answer = LLMError("The LLM is unreachable")
    up, ctx = update(), context()
    await bot.message(up, ctx)
    ctx.bot.send_message.assert_awaited_once_with(10, "The LLM is unreachable")


async def test_unexpected_trouble_gives_a_calm_message(bot):
    bot.agent.answer = RuntimeError("secret internals")
    up, ctx = update(), context()
    await bot.message(up, ctx)
    sent = ctx.bot.send_message.await_args.args[1]
    assert "secret" not in sent and "nothing was lost" in sent.lower()


async def test_confirm_button_runs_once_and_removes_the_keyboard(bot):
    up, ctx = update(data="ok:abc123"), context()
    await bot.button(up, ctx)
    assert bot.toolbox.confirmed == [("abc123", 1)] and bot.agent.remembered == [(10, "Token created")]
    up.callback_query.edit_message_reply_markup.assert_awaited_once_with(reply_markup=None)


async def test_a_confirmation_that_is_no_longer_valid_says_so(bot):
    bot.toolbox.report = None
    up, ctx = update(data="ok:old"), context()
    await bot.button(up, ctx)
    assert "no longer valid" in ctx.bot.send_message.await_args.args[1] and bot.agent.remembered == []


async def test_cancel_button(bot):
    up, ctx = update(data="no:abc"), context()
    await bot.button(up, ctx)
    assert bot.toolbox.cancelled == ["abc"] and bot.toolbox.confirmed == []


async def test_the_network_is_per_chat_and_only_changed_by_the_button(bot):
    assert bot.network_of(10) == "testnet"
    await bot.button(update(data="net:mainnet", chat_id=10), context())
    assert bot.network_of(10) == "mainnet" and bot.network_of(11) == "testnet"
    await bot.button(update(data="net:devnet", chat_id=10), context())  # an unknown network is ignored
    assert bot.network_of(10) == "mainnet"


async def test_reset_forgets_the_conversation(bot):
    up, ctx = update(), context()
    await bot.reset(up, ctx)
    assert bot.agent.remembered == [("reset", 10)]
