"""The LLM can prepare a token, but only the human's confirmation can create it."""

from decimal import Decimal

import pytest

from trappy import casper, token_flow, x402
from trappy.token_flow import TokenError, TokenResult, TrustedPrograms
from trappy.tools import TOOLS, Toolbox
from trappy.trappist import Image, TrappistError

KEY = None


class FakeChat:
    def __init__(self):
        self.said, self.photos, self.confirmations = [], [], []

    async def say(self, text):
        self.said.append(text)

    async def photo(self, url, caption=""):
        self.photos.append((url, caption))

    async def document(self, path, caption=""):
        pass

    async def ask_confirmation(self, pending):
        self.confirmations.append(pending)


class FakeClient:
    def __init__(self):
        self.http = None
        self.images = []
        self.fail = None

    async def generate_image(self, prompt, approve=None):
        if self.fail:
            raise self.fail
        self.images.append(prompt)
        return Image("https://img.example/logo.png", 0.01, "ab" * 32)


@pytest.fixture
def box(monkeypatch, tmp_path):
    key = casper.load_key("11" * 32)
    clock = {"now": 1000.0}
    state = {"network": "testnet", "created": [], "cost": {
        "mint_fee_cspr": Decimal(300), "initial_buy_cspr": Decimal(1000), "balance_cspr": Decimal(5000)}}

    async def estimate(network, key_, request, http):
        return dict(state["cost"], initial_buy_cspr=Decimal(request.initial_buy_cspr))

    async def create_token(client, network, request, notify, trust, approve_fee=None, **kw):
        state["created"].append((network, request))
        await notify("working")
        return TokenResult("succeeded", "ab" * 32, {"name": request.name, "symbol": request.symbol,
                                                    "tokenAddress": "cd" * 32, "explorerUrl": "https://e/tx",
                                                    "ghostminterUrl": "https://wrong.example/token/WRONG"})

    monkeypatch.setattr(token_flow, "estimate", estimate)
    monkeypatch.setattr(token_flow, "create_token", create_token)
    from trappy.config import Settings
    settings = Settings("t", frozenset({1, 2}), "https://api", "k", None, "llm", "https://llm", "m", "testnet",
                        0.05, 1.0, tmp_path)
    toolbox = Toolbox(settings, key, FakeClient(), TrustedPrograms(tmp_path / "t.json"),
                      lambda chat_id: state["network"], clock=lambda: clock["now"])
    return type("Box", (), {"tb": toolbox, "chat": FakeChat(), "state": state, "clock": clock, "client": toolbox.client})


ARGS = {"name": "Football Fans", "symbol": "fans", "description": "A token for football fans everywhere",
        "logo_prompt": "a neon football"}


async def prepare(box, **overrides):
    return await box.tb.run("prepare_token", {**ARGS, **overrides}, chat_id=7, user_id=1, chat=box.chat)


async def test_the_llm_has_no_way_to_pick_the_network_or_spend_unasked():
    for tool in TOOLS:
        names = set(tool["function"]["parameters"]["properties"])
        assert not names & {"network", "wallet", "sender", "private_key", "max_usd"}


async def test_prepare_token_generates_the_logo_and_waits_without_creating(box):
    result = await prepare(box)
    assert result["status"] == "waiting_for_user_confirmation"
    assert box.client.images == ["a neon football"] and len(box.chat.photos) == 1
    assert box.state["created"] == []  # nothing is created, nothing is signed
    pending, = box.chat.confirmations
    assert pending.request.symbol == "FANS" and pending.request.logo_url == "https://img.example/logo.png"
    assert "TESTNET" in pending.summary and "1,000 CSPR" in pending.summary and "REAL" not in pending.summary


async def test_the_summary_warns_when_real_money_is_involved(box):
    box.state["network"] = "mainnet"
    await prepare(box)
    assert "MAINNET" in box.chat.confirmations[0].summary and "REAL CSPR" in box.chat.confirmations[0].summary


async def test_an_invalid_request_costs_nothing(box):
    result = await prepare(box, name="ab")
    assert "name" in result["error"] and box.client.images == [] and box.chat.confirmations == []


async def test_a_logo_is_required(box):
    args = {k: v for k, v in ARGS.items() if k != "logo_prompt"}
    result = await box.tb.run("prepare_token", args, chat_id=7, user_id=1, chat=box.chat)
    assert "logo" in result["error"].lower() and box.client.images == []


async def test_an_existing_logo_url_is_used_without_paying_for_an_image(box):
    await prepare(box, logo_prompt="", logo_url="https://mine.example/logo.png")
    assert box.client.images == [] and box.chat.confirmations[0].request.logo_url == "https://mine.example/logo.png"


async def test_an_unfunded_wallet_is_told_before_anything_is_confirmed(box):
    box.state["cost"]["balance_cspr"] = Decimal(500)
    result = await prepare(box)
    assert "Fund the wallet" in result["error"] and box.chat.confirmations == []


async def test_confirmation_creates_the_token_once(box):
    await prepare(box)
    pid = box.chat.confirmations[0].id
    report = await box.tb.confirm(pid, 1, box.chat)
    assert "created" in report
    assert f"https://ghostminter.dev.make.services/tokens/{'cd' * 32}" in box.chat.said[-1]
    assert [network for network, _ in box.state["created"]] == ["testnet"]
    assert await box.tb.confirm(pid, 1, box.chat) is None  # a second tap does nothing
    assert len(box.state["created"]) == 1


async def test_the_token_link_is_built_locally_never_taken_from_the_server(box):
    box.state["network"] = "mainnet"
    await prepare(box)
    await box.tb.confirm(box.chat.confirmations[0].id, 1, box.chat)
    message = box.chat.said[-1]
    assert f"https://ghostminter.com/tokens/{'cd' * 32}" in message and "wrong.example" not in message


async def test_another_user_cannot_confirm_or_cancel(box):
    await prepare(box)
    pid = box.chat.confirmations[0].id
    assert await box.tb.confirm(pid, 2, box.chat) is None and not box.tb.cancel(pid, 2)
    assert pid in box.tb.pending and box.state["created"] == []


async def test_a_cancelled_confirmation_cannot_be_used(box):
    await prepare(box)
    pid = box.chat.confirmations[0].id
    assert box.tb.cancel(pid, 1)
    assert await box.tb.confirm(pid, 1, box.chat) is None and box.state["created"] == []


async def test_an_old_confirmation_expires(box):
    await prepare(box)
    box.clock["now"] += 16 * 60
    report = await box.tb.confirm(box.chat.confirmations[0].id, 1, box.chat)
    assert "expired" in report and box.state["created"] == []


async def test_the_network_is_the_one_of_the_chat_when_confirming(box):
    box.state["network"] = "mainnet"
    await prepare(box)
    await box.tb.confirm(box.chat.confirmations[0].id, 1, box.chat)
    assert box.state["created"][0][0] == "mainnet"


async def test_a_creation_that_stops_is_reported_to_the_user(box, monkeypatch):
    async def broken(*args, **kwargs):
        raise TokenError("I did NOT sign: the transaction was changed")

    monkeypatch.setattr(token_flow, "create_token", broken)
    await prepare(box)
    report = await box.tb.confirm(box.chat.confirmations[0].id, 1, box.chat)
    assert "NOT sign" in report and "Stopped" in box.chat.said[-1]


async def test_generate_image_sends_the_picture_and_reports_errors_as_data(box):
    ok = await box.tb.run("generate_image", {"prompt": "a cat"}, chat_id=7, user_id=1, chat=box.chat)
    assert ok["sent_to_user"] and box.chat.photos[0][0] == "https://img.example/logo.png"
    box.client.fail = x402.PaymentError("Not enough CSPR")
    bad = await box.tb.run("generate_image", {"prompt": "a cat"}, chat_id=7, user_id=1, chat=box.chat)
    assert bad == {"error": "Not enough CSPR"}
    box.client.fail = TrappistError("backend down")
    assert (await box.tb.run("generate_image", {"prompt": "a cat"}, chat_id=7, user_id=1, chat=box.chat))["error"] == "backend down"


async def test_unexpected_errors_do_not_leak_details(box):
    box.client.fail = RuntimeError("secret internal detail")
    result = await box.tb.run("generate_image", {"prompt": "a cat"}, chat_id=7, user_id=1, chat=box.chat)
    assert "secret" not in result["error"] and "Unexpected" in result["error"]


async def test_an_unknown_tool_is_refused(box):
    assert "Unknown" in (await box.tb.run("transfer_funds", {}, chat_id=7, user_id=1, chat=box.chat))["error"]


async def test_wallet_info(box, monkeypatch):
    async def balance(url, public_key):
        return 1234 * casper.MOTES_PER_CSPR

    monkeypatch.setattr(casper, "get_balance_motes", balance)
    info = await box.tb.run("wallet_info", {}, chat_id=7, user_id=1, chat=box.chat)
    assert info["balance_cspr"] == "1,234" and info["network"] == "testnet" and info["address"].startswith("01")
