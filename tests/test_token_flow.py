"""The creation flow: a transaction is signed only if it is exactly what the user confirmed."""

import copy
import json
from pathlib import Path

import pytest

from trappy import casper, token_flow
from trappy.token_flow import TokenError, TokenRequest, TrustedPrograms

FIXTURES = Path(__file__).parent / "fixtures"
KEYS = json.loads((FIXTURES / "keys.json").read_text())
TX = json.loads((FIXTURES / "tx_v1_ed25519.json").read_text())
ICON = "https://yeasty-amaranth-planarian.myfilebase.com/ipfs/QmfUjpMSXunb5gaij6ogT3rNtxJ5rJr2mgS4egvK6Vyho2"
MINTER = {n: v for n, v in TX["transaction"]["Version1"]["payload"]["fields"]["args"]["Named"]}["package_hash"]["bytes"]
REQUEST = TokenRequest("Oracle Coin", "ORC", "Test vector for the Python signer", "https://logo.example/l.png",
                       1000, "https://trappist.land")


class FakeClient:
    def __init__(self, transaction=None, statuses=None):
        self.key = casper.load_key(KEYS["ed25519"]["pem"])
        self.http = None
        self.transaction = transaction or copy.deepcopy(TX["transaction"])
        self.statuses = list(statuses or [{"state": "pending"}, {"state": "succeeded", "indexed": True, "name": "Oracle Coin"}])
        self.created = []

    async def create_token(self, network, fields, approve=None):
        self.created.append((network, fields))
        return {"transaction": self.transaction, "txHash": TX["txHash"], "iconUri": ICON,
                "serviceFee": {"cspr": "67.8", "usd": 0.1}}

    async def token_status(self, network, tx_hash, symbol):
        return self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]


@pytest.fixture
def env(monkeypatch, tmp_path):
    sent, notes = [], []

    async def config(network, http):
        return {"fees": {"mint": 300 * casper.MOTES_PER_CSPR}, "contracts": {"minter": MINTER}}

    async def put_transaction(url, tx):
        sent.append((url, tx))

    async def say(text):
        notes.append(text)

    monkeypatch.setattr(token_flow, "ghostminter_config", config)
    monkeypatch.setattr(casper, "put_transaction", put_transaction)
    return type("Env", (), {"sent": sent, "notes": notes, "say": staticmethod(say),
                            "trust": TrustedPrograms(tmp_path / "trusted.json"), "tmp": tmp_path})


async def run(env, client=None, request=REQUEST, **kwargs):
    # the fixture transaction already carries the icon the API "uploaded"
    return await token_flow.create_token(client or FakeClient(), "testnet", request, env.say, env.trust,
                                         poll_seconds=0, max_polls=5, **kwargs)


async def test_a_conform_transaction_is_signed_sent_and_followed_until_the_token_exists(env):
    result = await run(env)
    assert result.state == "succeeded" and result.detail["name"] == "Oracle Coin"
    (url, tx), = env.sent
    assert url == casper.NODES["testnet"]
    approval, = tx["Version1"]["approvals"]
    assert approval["signer"] == KEYS["ed25519"]["publicKey"] and len(approval["signature"]) == 130
    assert any("Service fee paid" in n for n in env.notes) and any("remember Ghostminter" in n for n in env.notes)


async def test_the_request_sent_to_the_api_is_explicit(env):
    client = FakeClient()
    await run(env, client)
    (network, fields), = client.created
    assert network == "testnet" and fields["symbol"] == "ORC" and fields["initialBuy"] == "1000"
    assert fields["graduationThreshold"] == "100000" and fields["logoUrl"] == REQUEST.logo_url


@pytest.mark.parametrize("tamper", [
    lambda tx: tx["Version1"]["payload"]["fields"]["args"]["Named"][0][1].update(bytes="ab" * 32),  # other contract
    lambda tx: tx["Version1"]["payload"]["pricing_mode"]["PaymentLimited"].update(payment_amount=10**13),
    lambda tx: tx["Version1"]["payload"]["initiator_addr"].update(PublicKey="01" + "cd" * 32),
    lambda tx: tx["Version1"]["payload"].update(chain_name="casper"),
])
async def test_a_tampered_transaction_is_never_signed_or_sent(env, tamper):
    transaction = copy.deepcopy(TX["transaction"])
    tamper(transaction)
    with pytest.raises(TokenError, match="did NOT sign"):
        await run(env, FakeClient(transaction))
    assert env.sent == []


async def test_a_changed_program_is_refused_after_the_first_creation(env):
    await run(env)  # first time: the program is remembered
    assert len(env.sent) == 1
    transaction = copy.deepcopy(TX["transaction"])
    transaction["Version1"]["payload"]["fields"]["target"]["Session"]["module_bytes"] += "00"
    with pytest.raises(TokenError, match="not the one this bot knows"):
        await run(env, FakeClient(transaction))
    assert len(env.sent) == 1  # nothing more was sent
    await run(env)  # the known program is still accepted
    assert len(env.sent) == 2


async def test_a_failure_on_chain_is_reported(env):
    result = await run(env, FakeClient(statuses=[{"state": "failed", "error": "Out of gas"}]))
    assert result.state == "failed" and result.detail["error"] == "Out of gas"


async def test_a_token_that_never_shows_up_times_out_without_losing_the_hash(env):
    result = await run(env, FakeClient(statuses=[{"state": "pending"}]))
    assert result.state == "timeout" and result.tx_hash == TX["txHash"]


async def test_a_refusal_by_the_node_is_explained(env, monkeypatch):
    async def refuse(url, tx):
        raise casper.CasperError("Invalid transaction")

    monkeypatch.setattr(casper, "put_transaction", refuse)
    with pytest.raises(TokenError, match="node refused"):
        await run(env)


@pytest.mark.parametrize("field, value, message", [
    ("name", "ab", "name"), ("symbol", "AB", "symbol"), ("symbol", "TOOLONGSYM", "symbol"),
    ("description", "short", "description"), ("logo_url", "ftp://x", "logo"),
    ("project_uri", "not a url", "link"), ("initial_buy_cspr", 999, "at least"), ("initial_buy_cspr", 100_000, "below"),
])
def test_requests_are_checked_before_anything_is_paid(field, value, message):
    with pytest.raises(TokenError, match=message):
        TokenRequest(**{**REQUEST.__dict__, field: value}).check()


def test_the_symbol_is_normalized_to_upper_case():
    assert TokenRequest("Coin", " goal ", "A description long enough", "https://l/x.png").normalized().symbol == "GOAL"
