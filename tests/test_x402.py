import base64
import json

import httpx
import pytest

from trappy import casper, x402

KEY = None
WALLET = "01" + "ab" * 32


@pytest.fixture
def key():
    return casper.load_key(json.load(open(__file__.replace("test_x402.py", "fixtures/keys.json")))["ed25519"]["pem"])


def challenge(amount=67_000_000_000, usd=0.10, chain="casper"):
    body = {"x402Version": 1, "accepts": [{
        "scheme": "exact", "network": f"casper:{chain}", "asset": "CSPR", "amount": str(amount),
        "payTo": "02" + "cd" * 33, "description": "Create a Casper token", "extra": {"usdPrice": str(usd)}}]}
    return base64.b64encode(json.dumps(body).encode()).decode()


def test_the_challenge_is_decoded():
    offer = x402.parse_challenge(challenge())
    assert offer.cspr == 67 and offer.usd == 0.10 and offer.network == "mainnet" and offer.chain_name == "casper"
    assert x402.parse_challenge(challenge(chain="casper-test")).network == "testnet"


@pytest.mark.parametrize("bad", ["", "not-base64!", base64.b64encode(b"{}").decode(), base64.b64encode(b'{"accepts": []}').decode()])
def test_a_bad_challenge_is_refused(bad):
    with pytest.raises(x402.PaymentError):
        x402.parse_challenge(bad)


class Node:
    """A fake Casper node for the payment"""

    def __init__(self, monkeypatch, balance=10_000 * casper.MOTES_PER_CSPR):
        self.sent = []

        async def get_balance(url, public_key):
            return balance

        async def put_deploy(url, deploy):
            self.sent.append(deploy)

        monkeypatch.setattr(casper, "get_balance_motes", get_balance)
        monkeypatch.setattr(casper, "put_deploy", put_deploy)


def server(responses, seen):
    """An HTTP server that answers with the given responses in turn and records the requests"""
    queue = list(responses)

    def handler(request):
        seen.append(request)
        return queue.pop(0) if len(queue) > 1 else queue[0]

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def post(http, key, **kwargs):
    defaults = dict(max_usd=1.0, auto_pay_usd=0.05)

    async def never(offer):
        return False

    return await x402.paid_post(http, "https://api.test/pay", {"a": 1}, key, approve=kwargs.pop("approve", never),
                                retry_pause=0, **{**defaults, **kwargs})


async def test_a_free_endpoint_is_called_once_without_paying(key, monkeypatch):
    node, seen = Node(monkeypatch), []
    response = await post(server([httpx.Response(200, json={"ok": True})], seen), key)
    assert response.json() == {"ok": True} and len(seen) == 1 and node.sent == []


async def test_a_small_price_is_paid_automatically_and_the_proof_is_sent(key, monkeypatch):
    node, seen = Node(monkeypatch), []
    http = server([httpx.Response(402, headers={"payment-required": challenge(1_000_000_000, 0.01)}),
                   httpx.Response(200, json={"url": "x"})], seen)
    response = await post(http, key)
    assert response.status_code == 200 and len(node.sent) == 1
    proof = json.loads(base64.b64decode(seen[1].headers["payment-signature"]))
    assert proof["wallet"] == key.public_key_hex and proof["deployJson"]["hash"] == node.sent[0]["hash"]
    assert node.sent[0]["header"]["chain_name"] == "casper"


async def test_a_price_above_the_automatic_limit_needs_approval(key, monkeypatch):
    node, seen, asked = Node(monkeypatch), [], []
    http = server([httpx.Response(402, headers={"payment-required": challenge()})], seen)

    async def no(offer):
        asked.append(offer)
        return False

    with pytest.raises(x402.PaymentRefused, match="cancelled"):
        await post(http, key, approve=no)
    assert len(asked) == 1 and node.sent == []

    async def yes(offer):
        return True

    http = server([httpx.Response(402, headers={"payment-required": challenge()}), httpx.Response(200, json={})], [])
    assert (await post(http, key, approve=yes)).status_code == 200 and len(node.sent) == 1


async def test_a_price_above_the_hard_limit_is_refused_even_if_approved(key, monkeypatch):
    node = Node(monkeypatch)
    http = server([httpx.Response(402, headers={"payment-required": challenge(usd=5)})], [])

    async def yes(offer):
        return True

    with pytest.raises(x402.PaymentRefused, match="above the limit"):
        await post(http, key, approve=yes)
    assert node.sent == []


async def test_not_enough_cspr_means_nothing_is_sent(key, monkeypatch):
    node = Node(monkeypatch, balance=2 * casper.MOTES_PER_CSPR)
    http = server([httpx.Response(402, headers={"payment-required": challenge(67_000_000_000, 0.01)})], [])
    with pytest.raises(x402.PaymentError, match="Not enough CSPR"):
        await post(http, key)
    assert node.sent == []


async def test_a_payment_not_yet_executed_is_retried_with_the_same_proof(key, monkeypatch):
    node, seen = Node(monkeypatch), []
    http = server([httpx.Response(402, headers={"payment-required": challenge(1_000_000_000, 0.01)}),
                   httpx.Response(400, json={"detail": "Deploy not yet executed on-chain. Retry later."}),
                   httpx.Response(400, json={"detail": "Deploy not yet executed on-chain. Retry later."}),
                   httpx.Response(200, json={"url": "x"})], seen)
    assert (await post(http, key)).status_code == 200
    assert len(node.sent) == 1  # paid once
    assert len({r.headers["payment-signature"] for r in seen[1:]}) == 1  # same proof every time


async def test_other_errors_are_returned_without_retrying(key, monkeypatch):
    seen = []
    Node(monkeypatch)
    http = server([httpx.Response(402, headers={"payment-required": challenge(1_000_000_000, 0.01)}),
                   httpx.Response(400, json={"detail": "Deploy hash already used"})], seen)
    assert (await post(http, key)).status_code == 400 and len(seen) == 2
