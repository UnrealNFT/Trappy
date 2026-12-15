"""x402 on Casper, the client side.

How a paid request works:
  1. We call the endpoint. The server answers ``402 Payment Required`` with a PAYMENT-REQUIRED header
     (the price in CSPR and who to pay).
  2. We send a native CSPR transfer for exactly that amount, signed here with the wallet key.
  3. We call the endpoint again with the proof in a PAYMENT-SIGNATURE header. The server checks the
     transfer on-chain and delivers the result.

Money safety: a price above ``max_usd`` is refused, a price above ``auto_pay_usd`` needs the human's approval
(the ``approve`` callback), and the wallet balance is checked before paying.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from dataclasses import dataclass
from typing import Awaitable, Callable

import httpx

from . import casper

log = logging.getLogger(__name__)


class PaymentError(Exception):
    """The payment could not be made or was refused"""


class PaymentRefused(PaymentError):
    """The price is above what this bot is allowed to pay, or the human said no"""


@dataclass(frozen=True)
class Offer:
    """What the server asks for"""

    amount_motes: int
    pay_to: str
    chain_name: str
    usd: float
    description: str

    @property
    def cspr(self) -> float:
        return self.amount_motes / casper.MOTES_PER_CSPR

    @property
    def network(self) -> str:
        return "mainnet" if self.chain_name == "casper" else "testnet"


Approve = Callable[[Offer], Awaitable[bool]]


def parse_challenge(header_value: str) -> Offer:
    """Decode the PAYMENT-REQUIRED header"""
    try:
        challenge = json.loads(base64.b64decode(header_value).decode())
        accepts = challenge["accepts"][0]
        return Offer(
            amount_motes=int(accepts["amount"]),
            pay_to=str(accepts["payTo"]).lower(),
            chain_name=str(accepts["network"]).split(":", 1)[1],
            usd=float(accepts.get("extra", {}).get("usdPrice", 0)),
            description=str(accepts.get("description", "")),
        )
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise PaymentError("The server sent a payment request this bot does not understand") from exc


def proof_header(deploy: dict, wallet: str) -> str:
    """The PAYMENT-SIGNATURE header value"""
    return base64.b64encode(json.dumps({"deployJson": deploy, "wallet": wallet}).encode()).decode()


async def make_payment(key: casper.CasperKey, offer: Offer, node_urls: dict | None = None) -> dict:
    """Check the balance, send the transfer and return its signed deploy (the proof)"""
    node = (node_urls or casper.NODES)[offer.network]
    balance = await casper.get_balance_motes(node, key.public_key_hex)
    if balance < offer.amount_motes + casper.MOTES_PER_CSPR:  # + a margin for the transfer gas
        raise PaymentError(
            f"Not enough CSPR on {offer.network}: the wallet has {balance / casper.MOTES_PER_CSPR:,.2f}, "
            f"this costs {offer.cspr:,.2f} (+ gas)"
        )
    deploy = casper.build_transfer_deploy(key, offer.pay_to, offer.amount_motes, offer.chain_name)
    await casper.put_deploy(node, deploy)
    return deploy


async def paid_post(
    http: httpx.AsyncClient,
    url: str,
    payload: dict,
    key: casper.CasperKey,
    *,
    max_usd: float,
    auto_pay_usd: float,
    approve: Approve,
    node_urls: dict | None = None,
    retry_pause: float = 5.0,
    on_payment=None,
) -> httpx.Response:
    """POST ``payload`` to a paid endpoint, paying with x402 when the server asks. Returns the final response.

    Only a "not executed on-chain yet" answer is retried (the proof is reused, nothing is paid twice).
    """
    first = await http.post(url, json=payload)
    if first.status_code != 402:
        return first

    offer = parse_challenge(first.headers.get("payment-required", ""))
    if offer.usd > max_usd:
        raise PaymentRefused(f"The server asks ${offer.usd:.2f}, above the limit of ${max_usd:.2f} per request")
    if offer.usd > auto_pay_usd and not await approve(offer):
        raise PaymentRefused("Payment cancelled")

    deploy = await make_payment(key, offer, node_urls)
    if on_payment is not None:
        on_payment(offer, deploy["hash"])
    proof = {"PAYMENT-SIGNATURE": proof_header(deploy, key.public_key_hex)}

    response: httpx.Response | None = None
    for attempt in range(8):
        response = await http.post(url, json=payload, headers=proof)
        if response.status_code == 400 and "not yet executed" in response.text.lower():
            log.info("payment %s not executed yet, retrying (%d)", deploy["hash"][:10], attempt + 1)
            await asyncio.sleep(retry_pause)
            continue
        return response
    assert response is not None
    return response
