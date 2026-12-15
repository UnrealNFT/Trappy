"""Create a token, end to end:

  1. read the mint fee and the minter contract from Ghostminter itself (a second source, independent of
     the server that builds the transaction);
  2. ask TrappistAI for the UNSIGNED creation transaction (x402 service fee on mainnet);
  3. CHECK that the transaction is exactly what the user confirmed, and that Ghostminter's program is the
     one we already know (otherwise nothing is signed);
  4. sign it locally, send it to a Casper node, then wait until the token is indexed.

This runs only after the human tapped "confirm". The LLM never reaches this code on its own.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Awaitable, Callable

import httpx

from . import casper
from .trappist import TrappistClient

log = logging.getLogger(__name__)

GHOSTMINTER_API = {
    "testnet": "https://ghostminter-api.dev.make.services/api",
    "mainnet": "https://api.ghostminter.com/api",
}
GHOSTMINTER_UI = {"testnet": "https://ghostminter.dev.make.services", "mainnet": "https://ghostminter.com"}


def token_page(network: str, token_address: str) -> str:
    """The Ghostminter page of a token. Built here, so a wrong link from a server can never reach the user."""
    return f"{GHOSTMINTER_UI[network]}/tokens/{token_address}"
DEFAULT_PROJECT_URI = "https://trappist.land"
DEFAULT_GRADUATION_CSPR = 100_000
MIN_INITIAL_BUY_CSPR = 1000

Notify = Callable[[str], Awaitable[None]]


class TokenError(Exception):
    """The creation cannot continue. The message is safe to show to the user."""


@dataclass(frozen=True)
class TokenRequest:
    name: str
    symbol: str
    description: str
    logo_url: str
    initial_buy_cspr: int = MIN_INITIAL_BUY_CSPR
    project_uri: str = DEFAULT_PROJECT_URI

    def check(self) -> None:
        """Same rules as Ghostminter, so a mistake is caught before anything is paid"""
        if len(self.name.strip()) < 3:
            raise TokenError("The token name needs at least 3 characters")
        if not 3 <= len(self.symbol.strip()) <= 8:
            raise TokenError("The symbol must be 3 to 8 characters")
        if not 10 <= len(self.description.strip()) <= 280:
            raise TokenError("The description must be 10 to 280 characters")
        if not self.logo_url.lower().startswith("https://"):
            raise TokenError("The logo must be an https image URL")
        if not self.project_uri.lower().startswith(("https://", "http://")) or " " in self.project_uri:
            raise TokenError("The project link must be a URL starting with https://")
        if self.initial_buy_cspr < MIN_INITIAL_BUY_CSPR:
            raise TokenError(f"The initial buy must be at least {MIN_INITIAL_BUY_CSPR:,} CSPR")
        if self.initial_buy_cspr >= DEFAULT_GRADUATION_CSPR:
            raise TokenError(f"The initial buy must stay below {DEFAULT_GRADUATION_CSPR:,} CSPR")

    def normalized(self) -> "TokenRequest":
        return TokenRequest(self.name.strip(), self.symbol.strip().upper(), self.description.strip(),
                            self.logo_url.strip(), int(self.initial_buy_cspr), self.project_uri.strip())


class TrustedPrograms:
    """Remembers the fingerprint of Ghostminter's creation program the first time it is seen.

    If it ever changes, the bot refuses to sign until you look into it (delete the file to trust the new one):
    a program that moves your CSPR is the one thing a transaction check cannot read.
    """

    def __init__(self, path: Path):
        self.path = path

    def check(self, network: str, fingerprint: str) -> bool:
        """True if this fingerprint is new (now trusted). Raises TokenError if it changed."""
        try:
            known = json.loads(self.path.read_text())
        except (OSError, ValueError):
            known = {}
        if network not in known:
            known[network] = fingerprint
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(known, indent=2))
            return True
        if known[network] != fingerprint:
            raise TokenError(
                "Ghostminter's creation program is not the one this bot knows "
                f"(was {known[network][:12]}, now {fingerprint[:12]}). Nothing was signed. If you trust the change, "
                f"delete {self.path} and try again."
            )
        return False


async def ghostminter_config(network: str, http: httpx.AsyncClient) -> dict:
    try:
        response = await http.get(f"{GHOSTMINTER_API[network]}/config", timeout=20)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise TokenError("Could not read the Ghostminter configuration, try again in a moment") from exc


async def estimate(network: str, key: casper.CasperKey, request: TokenRequest, http: httpx.AsyncClient) -> dict:
    """What the creation will cost and what the wallet holds (for the confirmation message)"""
    config = await ghostminter_config(network, http)
    mint_cspr = Decimal(config["fees"]["mint"]) / casper.MOTES_PER_CSPR
    balance = await casper.get_balance_motes(casper.NODES[network], key.public_key_hex)
    return {
        "mint_fee_cspr": mint_cspr,
        "initial_buy_cspr": Decimal(request.initial_buy_cspr),
        "balance_cspr": Decimal(balance) / casper.MOTES_PER_CSPR,
    }


@dataclass(frozen=True)
class TokenResult:
    state: str  # succeeded | failed | timeout
    tx_hash: str
    detail: dict


async def create_token(
    client: TrappistClient,
    network: str,
    request: TokenRequest,
    notify: Notify,
    trust: TrustedPrograms,
    *,
    approve_fee=None,
    poll_seconds: float = 6.0,
    max_polls: int = 60,
) -> TokenResult:
    request = request.normalized()
    request.check()
    key = client.key

    config = await ghostminter_config(network, client.http)
    mint_motes = int(config["fees"]["mint"])
    minter = str(config["contracts"]["minter"]).lower()
    buy_motes = request.initial_buy_cspr * casper.MOTES_PER_CSPR
    graduation_motes = DEFAULT_GRADUATION_CSPR * casper.MOTES_PER_CSPR

    # Step 1: Upload the logo to Ghostminter (so they host it, not catbox)
    await notify("Uploading logo to Ghostminter...")
    try:
        logo_resp = await client.http.get(request.logo_url, timeout=60)
        if logo_resp.status_code == 200:
            upload_resp = await client.http.post(
                f"{GHOSTMINTER_API[network]}/create/upload-icon",
                files={"file": ("logo.jpg", logo_resp.content, "image/jpeg")},
                timeout=60,
            )
            if upload_resp.status_code == 200:
                uploaded_url = upload_resp.json().get("location")
                if uploaded_url:
                    log.info("Logo uploaded to Ghostminter: %s", uploaded_url)
                    request = TokenRequest(
                        request.name, request.symbol, request.description, uploaded_url,
                        request.initial_buy_cspr, request.project_uri,
                    )
    except Exception as exc:
        log.warning("Logo upload to Ghostminter failed, using original URL: %s", exc)

    # Step 2: Build the transaction via TrappistAI x402 (the working flow)
    await notify("Preparing the transaction...")
    answer = await client.create_token(
        network,
        {
            "name": request.name, "symbol": request.symbol, "description": request.description,
            "projectUri": request.project_uri, "logoUrl": request.logo_url,
            "initialBuy": str(request.initial_buy_cspr), "graduationThreshold": str(DEFAULT_GRADUATION_CSPR),
        },
        approve_fee,
    )
    if answer.get("serviceFee"):
        await notify(f"Service fee paid: {answer['serviceFee']['cspr']} CSPR (${answer['serviceFee']['usd']}).")

    # Step 3: Verify the transaction (same safety checks as before)
    try:
        fingerprint = casper.verify_creation_transaction(
            answer["transaction"], key=key, chain_name=casper.CHAIN_NAMES[network], minter_package=minter,
            max_payment_motes=mint_motes, name=request.name, symbol=request.symbol,
            description=request.description, project_uri=request.project_uri, icon_uri=answer.get("iconUri", request.logo_url),
            initial_buy_motes=buy_motes, graduation_motes=graduation_motes,
        )
    except casper.UnsafeTransaction as exc:
        log.warning("Refused to sign: %s", exc)
        raise TokenError(f"I did NOT sign: {exc}. Your wallet was not touched.") from exc
    if trust.check(network, fingerprint):
        await notify(f"First creation on {network}: I now remember Ghostminter's program ({fingerprint[:12]}).")

    tx_hash = answer["txHash"]
    signed = casper.sign_transaction(key, answer["transaction"])

    # Step 4: Send to the Casper node
    try:
        await casper.put_transaction(casper.NODES[network], signed)
    except casper.CasperError as exc:
        raise TokenError(f"The Casper node refused the transaction: {exc}") from exc

    explorer_url = f"https://{'cspr.live' if network == 'mainnet' else 'testnet.cspr.live'}/transaction/{tx_hash}"
    await notify(f"Transaction sent ({tx_hash[:12]}...). Waiting for the network...")

    status: dict = {}
    consecutive_errors = 0
    for poll_num in range(max_polls):
        await asyncio.sleep(poll_seconds)
        try:
            status = await client.token_status(network, tx_hash, request.symbol)
            consecutive_errors = 0
        except Exception as exc:  # a hiccup must not lose track of a transaction already sent
            consecutive_errors += 1
            log.warning("status check failed (%d): %s", consecutive_errors, type(exc).__name__)
            if consecutive_errors == 3:
                await notify("The status API is unreachable. The transaction is still on the network — I'll keep checking...")
            if consecutive_errors >= 10:
                # The API is down (e.g. Render not deployed): stop polling and tell the user
                await notify(
                    f"I can't reach the status API after {consecutive_errors} attempts. "
                    f"The transaction was sent and should be on the network.\n"
                    f"Check it here: {explorer_url}"
                )
                return TokenResult("timeout", tx_hash, {"explorerUrl": explorer_url, "state": "unknown"})
            continue
        if status.get("state") == "failed":
            return TokenResult("failed", tx_hash, status)
        if status.get("state") == "succeeded" and status.get("indexed"):
            return TokenResult("succeeded", tx_hash, status)
        # Progress notification every ~30s
        if poll_num > 0 and poll_num % 5 == 0:
            await notify(f"Still waiting for confirmation... ({poll_num * poll_seconds:.0f}s elapsed)")
    await notify(f"The transaction is taking longer than expected. Follow it here: {explorer_url}")
    return TokenResult("timeout", tx_hash, {"explorerUrl": explorer_url, **status})
