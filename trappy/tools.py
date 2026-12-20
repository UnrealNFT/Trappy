"""What the LLM can do, and the one rule that matters: it can PREPARE a token, but only the human can confirm it.

Each tool returns a small dict that is given back to the LLM. Errors are returned (not raised) so the model can
explain them in plain words.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Callable, Protocol

from . import casper, token_flow, website, x402
from .brain import LLMError
from .config import Settings
from .token_flow import TokenError, TokenRequest, TrustedPrograms
from .trappist import TrappistClient, TrappistError

log = logging.getLogger(__name__)

CONFIRMATION_TTL_SECONDS = 15 * 60
EXPECTED_ERRORS = (TokenError, TrappistError, x402.PaymentError, casper.CasperError, website.WebsiteError, LLMError)


class Chat(Protocol):
    """Where the answers go (Telegram in the bot, a fake in the tests)"""

    async def say(self, text: str) -> None: ...

    async def photo(self, url: str, caption: str = "") -> None: ...

    async def document(self, path: Path, caption: str = "") -> None: ...

    async def ask_confirmation(self, pending: "Pending") -> None: ...

    async def ask_logo_approval(self, pending_logo: "PendingLogo", cost_usd: float) -> None: ...

    async def status(self, text: str) -> None: ...

    async def ask_save(self, asset_kind: str, asset_url: str) -> None: ...


@dataclass
class Pending:
    """A token creation waiting for the human's button"""

    id: str
    chat_id: int
    user_id: int
    network: str
    request: TokenRequest
    summary: str
    created: float


@dataclass
class PendingLogo:
    """A generated logo waiting for the human's approval (or regeneration)"""

    id: str
    chat_id: int
    user_id: int
    prompt: str
    url: str
    created: float


@dataclass
class PendingTransfer:
    """A CSPR transfer waiting for the human's button confirmation"""

    id: str
    chat_id: int
    user_id: int
    network: str
    recipient: str
    amount_cspr: float
    deploy_hash: str
    created: float


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "generate_image",
            "description": "Generate an image or a logo with AI and send it to the user. Costs about $0.01, paid automatically.",
            "parameters": {
                "type": "object",
                "properties": {"prompt": {"type": "string", "description": "What the image should show, in English for best results"}},
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_image",
            "description": (
                "Edit an existing image with AI (FLUX Kontext Dev). Give the image URL and a prompt describing "
                "what to change. Costs about $0.03, paid automatically. Use this to modify a logo, change colors, "
                "add elements, or transform an image the user already has."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "image_url": {"type": "string", "description": "The https URL of the image to edit"},
                    "prompt": {"type": "string", "description": "What to change or add to the image, in English for best results"},
                },
                "required": ["image_url", "prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remove_background",
            "description": (
                "Remove the background of an image (returns a transparent PNG). Costs about $0.015, paid automatically. "
                "NEVER call this automatically. Only call it when the user EXPLICITLY asks to remove the background "
                "or to make a transparent PNG. If you are unsure, ASK the user first."
            ),
            "parameters": {
                "type": "object",
                "properties": {"image_url": {"type": "string", "description": "The https URL of the image to clean up"}},
                "required": ["image_url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_music",
            "description": (
                "Generate a full song with AI (HeartMuLa or MiniMax 2.5 HD). Costs about $0.35, paid automatically. "
                "Returns a job_id: poll it with check_job until status is 'completed', then send the MP3 URL to the user. "
                "Use 'lyrics' for a song with vocals, or leave empty for instrumental. "
                "'tags' sets the musical style (e.g. 'trap, dark, energetic'). "
                "'quality': 'hm' for HeartMuLa (faster) or 'minimax' for MiniMax 2.5 HD (higher quality)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "lyrics": {"type": "string", "description": "Lyrics for the song (empty = instrumental)"},
                    "tags": {"type": "string", "description": "Musical style tags (e.g. 'trap, dark, energetic')"},
                    "quality": {"type": "string", "enum": ["hm", "minimax"], "description": "hm = HeartMuLa, minimax = MiniMax 2.5 HD"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_3d",
            "description": (
                "Generate a 3D model (GLB) from an image with AI (Hunyuan 3D or Tripo3D). "
                "Costs about $0.50 without texture or $0.75 with texture, paid automatically. "
                "Returns a job_id: poll it with check_job until status is 'completed', then send the GLB URL to the user."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "image_url": {"type": "string", "description": "The https URL of the image to convert to 3D"},
                    "with_texture": {"type": "boolean", "description": "True for full color texture ($0.75), False for geometry only ($0.50)"},
                },
                "required": ["image_url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_video",
            "description": (
                "Generate a video with AI (ByteDance Seedance 1.5 Pro). Text-to-video or image-to-video. "
                "Costs about $0.50 for 5s or $1.00 for 10s, paid automatically. "
                "Returns a job_id: poll it with check_job until status is 'completed', then send the MP4 URL to the user. "
                "Audio is included at no extra cost."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "prompt": {"type": "string", "description": "Describe the video scene"},
                    "image_url": {"type": "string", "description": "Optional: https URL of an image for image-to-video"},
                    "duration": {"type": "integer", "enum": [5, 10], "description": "5 or 10 seconds"},
                    "aspect_ratio": {"type": "string", "enum": ["16:9", "9:16", "1:1"], "description": "16:9 (landscape), 9:16 (portrait), 1:1 (square)"},
                    "audio": {"type": "boolean", "description": "Include soundtrack (same price, default true)"},
                },
                "required": ["prompt"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "tts",
            "description": (
                "Convert text to speech with AI (Edge TTS). Costs about $0.005, paid automatically. "
                "Returns a base64 MP3 audio that is sent as a voice note to the user. "
                "Use this when the user asks to hear text spoken aloud."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The text to speak (max 2000 chars)"},
                    "voice": {"type": "string", "description": "Optional: 'fr-female', 'fr-male', 'en-female', 'en-male', or omit for auto-detect"},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_job",
            "description": (
                "Check the status of a music, 3D or video generation job. "
                "Returns {status: 'pending'|'completed'|'failed', result: {url}, error}. "
                "When status is 'completed', result.url is the file URL (MP3, GLB or MP4). "
                "Poll every 10-15 seconds until completed."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "string", "description": "The job_id returned by generate_music, generate_3d or generate_video"},
                },
                "required": ["job_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "prepare_token",
            "description": (
                "Prepare the creation of a Casper token on Ghostminter. It does NOT create anything: it shows the user a "
                "summary with a confirm button. Call it once you have name, symbol, description and a logo."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Token name, at least 3 characters"},
                    "symbol": {"type": "string", "description": "Ticker, 3 to 8 letters or digits"},
                    "description": {"type": "string", "description": "10 to 280 characters"},
                    "logo_prompt": {"type": "string", "description": "Describe the logo: it will be generated (paid automatically)"},
                    "logo_url": {"type": "string", "description": "An https image URL to use as logo instead"},
                    "initial_buy_cspr": {"type": "integer", "description": "CSPR the creator buys at launch, minimum 1000 (default 1000)"},
                    "project_url": {"type": "string", "description": "Website or Telegram link (optional)"},
                },
                "required": ["name", "symbol", "description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wallet_info",
            "description": "Show the wallet address and its CSPR balance on the current network.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_website",
            "description": (
                "Write a simple static website (one HTML page with CSS, no JavaScript) and send the file to the user. "
                "It is free but NOT online yet: use publish_website for that. Put everything the page needs in "
                "'instructions': theme, sections, texts, colors and the exact image/link URLs to use (logo URL, "
                "token page). Set modify=true to change the current site instead of starting a new one."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "instructions": {"type": "string", "description": "What the page should contain and look like"},
                    "modify": {"type": "boolean", "description": "Change the existing site instead of a new one"},
                },
                "required": ["instructions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "publish_website",
            "description": (
                "Put the current website online for free on ship.page and return its public link. No API key needed. "
                "Only when the user asks to publish it. Each publish gives a new link."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for current information (news, prices, trends, facts). "
                "Use this when the user asks about something recent or when you need up-to-date information. "
                "Returns snippets and page content from the top results."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The search query (in English for best results)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browse_page",
            "description": "Visit a specific URL with a headless browser (JS rendered) and return the page content. Use this to read an article, check a token page, or extract info from any public URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The https URL to visit"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "screenshot_page",
            "description": "Take a screenshot of any public URL with a headless browser (JS rendered). Use this to capture what a website looks like, check a token page visually, or show the user a preview of a site. Returns a PNG file sent to the user.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The https URL to screenshot"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_account_info",
            "description": "Get on-chain info about a Casper account on BOTH mainnet and testnet: balance, nonce (number of transactions sent), named keys. The nonce tells you how active a wallet is. Compare networks to see where the wallet is really used. Accepts both 01 (Ed25519) and 02 (secp256k1) public keys.",
            "parameters": {
                "type": "object",
                "properties": {
                    "public_key_hex": {"type": "string", "description": "The account public key (01... for Ed25519 or 02... for secp256k1). If omitted, uses the bot wallet."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_latest_block",
            "description": "Get the latest block on the Casper blockchain: height, hash, timestamp, era. Use this to see the current state of the network on mainnet and testnet.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_token_info",
            "description": "Get on-chain info about a CEP-18 token from its contract hash on BOTH mainnet and testnet: name, symbol, total supply, decimals.",
            "parameters": {
                "type": "object",
                "properties": {
                    "token_hash": {"type": "string", "description": "The token contract hash (hash-abc... or abc...)"},
                },
                "required": ["token_hash"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cspr_price",
            "description": "Get the current Casper (CSPR) price in USD and other currencies, plus 24h change. Use this when the user asks about CSPR price or market data.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_token_holders",
            "description": "Get the list of holders for a CEP-18 token on Casper. Returns each holder's address and balance. Use this to see who owns a token.",
            "parameters": {
                "type": "object",
                "properties": {
                    "token_hash": {"type": "string", "description": "The token contract hash (hash-abc... or abc...)"},
                    "network": {"type": "string", "description": "mainnet or testnet (default: current network)"},
                },
                "required": ["token_hash"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_token",
            "description": (
                "Find a token on Ghostminter by its symbol (ticker). Use this AFTER the user signs a token creation "
                "in the Mini App to get the contract hash, Ghostminter page URL, and market cap. "
                "Returns the token's contract hash, Ghostminter URL, and market cap. "
                "Use the Ghostminter URL to update the website's 'Buy' button."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "The token symbol/ticker (e.g. GAGANA)"},
                    "network": {"type": "string", "enum": ["testnet", "mainnet"], "description": "The network to search on (default: current network)"},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "transfer_cspr",
            "description": (
                "Prepare a CSPR transfer from the bot's wallet to another Casper address. "
                "The transfer is NOT executed immediately — it creates a pending transfer that the user must confirm "
                "with a button (like token creation). The user sees the recipient address and amount before confirming. "
                "Use this when the user asks to send CSPR to someone. "
                "The recipient must be a valid Casper public key (01... for Ed25519 or 02... for secp256k1)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "recipient": {"type": "string", "description": "The recipient's Casper public key (01... or 02...)"},
                    "amount_cspr": {"type": "number", "description": "The amount of CSPR to send (e.g. 5.0 for 5 CSPR)"},
                },
                "required": ["recipient", "amount_cspr"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "track_deploy",
            "description": (
                "Check the status of a Casper deploy (transaction) by its deploy hash. "
                "Returns the execution result: pending, executed, or failed, plus the cost in CSPR. "
                "Use this after a transfer or token creation to check if it went through."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "deploy_hash": {"type": "string", "description": "The deploy hash (hex string, with or without 'hash-' prefix)"},
                    "network": {"type": "string", "enum": ["testnet", "mainnet"], "description": "The network to check on (default: current network)"},
                },
                "required": ["deploy_hash"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_tweets",
            "description": (
                "Get recent tweets from a Twitter/X account using the fxtwitter API (free, no API key needed). "
                "Returns tweet text, author, stats (likes, retweets, views), media URLs, and dates. "
                "Use this when the user asks to read tweets, check a Twitter account, or see what someone posted."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "username": {"type": "string", "description": "The Twitter/X username without @ (e.g. ScreenerLand, CasperNetwork)"},
                    "count": {"type": "integer", "description": "Number of tweets to fetch (default 5, max 20)"},
                },
                "required": ["username"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_assets",
            "description": (
                "List all assets (logo, video, music, 3D model, edited image) already generated in this conversation. "
                "Use this BEFORE generating a new asset to avoid duplicates — if the asset already exists, use its URL "
                "instead of generating again. Also use this when writing a website to get the URLs to embed."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "current_network",
            "description": (
                "Check which network (testnet or mainnet) is currently selected for this chat. "
                "Tokens are created on the current network. ALWAYS call this BEFORE prepare_token "
                "to make sure you are on the right network. If the user asked for testnet and you are "
                "on mainnet, call switch_network to change."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "switch_network",
            "description": (
                "Switch the current network for this chat to testnet or mainnet. "
                "testnet = free training CSPR, safe for testing. "
                "mainnet = REAL CSPR, real money. "
                "Use this when the user asks to switch, or when you need to be on a specific network "
                "before creating a token."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "network": {"type": "string", "enum": ["testnet", "mainnet"], "description": "The network to switch to"},
                },
                "required": ["network"],
            },
        },
    },
]


def _cspr(value) -> str:
    return f"{Decimal(value):,.2f}".rstrip("0").rstrip(".")


class Toolbox:
    def __init__(self, settings: Settings, key: casper.CasperKey, client: TrappistClient, trust: TrustedPrograms,
                 network_of: Callable[[int], str], clock: Callable[[], float] = time.time, llm=None,
                 network_setter: Callable[[int, str], None] = None):
        self.settings = settings
        self.key = key
        self.client = client
        self.trust = trust
        self.network_of = network_of
        self.network_setter = network_setter  # set network for a chat (or None if not available)
        self.clock = clock
        self.llm = llm  # writes the websites
        self.sites = website.SiteStore(settings.data_dir / "sites")
        self._assets_path: Path = settings.data_dir / "assets.json"
        self.pending: dict[str, Pending] = {}
        self.pending_logos: dict[str, PendingLogo] = {}
        self.pending_transfers: dict[str, PendingTransfer] = {}
        self.active_jobs: dict[int, list] = {}  # chat_id → [{job_id, kind, started_at}]
        self.delivered_jobs: dict[int, list] = {}  # chat_id → [{kind, url, delivered_at}]
        self.assets: dict[int, dict] = {}  # chat_id → {"logo": url, "video": url, "music": url, ...}
        self._load_assets()
        self.MAX_JOBS_PER_CHAT = 3
        self.JOB_POLL_INTERVAL = 60  # seconds
        self.JOB_MAX_WAIT = 15 * 60  # 15 minutes max

    # --- called by the LLM -------------------------------------------------------------------------------
    async def run(self, name: str, args: dict, *, chat_id: int, user_id: int, chat: Chat) -> dict:
        handler = {"generate_image": self._generate_image, "edit_image": self._edit_image,
                   "remove_background": self._remove_background,
                   "generate_music": self._generate_music, "generate_3d": self._generate_3d,
                   "generate_video": self._generate_video, "tts": self._tts,
                   "check_job": self._check_job, "list_assets": self._list_assets,
                   "prepare_token": self._prepare_token,
                   "current_network": self._current_network,
                   "switch_network": self._switch_network,
                   "wallet_info": self._wallet_info, "write_website": self._write_website,
                   "publish_website": self._publish_website, "web_search": self._web_search,
                   "browse_page": self._browse_page,
                   "screenshot_page": self._screenshot_page,
                   "get_account_info": self._get_account_info,
                   "get_latest_block": self._get_latest_block,
                   "get_token_info": self._get_token_info,
                   "get_cspr_price": self._get_cspr_price,
                   "get_token_holders": self._get_token_holders,
                   "find_token": self._find_token,
                   "transfer_cspr": self._transfer_cspr,
                   "track_deploy": self._track_deploy,
                   "get_tweets": self._get_tweets}.get(name)
        if handler is None:
            return {"error": f"Unknown tool {name}"}
        try:
            return await handler(args, chat_id, user_id, chat)
        except EXPECTED_ERRORS as exc:
            return {"error": str(exc)}
        except Exception:  # never leak internals to the model or the user
            log.exception("tool %s failed", name)
            return {"error": "Unexpected error, nothing was lost. Please try again."}

    async def _write_website(self, args, chat_id, user_id, chat) -> dict:
        instructions = str(args.get("instructions", "")).strip()
        if len(instructions) < 10:
            return {"error": "Describe the website: theme, sections and texts"}
        current = self.sites.load(chat_id)
        modify = bool(args.get("modify")) and current is not None
        html = await website.write_page(self.llm, instructions, current.html if modify else None)
        # Verify the HTML is valid and not empty
        if not html or len(html.strip()) < 200:
            return {"error": "The generated HTML is too short or empty. Please try again with more details."}
        if "<body" not in html.lower() or "</body>" not in html.lower():
            return {"error": "The generated HTML is missing a body tag. Please try again."}
        # Save the site
        path = self.sites.save(chat_id, website.Site(html, current.url, current.netlify_site_id) if modify
                               else website.Site(html))
        # Store the HTML content as an asset so it's saved in sessions
        self.store_asset(chat_id, "website_html", html[:5000])  # first 5000 chars for context
        if current and current.url:
            self.store_asset(chat_id, "website", current.url)
        # Create a ZIP with a folder containing index.html (for Netlify Drop)
        import zipfile as _zip
        import tempfile as _temp
        zip_path = _temp.NamedTemporaryFile(suffix=".zip", delete=False).name
        site_name = f"trappy-site-{chat_id}"
        with _zip.ZipFile(zip_path, "w", _zip.ZIP_DEFLATED) as zf:
            zf.writestr(f"{site_name}/index.html", html)
        # Send the HTML + ZIP with Approve/Regenerate/Publish buttons
        if hasattr(chat, 'ask_website_approval'):
            await chat.ask_website_approval(chat_id, str(path), zip_path)
        else:
            await chat.document(path, "Your website (open it in a browser).")
            await chat.document(zip_path, "📦 ZIP (drag to Netlify Drop to publish). Say 'publie' to put it online.")
        return {"sent_to_user": True, "bytes": len(html.encode()), "online": bool(modify and current.url),
                "note": "Not published yet. The user sees Approve/Regenerate/Publish buttons. Wait for their choice."}

    async def _publish_website(self, args, chat_id, user_id, chat) -> dict:
        site = self.sites.load(chat_id)
        if site is None:
            return {"error": "There is no website yet: write one first"}
        title = re.search(r"<title>(.*?)</title>", site.html, re.S | re.I)
        published = await website.ShipPage(self.client.http).publish(
            site, title.group(1).strip() if title else "")
        self.sites.save(chat_id, published)
        # Store the website URL as an asset so the LLM remembers it
        self.store_asset(chat_id, "website", published.url)
        claim_msg = f"Your website is online: {published.url}"
        if published.claim_token:
            claim_msg += f"\nOwnership token: {published.claim_token}\nKeep it to claim the site later on ship.page."
        await chat.say(claim_msg)
        return {"url": published.url, "claim_token": published.claim_token,
                "note": "Already sent to the user. The URL is stored in assets. Use it for the token project_url."}

    async def _generate_image(self, args, chat_id, user_id, chat) -> dict:
        prompt = str(args.get("prompt", "")).strip()
        if len(prompt) < 3:
            return {"error": "Describe the image (at least a few words)"}
        image = await self.client.generate_image(prompt)
        pending = PendingLogo(uuid.uuid4().hex[:12], chat_id, user_id, prompt, image.url, self.clock())
        self.pending_logos[pending.id] = pending
        await chat.ask_logo_approval(pending, image.cost_usd)
        return {"sent_to_user": True, "url": image.url, "paid_usd": image.cost_usd, "payment_tx": image.payment_tx,
                "note": "The user sees Approve / Regenerate buttons. Wait for their choice. Payment tx: " + image.payment_tx}

    async def _edit_image(self, args, chat_id, user_id, chat) -> dict:
        image_url = str(args.get("image_url", "")).strip()
        prompt = str(args.get("prompt", "")).strip()
        if not image_url.startswith("https://"):
            return {"error": "Give the https URL of the image to edit"}
        if len(prompt) < 3:
            return {"error": "Describe what to change (at least a few words)"}
        try:
            image = await self.client.edit_image(image_url, prompt)
        except TrappistError as exc:
            return {"error": str(exc)}
        self.store_asset(chat_id, "edited_image", image.url)
        # Re-upload to catbox for permanent URL
        asyncio.create_task(self._reupload_asset(chat_id, "edited_image", image.url, "edited_image", chat))
        await chat.photo(image.url, f"Edited image (paid ${image.cost_usd:.2f} with x402)\nDoes it look good?")
        return {"url": image.url, "paid_usd": image.cost_usd, "payment_tx": image.payment_tx, "sent_to_user": True,
                "note": "The edited image was sent to the user. Payment tx: " + image.payment_tx}

    async def _remove_background(self, args, chat_id, user_id, chat) -> dict:
        image_url = str(args.get("image_url", "")).strip()
        if not image_url.startswith("https://"):
            return {"error": "Give the https URL of the image to clean up"}
        result = await self.client.remove_background(image_url)
        self.store_asset(chat_id, "no_bg_image", result.url)
        # Re-upload to catbox for permanent URL
        asyncio.create_task(self._reupload_asset(chat_id, "no_bg_image", result.url, "no_bg_image", chat))
        # Download the transparent PNG and send it as a document (Telegram puts a black bg on transparent photos)
        try:
            png_resp = await self.client.http.get(result.url, timeout=30)
            if png_resp.status_code == 200:
                png_path = self.settings.data_dir / f"logo_nobg_{int(self.clock())}.png"
                png_path.parent.mkdir(parents=True, exist_ok=True)
                png_path.write_bytes(png_resp.content)
                await chat.document(png_path, f"Background removed (paid ${result.cost_usd:.2f} with x402)")
            else:
                await chat.photo(result.url, f"Background removed (paid ${result.cost_usd:.2f} with x402)")
        except Exception:
            await chat.photo(result.url, f"Background removed (paid ${result.cost_usd:.2f} with x402)")
        return {"sent_to_user": True, "url": result.url, "paid_usd": result.cost_usd, "payment_tx": result.payment_tx}

    def _job_count(self, chat_id: int) -> int:
        """How many background jobs are running for this chat."""
        return len(self.active_jobs.get(chat_id, []))

    def _has_job_kind(self, chat_id: int, kind: str) -> bool:
        """Check if a job of the given kind is already running for this chat."""
        return any(j["kind"].startswith(kind) for j in self.active_jobs.get(chat_id, []))

    def _add_job(self, chat_id: int, job_id: str, kind: str) -> None:
        self.active_jobs.setdefault(chat_id, []).append({"job_id": job_id, "kind": kind, "started_at": self.clock()})

    def _remove_job(self, chat_id: int, job_id: str) -> None:
        self.active_jobs[chat_id] = [j for j in self.active_jobs.get(chat_id, []) if j["job_id"] != job_id]
        if not self.active_jobs[chat_id]:
            self.active_jobs.pop(chat_id, None)

    async def _poll_and_deliver(self, job_id: str, chat_id: int, chat: Chat, kind: str, cost_usd: float) -> None:
        """Background: poll every 60s, send result when done, remove from queue."""
        import asyncio as _aio
        log.info("poll_and_deliver started: job=%s kind=%s chat=%s", job_id, kind, chat_id)
        max_polls = self.JOB_MAX_WAIT // self.JOB_POLL_INTERVAL  # 15 polls × 60s = 15 min
        for i in range(max_polls):
            await _aio.sleep(self.JOB_POLL_INTERVAL)
            try:
                result = await self.client.poll_job(job_id)
                log.info("poll %d/%d job=%s status=%s", i+1, max_polls, job_id, result.get("status", "unknown"))
            except Exception as exc:
                log.warning("poll %d/%d job=%s error=%s", i+1, max_polls, job_id, exc)
                continue
            status = result.get("status", "unknown")
            if status == "completed":
                url = result.get("result", {}).get("url", "")
                await chat.say(f"✅ Your {kind} is ready: {url}")
                # Store the temporary URL immediately so the LLM can use it
                asset_key = "music" if kind.startswith("music") else "video" if kind.startswith("video") else "3d" if kind.startswith("3D") else kind
                self.store_asset(chat_id, asset_key, url)
                self.delivered_jobs.setdefault(chat_id, []).append(
                    {"kind": kind, "url": url, "delivered_at": self.clock()})
                self._remove_job(chat_id, job_id)
                # Re-upload to catbox.moe in the background for a permanent URL
                asyncio.create_task(self._reupload_asset(chat_id, asset_key, url, kind, chat))
                return
            if status == "failed":
                error = result.get("error", "Generation failed")
                await chat.say(f"❌ {kind} generation failed: {error}")
                self._remove_job(chat_id, job_id)
                return
        await chat.say(f"⏳ {kind} timed out (15 min). Try again.")
        self._remove_job(chat_id, job_id)

    def pop_delivered(self, chat_id: int) -> list:
        """Return and clear delivered background jobs for this chat."""
        return self.delivered_jobs.pop(chat_id, [])

    async def _reupload_asset(self, chat_id: int, asset_key: str, temp_url: str, kind: str, chat: Chat = None) -> None:
        """Re-upload a temporary asset (WaveSpeed CloudFront) to catbox.moe for a permanent URL.
        Updates the stored asset with the permanent URL when done."""
        try:
            permanent_url = await self.client.reupload_permanent(temp_url)
            if permanent_url != temp_url:
                self.store_asset(chat_id, asset_key, permanent_url)
                log.info("asset re-uploaded: %s → %s (kind=%s)", temp_url[:60], permanent_url[:60], kind)
                if chat:
                    await chat.say(f"📦 {kind} saved permanently: {permanent_url}")
                    await chat.ask_save(kind, permanent_url)
            else:
                log.warning("asset re-upload failed, keeping temp URL: %s", temp_url[:60])
                if chat:
                    await chat.ask_save(kind, temp_url)
        except Exception as exc:
            log.warning("asset re-upload error: %s", exc)
            if chat:
                await chat.ask_save(kind, temp_url)

    def store_asset(self, chat_id: int, kind: str, url: str) -> None:
        """Store an asset URL (logo, video, music, etc.) for this chat."""
        if chat_id not in self.assets:
            self.assets[chat_id] = {}
        self.assets[chat_id][kind] = url
        self._save_assets()

    def get_assets(self, chat_id: int) -> dict:
        """Get all stored assets for this chat."""
        return self.assets.get(chat_id, {})

    def _load_assets(self) -> None:
        """Load persisted assets from disk so they survive restarts."""
        try:
            raw = json.loads(self._assets_path.read_text(encoding="utf-8"))
            self.assets = {int(k): v for k, v in raw.items()}
        except (OSError, ValueError):
            self.assets = {}

    def _save_assets(self) -> None:
        """Persist assets to disk."""
        try:
            self._assets_path.parent.mkdir(parents=True, exist_ok=True)
            self._assets_path.write_text(
                json.dumps({str(k): v for k, v in self.assets.items()}, ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
        except OSError as exc:
            log.warning("could not persist assets: %s", exc)

    async def _generate_music(self, args, chat_id, user_id, chat) -> dict:
        if self._has_job_kind(chat_id, "music"):
            return {"status": "already_running",
                    "note": "A music generation is already running in the background. Tell the user to wait for it. Do NOT call generate_music again."}
        if self._job_count(chat_id) >= self.MAX_JOBS_PER_CHAT:
            kinds = ", ".join(j["kind"] for j in self.active_jobs.get(chat_id, []))
            return {"error": f"{self.MAX_JOBS_PER_CHAT} generations already running ({kinds}). Wait for one to finish."}
        lyrics = str(args.get("lyrics", "")).strip()
        tags = str(args.get("tags", "electronic, dark, cinematic")).strip()
        quality = str(args.get("quality", "hm")).strip()
        if quality not in ("hm", "minimax"):
            return {"error": "quality must be 'hm' (HeartMuLa) or 'minimax' (MiniMax 2.5 HD)"}
        try:
            job = await self.client.generate_music(lyrics=lyrics, tags=tags, quality=quality)
        except TrappistError as exc:
            log.error("generate_music failed: %s", exc)
            return {"error": str(exc)}
        log.info("music job started: job_id=%s cost=$%s", job.job_id, job.cost_usd)
        if not job.job_id:
            log.error("music job_id is empty! full response: %s", job)
            return {"error": "Music generation started but no job_id returned. Cannot poll."}
        self._add_job(chat_id, job.job_id, "music")
        asyncio.create_task(self._poll_and_deliver(job.job_id, chat_id, chat, "music", job.cost_usd))
        return {"status": "started", "paid_usd": job.cost_usd, "payment_tx": job.payment_tx,
                "note": "Music is generating in the background (2-10 min). Tell the user it's started and you'll notify them when ready. Payment tx: " + job.payment_tx}

    async def _generate_3d(self, args, chat_id, user_id, chat) -> dict:
        if self._has_job_kind(chat_id, "3D"):
            return {"status": "already_running",
                    "note": "A 3D generation is already running in the background. Tell the user to wait for it. Do NOT call generate_3d again."}
        if self._job_count(chat_id) >= self.MAX_JOBS_PER_CHAT:
            kinds = ", ".join(j["kind"] for j in self.active_jobs.get(chat_id, []))
            return {"error": f"{self.MAX_JOBS_PER_CHAT} generations already running ({kinds}). Wait for one to finish."}
        image_url = str(args.get("image_url", "")).strip()
        if not image_url.startswith("https://"):
            return {"error": "Give the https URL of the image to convert to 3D"}
        with_texture = bool(args.get("with_texture", False))
        try:
            job = await self.client.generate_3d(image_url=image_url, with_texture=with_texture)
        except TrappistError as exc:
            return {"error": str(exc)}
        self._add_job(chat_id, job.job_id, "3D model")
        asyncio.create_task(self._poll_and_deliver(job.job_id, chat_id, chat, "3D model", job.cost_usd))
        return {"status": "started", "paid_usd": job.cost_usd, "payment_tx": job.payment_tx,
                "note": "3D model is generating in the background (2-10 min). Tell the user it's started and you'll notify them when ready. Payment tx: " + job.payment_tx}

    async def _generate_video(self, args, chat_id, user_id, chat) -> dict:
        if self._has_job_kind(chat_id, "video"):
            return {"status": "already_running",
                    "note": "A video generation is already running in the background. Tell the user to wait for it. Do NOT call generate_video again."}
        if self._job_count(chat_id) >= self.MAX_JOBS_PER_CHAT:
            kinds = ", ".join(j["kind"] for j in self.active_jobs.get(chat_id, []))
            return {"error": f"{self.MAX_JOBS_PER_CHAT} generations already running ({kinds}). Wait for one to finish."}
        prompt = str(args.get("prompt", "")).strip()
        if len(prompt) < 3:
            return {"error": "Describe the video scene (at least a few words)"}
        image_url = str(args.get("image_url", "")).strip()
        duration = int(args.get("duration", 5))
        if duration not in (5, 10):
            return {"error": "duration must be 5 or 10 seconds"}
        aspect = str(args.get("aspect_ratio", "16:9")).strip()
        if aspect not in ("16:9", "9:16", "1:1"):
            return {"error": "aspect_ratio must be 16:9, 9:16 or 1:1"}
        audio = bool(args.get("audio", True))
        try:
            job = await self.client.generate_video(
                prompt=prompt, image_url=image_url, duration=duration,
                aspect_ratio=aspect, audio=audio,
            )
        except TrappistError as exc:
            log.error("generate_video failed: %s", exc)
            return {"error": str(exc)}
        log.info("video job started: job_id=%s cost=$%s", job.job_id, job.cost_usd)
        if not job.job_id:
            log.error("video job_id is empty! full response: %s", job)
            return {"error": "Video generation started but no job_id returned. Cannot poll."}
        self._add_job(chat_id, job.job_id, f"video ({duration}s)")
        asyncio.create_task(self._poll_and_deliver(job.job_id, chat_id, chat, "video", job.cost_usd))
        return {"status": "started", "paid_usd": job.cost_usd, "payment_tx": job.payment_tx,
                "note": "Video is generating in the background (2-10 min). Tell the user it's started and you'll notify them when ready. Payment tx: " + job.payment_tx}

    async def _tts(self, args, chat_id, user_id, chat) -> dict:
        text = str(args.get("text", "")).strip()
        if not text or len(text) > 2000:
            return {"error": "Give the text to speak (1-2000 characters)"}
        voice = str(args.get("voice", "")).strip()
        try:
            result = await self.client.tts(text=text, voice=voice)
        except TrappistError as exc:
            return {"error": str(exc)}
        # Send as a voice note (base64 MP3 → file → Telegram)
        import base64 as _b64
        try:
            audio_bytes = _b64.b64decode(result.audio_b64)
            audio_path = self.settings.data_dir / f"tts_{int(self.clock())}.mp3"
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            audio_path.write_bytes(audio_bytes)
            await chat.document(audio_path, f"🎙 Voice note (paid ${result.cost_usd:.2f} with x402)")
        except Exception:
            return {"error": "TTS generated but could not send the audio file"}
        # Re-upload to catbox.moe for a permanent URL
        try:
            permanent_url = await self.client.reupload_permanent_bytes(audio_bytes, ".mp3")
            self.store_asset(chat_id, "tts", permanent_url)
            return {"sent_to_user": True, "paid_usd": result.cost_usd, "payment_tx": result.payment_tx, "voice": result.voice,
                    "url": permanent_url,
                    "note": f"Voice note saved at {permanent_url}. Payment tx: " + result.payment_tx}
        except Exception:
            return {"sent_to_user": True, "paid_usd": result.cost_usd, "payment_tx": result.payment_tx, "voice": result.voice}

    async def _check_job(self, args, chat_id, user_id, chat) -> dict:
        job_id = str(args.get("job_id", "")).strip()
        if not job_id:
            return {"error": "Give the job_id returned by generate_music, generate_3d or generate_video"}
        result = await self.client.poll_job(job_id)
        status = result.get("status", "unknown")
        if status == "completed":
            url = result.get("result", {}).get("url", "")
            await chat.status(f"✅ Generation completed: {url}")
            return {"status": "completed", "url": url,
                    "note": f"The file is ready at {url}. Use this URL in the website HTML (e.g. <video src='{url}'> or <audio src='{url}'>). Send the URL to the user too."}
        elif status == "failed":
            return {"status": "failed", "error": result.get("error", "Generation failed")}
        else:
            return {"status": "pending", "job_id": job_id,
                    "note": "Still generating. Wait and call check_job again in 10-15 seconds with the same job_id."}

    async def _list_assets(self, args, chat_id, user_id, chat) -> dict:
        assets = self.get_assets(chat_id)
        if not assets:
            return {"assets": {}, "note": "No assets generated yet in this conversation."}
        return {"assets": assets,
                "note": "These are the assets already generated. Use their URLs in the website instead of generating new ones."}

    async def _current_network(self, args, chat_id, user_id, chat) -> dict:
        network = self.network_of(chat_id)
        return {"network": network,
                "note": f"Currently on {network}. Tokens will be created on {network}. "
                        f"{'REAL CSPR will be spent.' if network == 'mainnet' else 'Free test CSPR, safe for testing.'}"}

    async def _switch_network(self, args, chat_id, user_id, chat) -> dict:
        network = str(args.get("network", "")).strip().lower()
        if network not in ("testnet", "mainnet"):
            return {"error": "network must be 'testnet' or 'mainnet'"}
        if self.network_setter is None:
            return {"error": "Cannot switch network from here. Use /network command in Telegram."}
        self.network_setter(chat_id, network)
        await chat.say(f"🌐 Network switched to {network}." + (" REAL CSPR will be spent." if network == "mainnet" else ""))
        return {"network": network, "switched": True,
                "note": f"Network is now {network}. You can proceed with prepare_token on {network}."}

    async def _wallet_info(self, args, chat_id, user_id, chat) -> dict:
        network = self.network_of(chat_id)
        balance = await casper.get_balance_motes(casper.NODES[network], self.key.public_key_hex)
        return {"address": self.key.public_key_hex, "network": network,
                "balance_cspr": _cspr(Decimal(balance) / casper.MOTES_PER_CSPR)}

    async def _prepare_token(self, args, chat_id, user_id, chat) -> dict:
        network = self.network_of(chat_id)
        try:
            buy = int(Decimal(str(args.get("initial_buy_cspr") or token_flow.MIN_INITIAL_BUY_CSPR)))
        except (InvalidOperation, ValueError):
            return {"error": "initial_buy_cspr must be a whole number of CSPR"}
        logo_url, logo_prompt = str(args.get("logo_url") or "").strip(), str(args.get("logo_prompt") or "").strip()
        if not logo_url and not logo_prompt:
            return {"error": "Ask the user for a logo: describe it (logo_prompt) or give an https image URL (logo_url)"}

        # Use the site already published for this chat (if any) instead of the generic trappist.land default.
        # The LLM may still pass project_url explicitly to override it.
        project_url = str(args.get("project_url") or "").strip()
        if not project_url:
            site = self.sites.load(chat_id)
            if site is not None and site.url:
                project_url = site.url
        if not project_url:
            # Check if we have a website URL stored as an asset
            assets = self.get_assets(chat_id)
            if "website" in assets:
                project_url = assets["website"]
        if not project_url:
            return {"error": "No website link found. Either publish a website first (publish_website), "
                             "or provide a project_url (the website or Telegram link for the token)."}
        request = TokenRequest(
            name=str(args.get("name", "")), symbol=str(args.get("symbol", "")),
            description=str(args.get("description", "")), logo_url=logo_url or "https://logo.pending",
            initial_buy_cspr=buy, project_uri=project_url,
        ).normalized()
        request.check()  # cheap checks first: nothing is paid for an invalid request

        if not logo_url:
            image = await self.client.generate_image(logo_prompt)
            await chat.photo(image.url, f"Logo (paid ${image.cost_usd:.2f} with x402)")
            request = replace(request, logo_url=image.url)

        cost = await token_flow.estimate(network, self.key, request, self.client.http)
        needed = cost["mint_fee_cspr"] + cost["initial_buy_cspr"]
        if cost["balance_cspr"] < needed + 1:
            return {"error": f"The wallet holds {_cspr(cost['balance_cspr'])} CSPR on {network} but this needs about "
                             f"{_cspr(needed)} CSPR (initial buy + mint fee). Fund the wallet first."}

        pending = Pending(uuid.uuid4().hex[:12], chat_id, user_id, network, request,
                          self._summary(network, request, cost), self.clock())
        self.pending[pending.id] = pending
        await chat.ask_confirmation(pending)
        return {"status": "waiting_for_user_confirmation",
                "note": "The user must tap Confirm. Tell them briefly, do not call prepare_token again."}

    async def _web_search(self, args, chat_id, user_id, chat) -> dict:
        from . import obscura
        query = str(args.get("query", "")).strip()
        if len(query) < 2:
            return {"error": "Give a search query (at least 2 characters)"}
        try:
            result = await obscura.search_web(query)
            results = result.get("results", [])
            if not results:
                return {"query": query, "results": [], "error": result.get("error", "No results found")}
            # Return compact results for the LLM
            compact = [{"title": r.get("title", ""), "url": r.get("url", ""),
                        "snippet": r.get("snippet", ""), "content": r.get("content", "")[:2000]}
                       for r in results]
            return {"query": query, "results": compact}
        except Exception as exc:
            log.exception("web_search failed")
            return {"query": query, "error": f"Search failed: {exc}"}

    async def _browse_page(self, args, chat_id, user_id, chat) -> dict:
        from . import obscura
        url = str(args.get("url", "")).strip()
        if not url.startswith("http"):
            return {"error": "Give a valid https URL to visit"}
        try:
            result = await obscura.browse_page(url)
            return result
        except Exception as exc:
            log.exception("browse_page failed")
            return {"url": url, "error": f"Could not fetch the page: {exc}"}

    async def _screenshot_page(self, args, chat_id, user_id, chat) -> dict:
        from . import obscura
        url = str(args.get("url", "")).strip()
        if not url.startswith("http"):
            return {"error": "Give a valid https URL to screenshot"}
        try:
            result = await obscura.screenshot_page(url)
            if "screenshot_path" in result:
                await chat.document(result["screenshot_path"], f"Screenshot of {url}")
            # Make it crystal clear to the LLM what it got
            if result.get("content"):
                result["note"] = (f"The page content is in 'content' — READ IT to understand what the page shows. "
                                   f"The PNG was sent to the user but you cannot see images. "
                                   f"Use 'content' as your eyes.")
            elif result.get("error") and "Screenshot failed" in result.get("error", ""):
                result["note"] = ("The screenshot failed (anti-bot block), but I may have the page text in 'content'. "
                                   "Read 'content' to understand the page. If 'content' is also empty, the page is unreachable.")
            return result
        except Exception as exc:
            log.exception("screenshot_page failed")
            return {"url": url, "error": f"Screenshot failed: {exc}"}

    async def _get_account_info(self, args, chat_id, user_id, chat) -> dict:
        pk = str(args.get("public_key_hex") or "").strip()
        if not pk:
            pk = self.key.public_key_hex  # fallback to bot wallet
        # Accept both 01 (Ed25519) and 02 (secp256k1) public keys
        if not (pk.startswith("01") or pk.startswith("02")) or len(pk) < 60:
            pk = self.key.public_key_hex  # fallback to bot wallet
        # Try cspr.cloud API first (shows real balance including secondary purses)
        cloud_results = await self._cspr_cloud_account(pk)
        # Also scan via RPC nodes for nonce and named keys
        rpc_results = {}
        for net in ("mainnet", "testnet"):
            try:
                info = await casper.get_account_info(casper.NODES[net], pk)
                if info:
                    rpc_results[net] = info
            except casper.CasperError as exc:
                rpc_results[net] = {"error": str(exc)}
        # Merge: use cspr.cloud balance if available, RPC for nonce/named_keys
        results = {}
        for net in ("mainnet", "testnet"):
            cloud = cloud_results.get(net, {})
            rpc = rpc_results.get(net, {})
            if cloud or rpc:
                results[net] = {
                    "balance_cspr": cloud.get("balance_cspr", rpc.get("balance_cspr", 0)),
                    "nonce": rpc.get("nonce", 0),
                    "named_keys": rpc.get("named_keys", []),
                }
                if cloud.get("balance_cspr", 0) > 0 and rpc.get("balance_cspr", 0) == 0:
                    results[net]["note"] = "Balance from cspr.cloud (includes secondary purses)"
        if not results:
            return {"public_key": pk, "error": "Account not found on any network"}
        return {"public_key": pk, "networks": results,
                "note": "Scanned both mainnet and testnet. Use the network with the higher nonce for activity."}

    async def _cspr_cloud_account(self, public_key: str) -> dict:
        """Query cspr.cloud API for account balance (includes secondary purses)."""
        import httpx as _httpx
        api_key = self.settings.cspr_cloud_key
        if not api_key:
            return {}
        results = {}
        for net, base_url in [("mainnet", "https://api.cspr.cloud"), ("testnet", "https://api.testnet.cspr.cloud")]:
            try:
                async with _httpx.AsyncClient(timeout=15) as client:
                    resp = await client.get(
                        f"{base_url}/accounts/{public_key}",
                        headers={"authorization": api_key},
                        timeout=15,
                    )
                    if resp.status_code == 200:
                        data = resp.json().get("data", {})
                        balance = int(data.get("balance", 0) or 0)
                        results[net] = {"balance_cspr": round(balance / 1_000_000_000, 2)}
            except Exception:
                pass
        return results

    async def _get_latest_block(self, args, chat_id, user_id, chat) -> dict:
        results = {}
        for net in ("mainnet", "testnet"):
            try:
                info = await casper.get_latest_block(casper.NODES[net])
                if info and "error" not in info:
                    results[net] = info
            except casper.CasperError as exc:
                results[net] = {"error": str(exc)}
        return results

    async def _get_token_info(self, args, chat_id, user_id, chat) -> dict:
        token_hash = str(args.get("token_hash", "")).strip()
        if not token_hash:
            return {"error": "Give a token contract hash (hash-abc...)"}
        # Scan both networks
        results = {}
        for net in ("mainnet", "testnet"):
            try:
                info = await casper.get_token_info(casper.NODES[net], token_hash)
                if info and "error" not in info:
                    results[net] = info
            except casper.CasperError as exc:
                results[net] = {"error": str(exc)}
        if not results:
            return {"error": f"Token {token_hash} not found on any network"}
        return {"token_hash": token_hash, "networks": results}

    async def _find_token(self, args, chat_id, user_id, chat) -> dict:
        """Find a token on Ghostminter by symbol. Use after Mini App signing to get the contract hash and URL."""
        import httpx as _httpx
        symbol = str(args.get("symbol", "")).strip().upper()
        if not symbol:
            return {"error": "Give a token symbol (e.g. GAGANA)"}
        network = str(args.get("network", "")).strip().lower() or self.network_of(chat_id)
        if network not in ("mainnet", "testnet"):
            network = self.network_of(chat_id)
        gm_api = token_flow.GHOSTMINTER_API[network]
        gm_ui = token_flow.GHOSTMINTER_UI[network]
        try:
            async with _httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(f"{gm_api}/tokens?cache=false", timeout=15)
                if resp.status_code != 200:
                    return {"error": f"Ghostminter API returned {resp.status_code}"}
                tokens = resp.json().get("data", [])
                matches = [t for t in tokens if str(t.get("symbol", "")).upper() == symbol]
                if not matches:
                    return {"error": f"Token ${symbol} not found on Ghostminter {network}. It may not be indexed yet — wait a minute and try again."}
                token = matches[0]
                token_addr = token.get("token_address", "")
                contract_hash = str(token.get("contract_hash", ""))
                market_cap = token.get("market_cap", 0)
                gm_url = f"{gm_ui}/tokens/{token_addr}" if token_addr else ""
                # Store the token URL in assets
                if gm_url:
                    self.store_asset(chat_id, "token_url", gm_url)
                return {
                    "symbol": symbol,
                    "network": network,
                    "contract_hash": contract_hash,
                    "token_address": token_addr,
                    "ghostminter_url": gm_url,
                    "market_cap": market_cap,
                    "note": f"Token found on Ghostminter! URL: {gm_url}. Use this URL to update the website Buy button.",
                }
        except Exception as exc:
            return {"error": f"Could not reach Ghostminter: {exc}"}

    async def _get_cspr_price(self, args, chat_id, user_id, chat) -> dict:
        """Get current CSPR price from cspr.cloud API."""
        import httpx as _httpx
        api_key = self.settings.cspr_cloud_key
        if not api_key:
            # Fallback: use web_search to find the price
            return {"error": "CSPR_CLOUD_KEY not configured. Use web_search to look up the current CSPR price."}
        try:
            async with _httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(
                    "https://api.cspr.cloud/currency-rates/latest",
                    headers={"authorization": api_key},
                    timeout=15,
                )
                if resp.status_code != 200:
                    return {"error": f"cspr.cloud API returned {resp.status_code}"}
                data = resp.json()
                # Find USD rate
                rates = data.get("data", []) if isinstance(data, dict) else []
                usd_rate = None
                for r in rates:
                    if str(r.get("currency", "")).upper() == "USD":
                        usd_rate = r
                        break
                if not usd_rate:
                    return {"error": "USD rate not found in cspr.cloud response"}
                return {
                    "price_usd": float(usd_rate.get("rate", 0)),
                    "currency": "USD",
                    "source": "cspr.cloud",
                    "note": "This is the current CSPR price in USD.",
                }
        except Exception as exc:
            return {"error": f"Could not fetch CSPR price: {exc}"}

    async def _get_token_holders(self, args, chat_id, user_id, chat) -> dict:
        """Get token holders from cspr.cloud API."""
        import httpx as _httpx
        token_hash = str(args.get("token_hash", "")).strip()
        if not token_hash:
            return {"error": "Give a token contract hash (hash-abc...)"}
        if not token_hash.startswith("hash-"):
            token_hash = f"hash-{token_hash}"
        network = str(args.get("network", "")).strip().lower() or self.network_of(chat_id)
        if network not in ("mainnet", "testnet"):
            network = self.network_of(chat_id)
        api_key = self.settings.cspr_cloud_key
        if not api_key:
            return {"error": "CSPR_CLOUD_KEY not configured. Set it in .env to enable token holder lookups."}
        base_url = "https://api.testnet.cspr.cloud" if network == "testnet" else "https://api.cspr.cloud"
        try:
            async with _httpx.AsyncClient(timeout=30) as client:
                resp = await client.get(
                    f"{base_url}/ft-token-ownership?contract_hash={token_hash}&page=1&page_size=20",
                    headers={"authorization": api_key},
                    timeout=30,
                )
                if resp.status_code != 200:
                    return {"error": f"cspr.cloud API returned {resp.status_code}"}
                data = resp.json()
                holders = data.get("data", [])
                result = []
                for h in holders[:20]:
                    result.append({
                        "address": h.get("account_hash", h.get("owner_public_key", "")),
                        "balance": h.get("amount", h.get("balance", "0")),
                    })
                return {
                    "token_hash": token_hash,
                    "network": network,
                    "holder_count": len(result),
                    "holders": result,
                    "note": f"Found {len(result)} holders for this token on {network}.",
                }
        except Exception as exc:
            return {"error": f"Could not fetch token holders: {exc}"}

    async def _transfer_cspr(self, args, chat_id, user_id, chat) -> dict:
        """Prepare a CSPR transfer — the user must confirm with a button before it's sent."""
        recipient = str(args.get("recipient", "")).strip()
        if not (recipient.startswith("01") or recipient.startswith("02")) or len(recipient) < 60:
            return {"error": "Give a valid Casper public key (01... for Ed25519 or 02... for secp256k1)"}
        try:
            amount = float(str(args.get("amount_cspr", "0")))
        except (ValueError, TypeError):
            return {"error": "amount_cspr must be a number (e.g. 5.0)"}
        if amount <= 0:
            return {"error": "amount_cspr must be greater than 0"}
        if amount < 2.5:
            return {"error": "Minimum transfer is 2.5 CSPR on Casper mainnet (network requirement). Use 2.5 or more."}
        network = self.network_of(chat_id)
        # Check balance
        balance_motes = await casper.get_balance_motes(casper.NODES[network], self.key.public_key_hex)
        amount_motes = int(amount * casper.MOTES_PER_CSPR)
        if amount_motes + 100_000_000 > balance_motes:  # +1 CSPR for gas
            return {"error": f"Insufficient balance: you have {_cspr(Decimal(balance_motes) / casper.MOTES_PER_CSPR)} CSPR, "
                    f"need {amount} CSPR + 0.1 CSPR gas"}
        # Build and sign the transfer deploy (but DON'T send it yet)
        deploy = casper.build_transfer_deploy(
            key=self.key,
            to_public_key_hex=recipient,
            amount_motes=amount_motes,
            chain_name=casper.CHAIN_NAMES[network],
            transfer_id=int(time.time()),
        )
        deploy_hash = deploy["hash"]
        # Create a pending transfer
        pending = PendingTransfer(
            id=uuid.uuid4().hex[:12],
            chat_id=chat_id,
            user_id=user_id,
            network=network,
            recipient=recipient,
            amount_cspr=amount,
            deploy_hash=deploy_hash,
            created=self.clock(),
        )
        self.pending_transfers[pending.id] = pending
        # Store the deploy for later submission
        self._pending_deploys = getattr(self, "_pending_deploys", {})
        self._pending_deploys[pending.id] = deploy
        # Ask the user to confirm
        summary = (
            f"💸 Transfer CSPR\n\n"
            f"Amount: {amount} CSPR\n"
            f"To: {recipient[:20]}...{recipient[-8:]}\n"
            f"Network: {network.upper()}\n"
            f"Gas: ~0.1 CSPR\n"
            f"Total: {amount + 0.1:.1f} CSPR\n\n"
        )
        if network == "mainnet":
            summary += "⚠️ This spends REAL CSPR.\n"
        summary += "\nTap ✅ Confirm to send, or ❌ Cancel."
        # Send with confirmation buttons
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup
        keyboard = InlineKeyboardMarkup([[
            InlineKeyboardButton("✅ Confirm Transfer", callback_data=f"xfer_ok:{pending.id}"),
            InlineKeyboardButton("❌ Cancel", callback_data=f"xfer_no:{pending.id}"),
        ]])
        await chat.bot.send_message(chat_id, summary, reply_markup=keyboard)
        return {"sent_to_user": True, "transfer_id": pending.id, "deploy_hash": deploy_hash,
                "amount_cspr": amount, "recipient": recipient, "network": network,
                "note": "Transfer prepared. The user must tap Confirm to send. Do NOT say the transfer is done until the user confirms."}

    async def _track_deploy(self, args, chat_id, user_id, chat) -> dict:
        """Check the status of a deploy on the Casper blockchain."""
        deploy_hash = str(args.get("deploy_hash", "")).strip()
        if not deploy_hash:
            return {"error": "Give a deploy hash (hex string)"}
        if deploy_hash.startswith("hash-"):
            deploy_hash = deploy_hash[5:]
        network = str(args.get("network", "")).strip().lower() or self.network_of(chat_id)
        if network not in ("testnet", "mainnet"):
            network = self.network_of(chat_id)
        try:
            result = await casper.rpc(casper.NODES[network], "info_get_deploy", {"deploy_hash": deploy_hash})
            deploy = result.get("deploy", {})
            execution_results = result.get("execution_results", [])
            if not execution_results:
                return {"deploy_hash": deploy_hash, "network": network, "status": "pending",
                        "note": "Deploy not found yet. It may still be propagating — wait 10-30 seconds and check again. This is normal for fresh deploys."}
            exec_result = execution_results[0]
            result_type = exec_result.get("result", {})
            status = result_type.get("Success", "") if "Success" in result_type else "failed"
            cost = result_type.get("cost", "0") if "Success" in result_type else result_type.get("Failure", {}).get("cost", "0")
            is_success = "Success" in result_type
            info = {
                "deploy_hash": deploy_hash,
                "network": network,
                "status": "executed" if is_success else "failed",
                "cost_motes": int(cost) if cost else 0,
                "cost_cspr": round(int(cost) / casper.MOTES_PER_CSPR, 4) if cost else 0,
            }
            if not is_success:
                info["error"] = result_type.get("Failure", {}).get("effect", {}).get("errorMessage", "Unknown error")
            return info
        except casper.CasperError as exc:
            return {"deploy_hash": deploy_hash, "network": network, "status": "pending",
                    "note": f"Deploy not found yet: {exc}"}
        except Exception as exc:
            return {"error": f"Could not check deploy: {exc}"}

    async def _get_tweets(self, args, chat_id, user_id, chat) -> dict:
        """Get recent tweets from a Twitter/X account via fxtwitter API (free, no key).
        Fallback to Jina Reader if fxtwitter returns 500."""
        import httpx as _httpx
        username = str(args.get("username", "")).strip().lstrip("@")
        if not username:
            return {"error": "Give a Twitter/X username (e.g. ScreenerLand)"}
        count = min(int(args.get("count", 5)), 20)
        try:
            async with _httpx.AsyncClient(timeout=15) as client:
                # Try fxtwitter first
                resp = await client.get(
                    f"https://api.fxtwitter.com/2/profile/{username}/statuses",
                    headers={"User-Agent": "Trappy/1.0"},
                    timeout=15,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    tweets_raw = data.get("tweets", []) if isinstance(data, dict) else []
                    if tweets_raw:
                        tweets = []
                        for t in tweets_raw[:count]:
                            tweets.append({
                                "text": t.get("text", "")[:500],
                                "author": t.get("author", {}).get("screen_name", username),
                                "likes": t.get("favorite_count", 0),
                                "retweets": t.get("retweet_count", 0),
                                "views": t.get("views", 0),
                                "created_at": t.get("created_at", ""),
                                "url": t.get("url", ""),
                                "media": [m.get("url", "") for m in t.get("media", {}).get("all", [])] if t.get("media") else [],
                            })
                        return {
                            "username": username,
                            "count": len(tweets),
                            "tweets": tweets,
                            "source": "fxtwitter",
                            "note": f"Found {len(tweets)} recent tweets from @{username}.",
                        }
                # Fallback: Jina Reader (r.jina.ai) — reads the X profile page as text
                jina_resp = await client.get(
                    f"https://r.jina.ai/https://x.com/{username}",
                    headers={"User-Agent": "Trappy/1.0"},
                    timeout=20,
                )
                if jina_resp.status_code == 200:
                    text = jina_resp.text[:8000]
                    return {
                        "username": username,
                        "count": 1,
                        "source": "jina",
                        "raw_text": text,
                        "note": f"fxtwitter returned {resp.status_code}, used Jina Reader fallback. The raw text of @{username}'s X profile is in 'raw_text'. Extract the tweets from it.",
                    }
                return {"error": f"Both fxtwitter ({resp.status_code}) and Jina ({jina_resp.status_code}) failed for @{username}"}
        except Exception as exc:
            return {"error": f"Could not fetch tweets: {exc}"}

    def _summary(self, network: str, request: TokenRequest, cost: dict) -> str:
        lines = [
            f"Create this token on {network.upper()}?",
            f"Name: {request.name} (${request.symbol})",
            f"Description: {request.description}",
            f"Link: {request.project_uri}",
            f"Logo: {request.logo_url}",
            "",
            f"Initial buy: {_cspr(cost['initial_buy_cspr'])} CSPR (you receive the tokens)",
            f"Ghostminter mint fee: up to {_cspr(cost['mint_fee_cspr'])} CSPR",
            f"Wallet balance: {_cspr(cost['balance_cspr'])} CSPR",
        ]
        if network == "mainnet":
            lines.append("⚠️ This spends REAL CSPR.")
        lines.append("")
        lines.append("Tap 🚀 Sign & Create to open the Ghostminter Mini App and sign with your wallet.")
        return "\n".join(lines)

    # --- called by the human's button --------------------------------------------------------------------
    def cancel(self, pending_id: str, user_id: int) -> bool:
        pending = self.pending.get(pending_id)
        if pending and pending.user_id == user_id:
            del self.pending[pending_id]
            return True
        return False

    def get_pending_logo(self, logo_id: str, user_id: int) -> PendingLogo | None:
        logo = self.pending_logos.get(logo_id)
        if logo and logo.user_id == user_id:
            return logo
        return None

    def consume_pending_logo(self, logo_id: str, user_id: int) -> PendingLogo | None:
        logo = self.pending_logos.pop(logo_id, None)
        if logo and logo.user_id == user_id:
            # Store the approved logo URL as an asset for this chat
            self.store_asset(logo.chat_id, "logo", logo.url)
            # Re-upload to catbox for permanent URL (fire and forget)
            asyncio.create_task(self._reupload_asset(logo.chat_id, "logo", logo.url, "logo"))
            return logo
        return None

    async def confirm(self, pending_id: str, user_id: int, chat: Chat) -> str | None:
        """Run a confirmed creation. Returns a one-line report for the conversation memory (None if unknown)."""
        pending = self.pending.get(pending_id)
        if pending is None or pending.user_id != user_id:  # unknown, or someone else's: leave it untouched
            return None
        del self.pending[pending_id]  # single use: a double tap cannot pay twice
        if self.clock() - pending.created > CONFIRMATION_TTL_SECONDS:
            await chat.say("This confirmation expired. Ask me again if you still want it.")
            return "The token confirmation expired, nothing was created."

        try:
            result = await token_flow.create_token(
                self.client, pending.network, pending.request, chat.say, self.trust, approve_fee=self._approve_fee
            )
        except EXPECTED_ERRORS as exc:
            await chat.say(f"Stopped: {exc}")
            return f"The token creation stopped: {exc}"
        except Exception:
            log.exception("token creation crashed")
            await chat.say("Unexpected error. If a transaction was sent, check your wallet before retrying.")
            return "The token creation crashed unexpectedly."

        detail = result.detail
        if result.state == "succeeded":
            page = token_flow.token_page(pending.network, detail["tokenAddress"]) if detail.get("tokenAddress") else ""
            # Store the Ghostminter token URL in assets so the LLM can update the website
            if page:
                self.store_asset(pending.chat_id, "token_url", page)
            text = (f"Token created: {detail.get('name')} (${detail.get('symbol')})\n"
                    f"{page}\nTransaction: {detail.get('explorerUrl')}")
            report = f"Token {detail.get('symbol')} created on {pending.network}: {page}"
        elif result.state == "failed":
            text = f"The creation failed on-chain: {detail.get('error')}\n{detail.get('explorerUrl', '')}"
            report = f"The token creation failed on-chain: {detail.get('error')}"
        else:
            text = (f"The transaction was sent but is not confirmed yet. Follow it here:\n"
                    f"{detail.get('explorerUrl', result.tx_hash)}")
            report = f"The token transaction {result.tx_hash[:12]} is sent, not confirmed yet."
        await chat.say(text)
        return report

    async def _approve_fee(self, offer: x402.Offer) -> bool:
        """The human already confirmed the whole creation, so TrappistAI's service fee is accepted
        (the per-request cap max_x402_usd is enforced by x402.paid_post)."""
        return True
