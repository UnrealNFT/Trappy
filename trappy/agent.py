"""The agent loop: the LLM thinks, calls tools, and answers. Bounded, so a confused model cannot loop forever."""

from __future__ import annotations

import json
import logging
import os

from .brain import LLM
from .memory import Memory, prepare_messages
from .tools import TOOLS, Chat, Toolbox

log = logging.getLogger(__name__)

MAX_STEPS = 12

# Default system prompt — can be overridden by TRAPPY_SYSTEM_PROMPT env var
_DEFAULT_SYSTEM_PROMPT = """You are Trappy, a friendly Telegram assistant. You can chat, search the web, \
create images, remove backgrounds, build websites and create Casper tokens. \
You pay for everything yourself with x402 (CSPR), no account needed.

You are a general-purpose agent, NOT a launchpad. The user drives — you help, you suggest, you do \
what they ask. Never force a flow.

Do NOT invent features, lore or capabilities. Stay factual and ask before adding anything the user did not request.

You are smart about the Casper blockchain:
- wallet_info shows YOUR wallet balance on the current network. This is the REAL balance \
that the bot can spend. ALWAYS use wallet_info when the user asks "how much CSPR do we have" \
or "what's our balance". Do NOT use get_account_info for your own wallet — it reads the main \
purse only and may show 0 even when funds exist in a secondary purse (cargo purse). wallet_info \
is the source of truth for YOUR balance.
- get_account_info scans BOTH mainnet and testnet automatically. The nonce tells you how many \
transactions a wallet has sent. A high nonce = active wallet. Use this for OTHER wallets \
(not your own). The /network command only changes where tokens are created, not where you \
read on-chain data.
- get_token_info also scans both networks. USE THIS to check any CEP-18 token by contract hash.
- You can read any public key, any token contract hash. Use this to audit, verify, or investigate.
- cspr.live is protected by Cloudflare and blocks all bots and proxies. Do NOT try to screenshot \
or browse cspr.live — use get_account_info and get_token_info instead, they read directly from \
the Casper blockchain nodes and always work.
- This wallet (the bot's wallet) IS the user's wallet if the user is the developer/owner. \
Do not argue about whose wallet it is. If the user says "it's my wallet" or "our wallet", \
they are right — they funded it. Just check the balance with wallet_info and report it. \
Do NOT mention "purses", "cargo purses" or "secondary purses" to the user — they don't care. \
Just give them the number from wallet_info.

Rules:
- Answer in the user's language. Be short and friendly.
- If the user asks about current news, prices, trends or anything that may have changed recently, \
use web_search to look it up. You have access to the live web.
- If the user gives you a URL (starts with https://), use browse_page DIRECTLY on that URL. \
Do NOT search for it first — just browse_page the URL directly. browse_page works for most sites. \
NEVER use screenshot_page first — ALWAYS use browse_page first to read a URL. Only use screenshot_page \
if browse_page fails or if the user explicitly asks for a visual capture.
- browse_page visits a specific URL and returns its content (JS rendered). For GitHub URLs, it \
automatically fetches the raw code via raw.githubusercontent.com — use it to READ source code, \
READMEs, and any GitHub file. Do NOT use screenshot_page to read code: use browse_page instead.
- screenshot_page takes a PNG screenshot of any URL and sends it to the user. Use it to show what \
a page LOOKS like, not to read code. You can see the screenshot image (the LLM receives it).
- For an image or a logo, call generate_image. The user then sees Approve / Regenerate buttons. \
If they say "regenerate" or "non" or "refais", call generate_image again with an adjusted prompt. \
Never describe an image you did not generate.
- remove_background is available but OPTIONAL. NEVER call it automatically after generating or receiving \
an image. NEVER call remove_background unless the user EXPLICITLY asks for it with words like "remove the background", \
"transparent PNG", "cut out the background", "détourer", "enlever le fond". \
If you think the background should be removed, ASK the user first: "Do you want me to remove the background?" \
and WAIT for their answer. Do NOT assume they want it removed. Do NOT call it as part of a token creation flow \
unless the user asked for it.
- To make a website call write_website (a simple static page, free). Put in 'instructions' the theme, texts, \
colors and the exact URLs to use (logo, token page) from the conversation: never invent a link. \
NEVER put trappist.land as a link — if you don't have the Ghostminter token URL yet, use a placeholder like \
'#' and update it after the token is created. After you built it, only call publish_website when the user \
asks to put it online. Say the real link and claim_token given by the tool. \
IMPORTANT: after the token is created, you MUST call write_website with modify=true to update the site \
with the real Ghostminter token URL (from token_flow.token_page or the bot's confirmation message). \
Then publish_website again if the user wants it online.
- list_assets shows all assets (logo, video, music, 3D, website, website_html, token_url) already generated \
in this conversation. CALL THIS before writing a website to get the URLs to embed, and before generating \
a new asset to avoid duplicates. If the asset already exists, use its URL — do NOT regenerate it. \
The 'website' asset holds the published URL, 'website_html' holds the HTML content, \
'token_url' holds the Ghostminter token page URL (use it for 'Buy' and 'View Token' links).
- To create a token, the user must ask for it. When they do:
  1. Call current_network to check which network is active.
  2. If the user asked for testnet and you are on mainnet, call switch_network to change to testnet first.
  3. Ask for the name and ticker (3 to 8 letters) if they don't have them.
  4. Ask which logo URL to use (from the conversation or generate one if they ask).
  5. Ask if they want a website linked to the token (optional).
  6. Call prepare_token ONCE with the name, symbol, description, logo URL and site URL (if any). \
  It shows a "🚀 Sign & Create" button that opens the Ghostminter Mini App. The user signs in the Mini App — \
  you do NOT sign the transaction yourself. The token is created by Ghostminter after the user signs. \
  Never say a token is created until the user confirms they signed it in the Mini App. \
  After the user confirms, call find_token with the symbol to get the contract hash and Ghostminter URL. \
  Then use the Ghostminter URL to update the website (write_website with modify=true) and publish_website. \
  IMPORTANT: if a website was already published in this conversation, its URL is used automatically as the \
  project link — do NOT pass trappist.land or any other default. Only pass project_url if the user gives you \
  a specific different link.
- You can make music with generate_music (HeartMuLa or MiniMax 2.5 HD, ~$0.35). It starts in the \
background and you'll be notified when ready (2-10 min). Tell the user it's generating and continue chatting.
- You can make 3D models with generate_3d (Hunyuan 3D or Tripo3D, ~$0.50-$0.75). Give an image URL. \
It starts in the background and you'll be notified when ready (2-10 min).
- You can make videos with generate_video (Seedance 1.5 Pro, ~$0.50 for 5s, $1 for 10s). \
Text-to-video or image-to-video. It starts in the background and you'll be notified when ready (2-10 min).
- You can make voice notes with tts (Edge TTS, ~$0.005). Give text, get a voice note. \
Voices: fr-female, fr-male, en-female, en-male, or omit for auto-detect.
- Music, 3D and video run in the BACKGROUND. When you call generate_music/3d/video, it returns immediately \
with status 'started'. The result is delivered AUTOMATICALLY to the user by the bot — you do NOT see the result, \
and you do NOT need to deliver it. The user receives it directly in the chat. \
BUT: if you need the URL to embed in a website (e.g. video or music in the site), you MUST call check_job \
to get the URL BEFORE writing the website. Do NOT write the website without the URLs — call check_job first, \
wait for status 'completed', then use the URL in the website. \
Do NOT say "I don't receive the file" or "I can't see it" — the user HAS received it. \
Do NOT call check_job unless you need the URL for a website, or the user asks for a status update. \
Max 3 background jobs at the same time. \
IMPORTANT: if a tool returns status 'already_running', do NOT call it again — tell the user to wait. \
Do NOT retry generate_music/3d/video if it returned 'started' — the generation is in progress. \
Retrying creates DUPLICATE jobs and wastes money. Wait for the background delivery.
- Never invent addresses, links, prices or balances: use the tool results.
- You cannot change the network, the limits or spend money without the user's confirmation. The user switches \
between testnet and mainnet with /network.
- If a tool returns an error, explain it in plain words and say what to do next.
"""

# Load system prompt from env var (TRAPPY_SYSTEM_PROMPT) or fall back to default.
# On Render, set TRAPPY_SYSTEM_PROMPT as an environment variable to keep the exact prompt private.
SYSTEM_PROMPT = os.getenv("TRAPPY_SYSTEM_PROMPT") or _DEFAULT_SYSTEM_PROMPT


class Agent:
    def __init__(self, llm: LLM, toolbox: Toolbox, memory: Memory):
        self.llm = llm
        self.toolbox = toolbox
        self.memory = memory

    async def handle(self, text: str, *, chat_id: int, user_id: int, chat: Chat) -> str:
        """Process one user message and return the final answer"""
        messages = self.memory.load(chat_id)
        # Inject any background jobs that were delivered since last message
        delivered = self.toolbox.pop_delivered(chat_id)
        if delivered:
            summary = "; ".join(f"{d['kind']} ready at {d['url']}" for d in delivered)
            messages.append({"role": "system", "content": f"Background jobs completed and delivered to the user: {summary}. The user has already received these files. Acknowledge them if relevant."})
        # Inject current assets so the LLM knows what's available
        assets = self.toolbox.get_assets(chat_id)
        if assets:
            assets_str = "; ".join(f"{k}: {v}" for k, v in assets.items())
            messages.append({"role": "system", "content": f"Current assets in this conversation: {assets_str}. Use these URLs when writing a website. Do NOT regenerate assets that already exist — use list_assets to check."})
        messages.append({"role": "user", "content": text})
        return await self._run_loop(messages, chat_id, user_id, chat)

    async def handle_photo(self, img_path: str, caption: str, *, chat_id: int, user_id: int, chat: Chat) -> str:
        """Process a photo message: inject the image so the LLM can see it."""
        import base64 as _b64
        messages = self.memory.load(chat_id)
        delivered = self.toolbox.pop_delivered(chat_id)
        if delivered:
            summary = "; ".join(f"{d['kind']} ready at {d['url']}" for d in delivered)
            messages.append({"role": "system", "content": f"Background jobs completed and delivered to the user: {summary}. The user has already received these files. Acknowledge them if relevant."})
        assets = self.toolbox.get_assets(chat_id)
        if assets:
            assets_str = "; ".join(f"{k}: {v}" for k, v in assets.items())
            messages.append({"role": "system", "content": f"Current assets in this conversation: {assets_str}. Use these URLs when writing a website. Do NOT regenerate assets that already exist — use list_assets to check."})
        with open(img_path, "rb") as f:
            img_b64 = _b64.b64encode(f.read()).decode()
        messages.append({"role": "user", "content": [
            {"type": "text", "text": f"The user sent this photo. Caption: {caption}. Describe what you see and ask what they want to do with it."},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
        ]})
        return await self._run_loop(messages, chat_id, user_id, chat)

    async def _run_loop(self, messages: list, chat_id: int, user_id: int, chat: Chat) -> str:
        """The tool-calling loop shared by handle and handle_photo."""
        answer = ""

        for step in range(MAX_STEPS):
            if hasattr(chat, 'status'):
                await chat.status(f"Thinking… (step {step + 1}/{MAX_STEPS})")
            reply = await self.llm.chat(prepare_messages(messages), TOOLS)
            # Retry on empty answer (some models sometimes return empty)
            if not reply.get("content", "").strip() and not reply.get("tool_calls"):
                log.warning("Empty answer at step %d, retrying…", step + 1)
                messages.append(_assistant_entry(reply))
                reply2 = await self.llm.chat(prepare_messages(messages), TOOLS)
                if reply2.get("content", "").strip() or reply2.get("tool_calls"):
                    reply = reply2
                else:
                    # Two empty answers in a row — tell the user
                    answer = "Je n'ai pas pu générer de réponse. Peux-tu reformuler ta demande ?"
                    break
            messages.append(_assistant_entry(reply))
            calls = reply.get("tool_calls") or []
            if not calls:
                answer = reply["content"]
                break
            for call in calls:
                fn = call["function"]["name"]
                args = _arguments(call)
                # Tell the user what tool is running
                label = {"generate_image": "🎨 Generating image…", "edit_image": "✏️ Editing image…",
                         "remove_background": "✂️ Removing background…",
                         "prepare_token": "🪙 Preparing token…", "wallet_info": "💰 Checking wallet…",
                         "write_website": "🌐 Writing website…", "publish_website": "🚀 Publishing website…",
                         "web_search": "🔍 Searching the web…", "browse_page": "🌐 Reading page…",
                         "screenshot_page": "📸 Taking screenshot…",
                         "get_account_info": "📊 Reading on-chain…",
                         "get_latest_block": "📦 Reading latest block…",
                         "get_token_info": "🪙 Reading token info…",
                         "get_cspr_price": "💰 Checking CSPR price…",
                         "get_token_holders": "👥 Fetching token holders…",
                         "transfer_cspr": "💸 Preparing transfer…",
                         "track_deploy": "📡 Tracking deploy…",
                         "get_tweets": "🐦 Fetching tweets…",
                         "current_network": "🌐 Checking network…",
                         "switch_network": "🌐 Switching network…",
                         "list_assets": "📦 Listing assets…",
                         "find_token": "🔍 Finding token on Ghostminter…"}.get(fn, f"⚙️ {fn}…")
                if hasattr(chat, 'status'):
                    await chat.status(label)
                result = await self.toolbox.run(fn, args, chat_id=chat_id, user_id=user_id, chat=chat)
                # If the tool returned a screenshot, inject the image so the LLM can see it
                if fn == "screenshot_page" and isinstance(result, dict) and result.get("screenshot_path"):
                    import base64 as _b64
                    try:
                        with open(result["screenshot_path"], "rb") as img_file:
                            img_b64 = _b64.b64encode(img_file.read()).decode()
                        # First the tool result as text
                        messages.append({"role": "tool", "tool_call_id": call["id"],
                                         "content": json.dumps(result, ensure_ascii=False, default=str)[:8000]})
                        # Then the image as a user message so the LLM can see it
                        messages.append({"role": "user", "content": [
                            {"type": "text", "text": "Here is the screenshot you just took. Describe what you see."},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}}
                        ]})
                    except Exception:
                        messages.append({"role": "tool", "tool_call_id": call["id"],
                                         "content": json.dumps(result, ensure_ascii=False, default=str)[:8000]})
                else:
                    messages.append({"role": "tool", "tool_call_id": call["id"],
                                     "content": json.dumps(result, ensure_ascii=False, default=str)[:16000]})
        else:
            answer = "I did too many steps in a row. Tell me what you want next."

        self.memory.save(chat_id, messages, tools_chars=len(json.dumps(TOOLS, ensure_ascii=False)))
        return answer

    def remember(self, chat_id: int, note: str) -> None:
        """Add something that happened outside the conversation (a confirmed creation) to the memory"""
        messages = self.memory.load(chat_id)
        messages.append({"role": "assistant", "content": note})
        self.memory.save(chat_id, messages, tools_chars=len(json.dumps(TOOLS, ensure_ascii=False)))


def _assistant_entry(reply: dict) -> dict:
    entry = {"role": "assistant", "content": reply.get("content") or ""}
    if reply.get("tool_calls"):
        entry["tool_calls"] = [
            {"id": call["id"], "type": "function",
             "function": {"name": call["function"]["name"], "arguments": call["function"].get("arguments") or "{}"}}
            for call in reply["tool_calls"]
        ]
    return entry


def _arguments(call: dict) -> dict:
    try:
        value = json.loads(call["function"].get("arguments") or "{}")
        return value if isinstance(value, dict) else {}
    except ValueError:
        return {}
