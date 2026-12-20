"""Telegram side: commands, the LLM conversation and the confirmation buttons.

Only the user ids in ALLOWED_USER_IDS are answered. Everything else is ignored.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from decimal import Decimal
from pathlib import Path

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters

from . import casper, token_flow
from .agent import Agent
from .brain import LLMError
from .config import Settings
from .tools import Pending, Toolbox

log = logging.getLogger(__name__)

HELP = """I'm Trappy. Just talk to me:
- "make me a logo of a football with neon colors"
- "create a token about football fans"
- "make a website for it" then "put it online"

Commands:
/wallet  your address and balances
/network  switch testnet / mainnet
/image <prompt>  generate an image
/save <name>  save this conversation
/load <name>  load a saved conversation
/sessions  list saved conversations
/reset  forget the conversation
/help  this message

Everything I do is paid from your wallet with x402. A token creation always waits for your confirmation."""


class TelegramChat:
    """Sends the answers of one Telegram chat (plain text: no Markdown to break on odd characters)"""

    def __init__(self, bot, chat_id: int):
        self.bot, self.chat_id = bot, chat_id

    async def say(self, text: str) -> None:
        await self.bot.send_message(self.chat_id, (text or "(empty)")[:4000])

    async def photo(self, url: str, caption: str = "") -> None:
        try:
            await self.bot.send_photo(self.chat_id, url, caption=caption[:1000])
        except Exception:  # Telegram could not fetch the image: give the link instead
            await self.say(f"{caption}\n{url}".strip())

    async def document(self, path, caption: str = "") -> None:
        import os
        with open(path, "rb") as handle:
            await self.bot.send_document(self.chat_id, handle, filename=os.path.basename(path), caption=caption[:1000])

    async def ask_confirmation(self, pending: Pending) -> None:
        import json as _json, time as _t, urllib.parse as _url, httpx as _httpx
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup, WebAppInfo
        # Send the logo first so the user sees it with the token summary
        if pending.request.logo_url and pending.request.logo_url.startswith("https://"):
            try:
                await self.bot.send_photo(self.chat_id, pending.request.logo_url,
                                          caption=f"Logo for {pending.request.name} (${pending.request.symbol})")
            except Exception:
                pass
        # Upload the logo to Ghostminter so they host it (not catbox/WaveSpeed)
        logo_url = pending.request.logo_url
        try:
            gm_api = token_flow.GHOSTMINTER_API[pending.network]
            logo_resp = await _httpx.AsyncClient().get(pending.request.logo_url, timeout=60)
            if logo_resp.status_code == 200:
                upload_resp = await _httpx.AsyncClient().post(
                    f"{gm_api}/create/upload-icon",
                    files={"file": ("logo.jpg", logo_resp.content, "image/jpeg")},
                    timeout=60,
                )
                if upload_resp.status_code == 200:
                    uploaded = upload_resp.json().get("location")
                    if uploaded:
                        logo_url = uploaded
                        log.info("Logo uploaded to Ghostminter for Mini App: %s", uploaded)
        except Exception as exc:
            log.warning("Logo upload to Ghostminter failed, using original URL: %s", exc)
        # Build tx_data for the Mini App (same format as TrappistAI bot)
        tx_data = _json.dumps({
            "name": pending.request.name,
            "symbol": pending.request.symbol,
            "description": pending.request.description,
            "projectUri": pending.request.project_uri,
            "iconUri": logo_url,
            "graduationThreshold": str(token_flow.DEFAULT_GRADUATION_CSPR * 1_000_000_000),
            "initialCreatorPurchase": str(pending.request.initial_buy_cspr * 1_000_000_000),
        }, separators=(",", ":"))
        webapp_url = os.getenv("WEBAPP_URL", "https://appbot.netlify.app")
        webapp_url = f"{webapp_url.rstrip('/')}/t{_t.time_ns()}?tx_data={_url.quote(tx_data)}&net={pending.network}"
        keyboard = InlineKeyboardMarkup([[
            InlineKeyboardButton("🚀 Sign & Create", web_app=WebAppInfo(url=webapp_url)),
            InlineKeyboardButton("❌ Cancel", callback_data=f"no:{pending.id}"),
        ]])
        await self.bot.send_message(self.chat_id, pending.summary[:4000], reply_markup=keyboard)

    async def ask_logo_approval(self, pending_logo, cost_usd: float) -> None:
        await self.bot.send_photo(self.chat_id, pending_logo.url,
                                  caption=f"Logo (paid ${cost_usd:.2f} with x402)\nDoes it look good?")
        keyboard = InlineKeyboardMarkup([[
            InlineKeyboardButton("✅ Approve", callback_data=f"logo_ok:{pending_logo.id}"),
            InlineKeyboardButton("🔄 Regenerate", callback_data=f"logo_regen:{pending_logo.id}"),
        ]])
        await self.bot.send_message(self.chat_id, "Choose:", reply_markup=keyboard)

    async def status(self, text: str) -> None:
        """Send a short status update (what the agent is doing right now)."""
        try:
            await self.bot.send_message(self.chat_id, f"⏳ {text}", disable_notification=True)
        except Exception:
            pass  # status is best-effort, never block the flow

    async def ask_save(self, asset_kind: str, asset_url: str) -> None:
        """Send a Save button after an asset is delivered."""
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup
        keyboard = InlineKeyboardMarkup([[
            InlineKeyboardButton("💾 Save to session", callback_data=f"ses:save"),
            InlineKeyboardButton("❌", callback_data="ses:close"),
        ]])
        await self.bot.send_message(
            self.chat_id,
            f"📦 {asset_kind} saved in conversation.\nURL: {asset_url}\nTap 💾 to save this session.",
            reply_markup=keyboard,
        )

    async def ask_website_approval(self, chat_id: int, html_path: str, zip_path: str) -> None:
        """Send the website HTML + ZIP with Approve/Regenerate buttons."""
        from telegram import InlineKeyboardButton, InlineKeyboardMarkup
        # Send the HTML file
        await self.bot.send_document(self.chat_id, html_path,
                                      caption="🌐 Your website (open it in a browser).")
        # Send the ZIP
        await self.bot.send_document(self.chat_id, zip_path,
                                      caption="📦 ZIP (drag to Netlify Drop to publish).")
        # Send approval buttons
        keyboard = InlineKeyboardMarkup([[
            InlineKeyboardButton("✅ Approve", callback_data=f"site_ok:{chat_id}"),
            InlineKeyboardButton("🔄 Regenerate", callback_data=f"site_regen:{chat_id}"),
            InlineKeyboardButton("🚀 Publish", callback_data=f"site_pub:{chat_id}"),
        ]])
        await self.bot.send_message(self.chat_id, "Does it look good?", reply_markup=keyboard)


class TrappyBot:
    def __init__(self, settings: Settings, key: casper.CasperKey, agent: Agent, toolbox: Toolbox):
        self.settings, self.key, self.agent, self.toolbox = settings, key, agent, toolbox
        self._state_path: Path = settings.data_dir / "state.json"
        self._locks: dict[int, asyncio.Lock] = {}

    # --- per-chat network (only the human changes it, never the LLM) --------------------------------------
    def network_of(self, chat_id: int) -> str:
        try:
            networks = json.loads(self._state_path.read_text())["networks"]
        except (OSError, ValueError, KeyError):
            networks = {}
        return networks.get(str(chat_id), self.settings.network)

    def _set_network(self, chat_id: int, network: str) -> None:
        try:
            state = json.loads(self._state_path.read_text())
        except (OSError, ValueError):
            state = {}
        state.setdefault("networks", {})[str(chat_id)] = network
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        self._state_path.write_text(json.dumps(state))

    def _lock(self, chat_id: int) -> asyncio.Lock:
        return self._locks.setdefault(chat_id, asyncio.Lock())

    def _allowed(self, update: Update) -> bool:
        user = update.effective_user
        if user is None or user.id not in self.settings.allowed_user_ids:
            log.warning("ignored a message from user %s", getattr(user, "id", None))
            return False
        return True

    # --- commands -----------------------------------------------------------------------------------------
    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._allowed(update):
            return
        network = self.network_of(update.effective_chat.id)
        await update.message.reply_text(
            f"Hi {update.effective_user.first_name}! I'm Trappy.\nWallet: {self.key.public_key_hex}\n"
            f"Network: {network}\n\n{HELP}"
        )

    async def help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if self._allowed(update):
            await update.message.reply_text(HELP)

    async def wallet(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._allowed(update):
            return
        lines = [f"Address: {self.key.public_key_hex}", f"Active network: {self.network_of(update.effective_chat.id)}"]
        for network, node in casper.NODES.items():
            try:
                balance = Decimal(await casper.get_balance_motes(node, self.key.public_key_hex)) / casper.MOTES_PER_CSPR
                lines.append(f"{network}: {balance:,.2f} CSPR")
            except casper.CasperError:
                lines.append(f"{network}: unavailable")
        await update.message.reply_text("\n".join(lines))

    async def network(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._allowed(update):
            return
        current = self.network_of(update.effective_chat.id)
        keyboard = InlineKeyboardMarkup([[
            InlineKeyboardButton(("✅ " if n == current else "") + n, callback_data=f"net:{n}")
            for n in ("testnet", "mainnet")
        ]])
        await update.message.reply_text(
            f"Network: {current}. Tokens are created there. Mainnet uses REAL CSPR.", reply_markup=keyboard
        )

    async def reset(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if self._allowed(update):
            chat_id = update.effective_chat.id
            self.agent.memory.reset(chat_id)
            # Clear assets too so the bot doesn't reference old projects
            self.toolbox.assets.pop(chat_id, None)
            self.toolbox._save_assets()
            self.toolbox.active_jobs.pop(chat_id, None)
            await update.message.reply_text("Conversation forgotten. Fresh start!")

    def _sessions_dir(self) -> Path:
        return self.settings.data_dir / "sessions"

    def _auto_session_name(self, chat_id: int) -> str:
        """Generate a readable session name from assets and conversation."""
        import time as _t
        assets = self.toolbox.get_assets(chat_id)
        parts = []
        if "token_url" in assets:
            # Extract token name from Ghostminter URL or use 'token'
            parts.append("token")
        if "logo" in assets:
            parts.append("logo")
        if "video" in assets:
            parts.append("video")
        if "music" in assets:
            parts.append("music")
        if "website" in assets:
            parts.append("site")
        if "3d" in assets:
            parts.append("3d")
        if not parts:
            # No assets — use date
            from datetime import datetime
            return datetime.now().strftime("%Y%m%d_%H%M")
        # e.g. "token_logo_site_20261216_1530"
        from datetime import datetime
        ts = datetime.now().strftime("%m%d_%H%M")
        return f"{'_'.join(parts[:4])}_{ts}"

    async def save_session(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._allowed(update):
            return
        name = " ".join(context.args or []).strip()
        if not name:
            await update.message.reply_text("Usage: /save <name> — saves the current conversation")
            return
        # Sanitize name
        safe = "".join(c for c in name if c.isalnum() or c in "-_ ")[:50].strip().replace(" ", "_")
        if not safe:
            await update.message.reply_text("Invalid name. Use letters, numbers, - or _")
            return
        sessions_dir = self._sessions_dir()
        sessions_dir.mkdir(parents=True, exist_ok=True)
        chat_id = update.effective_chat.id
        # Copy current conversation to sessions
        src = self.agent.memory._path(chat_id)
        dst = sessions_dir / f"{safe}.json"
        if src.exists():
            # Load the conversation, add assets, and save
            import json as _json
            data = _json.loads(src.read_text(encoding="utf-8"))
            # Persist assets into the session
            assets = self.toolbox.get_assets(chat_id)
            if assets:
                data["assets"] = assets
            dst.write_text(_json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            await update.message.reply_text(f"✅ Session saved as '{safe}' ({len(assets)} assets). Use /load {safe} to restore it.")
        else:
            await update.message.reply_text("Nothing to save — the conversation is empty.")

    async def load_session(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._allowed(update):
            return
        name = " ".join(context.args or []).strip()
        if not name:
            await update.message.reply_text("Usage: /load <name> — loads a saved conversation")
            return
        safe = "".join(c for c in name if c.isalnum() or c in "-_ ")[:50].strip().replace(" ", "_")
        sessions_dir = self._sessions_dir()
        src = sessions_dir / f"{safe}.json"
        if not src.exists():
            await update.message.reply_text(f"❌ Session '{safe}' not found. Use /sessions to list saved conversations.")
            return
        chat_id = update.effective_chat.id
        # Load the session, restore assets, and save to active memory
        import json as _json
        data = _json.loads(src.read_text(encoding="utf-8"))
        # Restore assets into the toolbox
        assets = data.pop("assets", {})
        if assets:
            self.toolbox.assets[chat_id] = assets
            self.toolbox._save_assets()
        # Save the conversation to active memory
        dst = self.agent.memory._path(chat_id)
        dst.write_text(_json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        asset_count = len(assets)
        asset_list = ", ".join(f"{k}: {v[:50]}..." for k, v in assets.items()) if assets else "none"
        await update.message.reply_text(
            f"✅ Session '{safe}' loaded. History restored.\n"
            f"📦 Assets restored: {asset_count} ({asset_list})"
        )

    async def list_sessions(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._allowed(update):
            return
        sessions_dir = self._sessions_dir()
        files = sorted(sessions_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True) if sessions_dir.exists() else []
        keyboard = []
        keyboard.append([InlineKeyboardButton("🆕 New session", callback_data="ses:new")])
        keyboard.append([InlineKeyboardButton("💾 Save current session", callback_data="ses:save")])
        if files:
            for f in files[:10]:
                size_kb = f.stat().st_size / 1024
                keyboard.append([
                    InlineKeyboardButton(f"📂 {f.stem} ({size_kb:.0f} KB)", callback_data=f"ses:load:{f.stem}"),
                    InlineKeyboardButton("🗑️", callback_data=f"ses:del:{f.stem}"),
                ])
        keyboard.append([InlineKeyboardButton("❌ Close", callback_data="ses:close")])
        text = "📂 *Session Dashboard*\n\n"
        if files:
            text += f"{len(files)} saved session(s). Tap to load, 🗑️ to delete."
        else:
            text += "No saved sessions yet. Tap 💾 to save the current one."
        await update.message.reply_text(text, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode="Markdown")

    async def session_button(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._allowed(update):
            return
        query = update.callback_query
        await query.answer()
        data = query.data or ""
        parts = data.split(":", 2)
        action = parts[1] if len(parts) > 1 else ""
        chat_id = update.effective_chat.id

        if action == "save":
            # Save current conversation with auto name based on assets
            name = self._auto_session_name(chat_id)
            sessions_dir = self._sessions_dir()
            sessions_dir.mkdir(parents=True, exist_ok=True)
            src = self.agent.memory._path(chat_id)
            if src.exists():
                import json as _json
                data = _json.loads(src.read_text(encoding="utf-8"))
                assets = self.toolbox.get_assets(chat_id)
                if assets:
                    data["assets"] = assets
                dst = sessions_dir / f"{name}.json"
                dst.write_text(_json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
                await query.edit_message_text(f"✅ Saved as `{name}` ({len(assets)} assets)", parse_mode="Markdown")
            else:
                await query.edit_message_text("Nothing to save — conversation is empty.")

        elif action == "new":
            # Start a new session: save current, then reset
            name = self._auto_session_name(chat_id)
            sessions_dir = self._sessions_dir()
            sessions_dir.mkdir(parents=True, exist_ok=True)
            src = self.agent.memory._path(chat_id)
            if src.exists():
                import json as _json
                data = _json.loads(src.read_text(encoding="utf-8"))
                assets = self.toolbox.get_assets(chat_id)
                if assets:
                    data["assets"] = assets
                dst = sessions_dir / f"{name}.json"
                dst.write_text(_json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            # Reset conversation and assets
            self.agent.memory.reset(chat_id)
            self.toolbox.assets.pop(chat_id, None)
            self.toolbox._save_assets()
            self.toolbox.active_jobs.pop(chat_id, None)
            # New session = truly fresh: forget the published site too
            import shutil as _sh
            _sh.rmtree(self.toolbox.sites._dir(chat_id), ignore_errors=True)
            await query.edit_message_text(
                f"🆕 New session started.\nPrevious saved as `{name}`.\nConversation reset — start fresh!"
            )

        elif action == "load" and len(parts) == 3:
            name = parts[2]
            sessions_dir = self._sessions_dir()
            src = sessions_dir / f"{name}.json"
            if src.exists():
                import json as _json
                data = _json.loads(src.read_text(encoding="utf-8"))
                assets = data.pop("assets", {})
                if assets:
                    self.toolbox.assets[chat_id] = assets
                    self.toolbox._save_assets()
                dst = self.agent.memory._path(chat_id)
                dst.write_text(_json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
                await query.edit_message_text(f"✅ Session `{name}` loaded. History + {len(assets)} assets restored.", parse_mode="Markdown")
            else:
                await query.edit_message_text(f"❌ Session `{name}` not found.", parse_mode="Markdown")

        elif action == "del" and len(parts) == 3:
            name = parts[2]
            src = self._sessions_dir() / f"{name}.json"
            if src.exists():
                src.unlink()
                await query.edit_message_text(f"🗑️ Session `{name}` deleted.", parse_mode="Markdown")
            else:
                await query.edit_message_text(f"❌ Session `{name}` not found.", parse_mode="Markdown")

        elif action == "close":
            await query.edit_message_reply_markup(reply_markup=None)

        elif action == "menu":
            # Refresh the menu
            sessions_dir = self._sessions_dir()
            files = sorted(sessions_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True) if sessions_dir.exists() else []
            keyboard = []
            keyboard.append([InlineKeyboardButton("🆕 New session", callback_data="ses:new")])
            keyboard.append([InlineKeyboardButton("💾 Save current session", callback_data="ses:save")])
            if files:
                for f in files[:10]:
                    size_kb = f.stat().st_size / 1024
                    keyboard.append([
                        InlineKeyboardButton(f"📂 {f.stem} ({size_kb:.0f} KB)", callback_data=f"ses:load:{f.stem}"),
                        InlineKeyboardButton("🗑️", callback_data=f"ses:del:{f.stem}"),
                    ])
            keyboard.append([InlineKeyboardButton("❌ Close", callback_data="ses:close")])
            text = "📂 *Session Dashboard*\n\n"
            if files:
                text += f"{len(files)} saved session(s). Tap to load, 🗑️ to delete."
            else:
                text += "No saved sessions yet. Tap 💾 to save the current one."
            await query.edit_message_text(text, reply_markup=InlineKeyboardMarkup(keyboard), parse_mode="Markdown")

    async def image(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Direct image generation, without the LLM"""
        if not self._allowed(update):
            return
        prompt = " ".join(context.args or []).strip()
        if not prompt:
            await update.message.reply_text("Usage: /image a neon football logo")
            return
        chat = TelegramChat(context.bot, update.effective_chat.id)
        result = await self.toolbox.run("generate_image", {"prompt": prompt}, chat_id=update.effective_chat.id,
                                        user_id=update.effective_user.id, chat=chat)
        if "error" in result:
            await chat.say(f"Could not generate the image: {result['error']}")

    # --- conversation -------------------------------------------------------------------------------------
    async def message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not self._allowed(update) or not update.message or not update.message.text:
            return
        chat_id, user_id = update.effective_chat.id, update.effective_user.id
        chat = TelegramChat(context.bot, chat_id)
        async with self._lock(chat_id):
            await update.effective_chat.send_action("typing")
            try:
                answer = await self.agent.handle(update.message.text, chat_id=chat_id, user_id=user_id, chat=chat)
            except LLMError as exc:
                answer = str(exc)
            except Exception:
                log.exception("conversation failed")
                answer = "Something went wrong on my side. Nothing was lost, please try again."
        await chat.say(answer)

    async def photo_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle incoming photos: inject the image into the conversation so the LLM can see it."""
        if not self._allowed(update) or not update.message:
            return
        chat_id, user_id = update.effective_chat.id, update.effective_user.id
        chat = TelegramChat(context.bot, chat_id)
        photo = update.message.photo[-1]  # highest resolution
        file = await context.bot.get_file(photo.file_id)
        img_path = self.settings.data_dir / f"photo_{chat_id}_{int(asyncio.get_event_loop().time())}.jpg"
        img_path.parent.mkdir(parents=True, exist_ok=True)
        await file.download_to_drive(str(img_path))
        caption = update.message.caption or "(no caption)"
        # Also upload to get an https URL for edit_image
        import base64 as _b64
        with open(img_path, "rb") as f:
            img_b64 = _b64.b64encode(f.read()).decode()
        try:
            img_url = await self.toolbox.client.upload_image(img_b64)
            caption += f" [Image hosted at {img_url} — use this URL with edit_image if the user asks to edit it.]"
        except Exception as exc:
            log.warning("upload_image failed: %s", exc)
        async with self._lock(chat_id):
            await update.effective_chat.send_action("typing")
            try:
                answer = await self.agent.handle_photo(str(img_path), caption, chat_id=chat_id, user_id=user_id, chat=chat)
            except LLMError as exc:
                answer = str(exc)
            except Exception:
                log.exception("photo conversation failed")
                answer = "Something went wrong on my side. Nothing was lost, please try again."
        await chat.say(answer)

    async def button(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        await query.answer()
        if not self._allowed(update):
            return
        action, _, value = (query.data or "").partition(":")
        chat_id, user_id = update.effective_chat.id, update.effective_user.id
        chat = TelegramChat(context.bot, chat_id)

        if action == "net" and value in casper.NODES:
            self._set_network(chat_id, value)
            await query.edit_message_text(f"Network: {value}." + (" REAL CSPR will be spent." if value == "mainnet" else ""))
        elif action == "ses":
            await self.session_button(update, context)
        elif action == "no":
            self.toolbox.cancel(value, user_id)
            await query.edit_message_reply_markup(reply_markup=None)
            await chat.say("Cancelled.")
        elif action == "logo_ok":
            logo = self.toolbox.consume_pending_logo(value, user_id)
            if logo:
                await query.edit_message_reply_markup(reply_markup=None)
                self.agent.remember(chat_id, f"The user approved the logo: {logo.url}")
                await chat.say(f"✅ Logo approved: {logo.url}")
            else:
                await chat.say("This logo approval is no longer valid.")
        elif action == "logo_regen":
            logo = self.toolbox.get_pending_logo(value, user_id)
            if logo:
                await query.edit_message_reply_markup(reply_markup=None)
                await chat.say("🔄 Regenerating the logo...")
                async with self._lock(chat_id):
                    result = await self.toolbox.run(
                        "generate_image", {"prompt": logo.prompt}, chat_id=chat_id, user_id=user_id, chat=chat
                    )
                if "error" in result:
                    await chat.say(f"Could not regenerate: {result['error']}")
            else:
                await chat.say("This logo approval is no longer valid.")
        elif action == "site_ok":
            await query.edit_message_reply_markup(reply_markup=None)
            self.agent.remember(chat_id, "The user approved the website.")
            await chat.say("✅ Website approved! Say 'publie' to put it online, or ask me to change anything.")
        elif action == "site_regen":
            await query.edit_message_reply_markup(reply_markup=None)
            await chat.say("🔄 Regenerating the website...")
            async with self._lock(chat_id):
                # Get the last instructions from memory or use a generic one
                result = await self.toolbox.run(
                    "write_website", {"instructions": "Redesign the website with a fresh look", "modify": True},
                    chat_id=chat_id, user_id=user_id, chat=chat
                )
            if "error" in result:
                await chat.say(f"Could not regenerate: {result['error']}")
        elif action == "site_pub":
            await query.edit_message_reply_markup(reply_markup=None)
            await chat.say("🚀 Publishing...")
            async with self._lock(chat_id):
                result = await self.toolbox.run(
                    "publish_website", {}, chat_id=chat_id, user_id=user_id, chat=chat
                )
            if "error" in result:
                await chat.say(f"Could not publish: {result['error']}")
        elif action == "xfer_ok":
            # User confirmed the CSPR transfer — send it
            transfer = self.toolbox.pending_transfers.get(value)
            if not transfer or transfer.user_id != user_id:
                await query.edit_message_reply_markup(reply_markup=None)
                await chat.say("This transfer is no longer valid.")
                return
            await query.edit_message_reply_markup(reply_markup=None)
            await chat.say("💸 Sending transfer...")
            deploy = self.toolbox._pending_deploys.get(value)
            if not deploy:
                await chat.say("❌ Transfer deploy not found. Please try again.")
                return
            try:
                await casper.put_deploy(casper.NODES[transfer.network], deploy)
                self.agent.remember(chat_id, f"User confirmed transfer of {transfer.amount_cspr} CSPR to {transfer.recipient}. Deploy hash: {transfer.deploy_hash}")
                await chat.say(f"✅ Transfer sent!\nAmount: {transfer.amount_cspr} CSPR\nTo: {transfer.recipient[:20]}...{transfer.recipient[-8:]}\nDeploy: {transfer.deploy_hash[:16]}...\n\nUse track_deploy to check if it went through.")
            except Exception as exc:
                await chat.say(f"❌ Transfer failed: {exc}")
            finally:
                self.toolbox.pending_transfers.pop(value, None)
                self.toolbox._pending_deploys.pop(value, None)
        elif action == "xfer_no":
            transfer = self.toolbox.pending_transfers.get(value)
            await query.edit_message_reply_markup(reply_markup=None)
            if transfer:
                self.toolbox.pending_transfers.pop(value, None)
                self.toolbox._pending_deploys.pop(value, None)
                self.agent.remember(chat_id, "User cancelled the CSPR transfer.")
            await chat.say("❌ Transfer cancelled.")
        elif action == "ok":
            # Token creation is now handled by the Mini App (Ghostminter /tokens/build → sign → /tokens/submit)
            # This button should not appear anymore, but if it does, just tell the user to use the Mini App
            await query.edit_message_reply_markup(reply_markup=None)
            await chat.say("Token creation is handled by the Mini App. Tap '🚀 Sign & Create' to open it.")

    async def video_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle incoming videos: upload and inject the URL into the conversation."""
        if not self._allowed(update) or not update.message:
            return
        chat_id, user_id = update.effective_chat.id, update.effective_user.id
        chat = TelegramChat(context.bot, chat_id)
        video = update.message.video or update.message.document
        if not video:
            return
        file = await context.bot.get_file(video.file_id)
        ext = ".mp4" if hasattr(video, 'file_name') and (video.file_name or "").endswith(".mp4") else ".mp4"
        vid_path = self.settings.data_dir / f"video_{chat_id}_{int(asyncio.get_event_loop().time())}{ext}"
        vid_path.parent.mkdir(parents=True, exist_ok=True)
        await file.download_to_drive(str(vid_path))
        caption = update.message.caption or "(no caption)"
        # Upload to get an https URL
        import base64 as _b64
        with open(vid_path, "rb") as f:
            vid_b64 = _b64.b64encode(f.read()).decode()
        try:
            vid_url = await self.toolbox.client.upload_image(vid_b64)
            caption += f" [Video hosted at {vid_url} — use this URL if needed.]"
            self.toolbox.store_asset(chat_id, "user_video", vid_url)
        except Exception as exc:
            log.warning("upload video failed: %s", exc)
        async with self._lock(chat_id):
            await update.effective_chat.send_action("typing")
            try:
                answer = await self.agent.handle(caption + " (the user sent a video)", chat_id=chat_id, user_id=user_id, chat=chat)
            except LLMError as exc:
                answer = str(exc)
            except Exception:
                log.exception("video conversation failed")
                answer = "Something went wrong on my side. Nothing was lost, please try again."
        await chat.say(answer)

    async def document_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle incoming documents (PDF, ZIP, PNG, etc.): download, describe, and inject into conversation."""
        if not self._allowed(update) or not update.message or not update.message.document:
            return
        chat_id, user_id = update.effective_chat.id, update.effective_user.id
        chat = TelegramChat(context.bot, chat_id)
        doc = update.message.document
        file = await context.bot.get_file(doc.file_id)
        # Preserve original extension, fallback to .bin
        orig_name = doc.file_name or "file"
        ext = "." + orig_name.rsplit(".", 1)[-1] if "." in orig_name else ".bin"
        doc_path = self.settings.data_dir / f"doc_{chat_id}_{int(asyncio.get_event_loop().time())}{ext}"
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        await file.download_to_drive(str(doc_path))
        caption = update.message.caption or "(no caption)"
        file_size_kb = doc_path.stat().st_size / 1024
        # Build a description of the file for the LLM
        file_info = (f"The user sent a file: {orig_name} ({file_size_kb:.0f} KB, saved at {doc_path}). "
                     f"Caption: {caption}. ")
        # If it's an image (png, jpg, jpeg, gif, webp), inject it so the LLM can see it
        img_exts = (".png", ".jpg", ".jpeg", ".gif", ".webp")
        if ext.lower() in img_exts:
            try:
                img_url = await self.toolbox.client.upload_image(
                    doc_path.read_bytes()
                )
                file_info += f"[Image hosted at {img_url} — use this URL with edit_image if the user asks to edit it.]"
                self.toolbox.store_asset(chat_id, "user_image", img_url)
            except Exception as exc:
                log.warning("upload document image failed: %s", exc)
            async with self._lock(chat_id):
                await update.effective_chat.send_action("typing")
                try:
                    answer = await self.agent.handle_photo(str(doc_path), file_info, chat_id=chat_id, user_id=user_id, chat=chat)
                except LLMError as exc:
                    answer = str(exc)
                except Exception:
                    log.exception("document conversation failed")
                    answer = "Something went wrong on my side. Nothing was lost, please try again."
            await chat.say(answer)
            return
        # For non-image files (PDF, ZIP, etc.), tell the LLM what was received
        # The LLM can't read the file content directly, but it knows it exists
        file_info += ("The file is saved locally but I cannot read its contents directly. "
                      "If the user asks about the contents, tell them to describe what they need "
                      "or to paste the relevant text.")
        async with self._lock(chat_id):
            await update.effective_chat.send_action("typing")
            try:
                answer = await self.agent.handle(file_info, chat_id=chat_id, user_id=user_id, chat=chat)
            except LLMError as exc:
                answer = str(exc)
            except Exception:
                log.exception("document conversation failed")
                answer = "Something went wrong on my side. Nothing was lost, please try again."
        await chat.say(answer)

    def build(self) -> Application:
        app = Application.builder().token(self.settings.telegram_token).concurrent_updates(True).build()
        for name, handler in (("start", self.start), ("help", self.help), ("wallet", self.wallet),
                              ("network", self.network), ("reset", self.reset), ("image", self.image),
                              ("save", self.save_session), ("load", self.load_session),
                              ("sessions", self.list_sessions)):
            app.add_handler(CommandHandler(name, handler))
        app.add_handler(CallbackQueryHandler(self.button))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.message))
        app.add_handler(MessageHandler(filters.PHOTO, self.photo_message))
        app.add_handler(MessageHandler(filters.VIDEO | (filters.Document.VIDEO), self.video_message))
        app.add_handler(MessageHandler(filters.Document.ALL & ~(filters.Document.VIDEO | filters.Document.IMAGE), self.document_message))
        return app
