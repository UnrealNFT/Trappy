"""A simple static website: the LLM writes one self-contained HTML file, Netlify hosts it for free.

The site has no JavaScript and loads nothing but images, so there is nothing to attack on the visitor's side and
nothing to run on yours. Publishing needs a free Netlify personal access token (NETLIFY_TOKEN in .env).
"""

from __future__ import annotations

import asyncio
import io
import json
import re
import secrets
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx

from .brain import LLM

MAX_HTML_BYTES = 200_000
NETLIFY_API = "https://api.netlify.com/api/v1"
SHIP_PAGE_API = "https://ship.page/deploy"

WRITER_PROMPT = """You are a web designer. You write ONE complete, self-contained, static web page.
Rules:
- Output ONLY the HTML document, starting with <!DOCTYPE html>. No explanation, no Markdown fence.
- All CSS goes in one <style> tag. NO JavaScript at all (no <script>, no inline on* handlers).
- Responsive (mobile first), modern, with a strong visual identity that matches the theme of the request.
- Use only image and link URLs that appear in the request. Never invent addresses, prices, partnerships or promises.
- Do not load fonts, scripts or styles from other websites: use system fonts and CSS gradients.
- Write the text in the language of the request."""


class WebsiteError(Exception):
    """The site could not be written or published. The message is safe to show."""


_FENCE = re.compile(r"```(?:html)?\s*(.*?)```", re.S | re.I)
_SCRIPT = re.compile(r"<script\b.*?</script\s*>|<script\b[^>]*/?>", re.S | re.I)
_HANDLER = re.compile(r"\son[a-z]+\s*=\s*(\"[^\"]*\"|'[^']*'|[^\s>]+)", re.I)
_JS_URL = re.compile(r"""(href|src|action)\s*=\s*(["']?)\s*javascript:""", re.I)


def clean_html(raw: str) -> str:
    """Take the HTML out of the model's answer and strip everything that could run code"""
    text = (raw or "").strip()
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    start = text.lower().find("<!doctype")
    if start == -1:
        start = text.lower().find("<html")
    if start == -1:
        raise WebsiteError("The model did not return a web page, please try again")
    text = text[start:]
    end = text.lower().rfind("</html>")
    if end != -1:
        text = text[:end + len("</html>")]
    else:
        # HTML was cut off (model ran out of tokens) — close it gracefully instead of crashing
        # Remove any trailing incomplete tags
        text = re.sub(r"<[^>]*$", "", text)  # drop incomplete last tag
        text += "\n</body>\n</html>"
    text = _SCRIPT.sub("", text)
    text = _HANDLER.sub("", text)
    text = _JS_URL.sub(r"\1=\2#", text)
    if len(text.encode()) > MAX_HTML_BYTES:
        raise WebsiteError("The page is too big, ask for something simpler")
    return text


async def write_page(llm: LLM, instructions: str, current: str | None = None) -> str:
    """A new page, or a modified version of ``current``"""
    if current:
        user = (f"Here is the current page:\n\n{current}\n\nApply these changes and return the whole updated page:\n"
                f"{instructions}")
    else:
        user = instructions
    # Retry up to 3 times: some models (e.g. GLM 5.3 Flash) sometimes return empty
    # or use all tokens on reasoning without producing HTML.
    last_error = None
    for attempt in range(3):
        try:
            reply = await llm.chat(
                [{"role": "system", "content": WRITER_PROMPT}, {"role": "user", "content": user}],
                tools=[], max_tokens=16000,
            )
            content = reply.get("content", "")
            if content and content.strip() and content.strip().lower().startswith(("<!doctype", "<html")):
                return clean_html(content)
            # If the model returned reasoning but no HTML, retry with a shorter prompt
            if attempt < 2:
                user = (f"IMPORTANT: Output ONLY the HTML document, starting with <!DOCTYPE html>. "
                        f"No explanation, no reasoning. Just the HTML code.\n\n{user}")
                continue
            return clean_html(content)
        except WebsiteError as exc:
            last_error = exc
            if attempt < 2:
                continue
            raise
    raise last_error or WebsiteError("The model did not return a web page, please try again")


@dataclass
class Site:
    html: str
    url: str = ""
    netlify_site_id: str = ""
    claim_token: str = ""
    claim_url: str = ""


class SiteStore:
    """One site per chat, kept on disk: ``<dir>/<chat_id>/index.html`` and ``site.json`` (the hosting details)"""

    def __init__(self, root: Path):
        self.root = root

    def _dir(self, chat_id: int) -> Path:
        return self.root / str(chat_id)

    def load(self, chat_id: int) -> Site | None:
        folder = self._dir(chat_id)
        try:
            html = (folder / "index.html").read_text(encoding="utf-8")
        except OSError:
            return None
        try:
            meta = json.loads((folder / "site.json").read_text())
        except (OSError, ValueError):
            meta = {}
        return Site(html, str(meta.get("url", "")), str(meta.get("netlify_site_id", "")),
                     str(meta.get("claim_token", "")), str(meta.get("claim_url", "")))

    def save(self, chat_id: int, site: Site) -> Path:
        folder = self._dir(chat_id)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "index.html").write_text(site.html, encoding="utf-8")
        (folder / "site.json").write_text(json.dumps({"url": site.url, "netlify_site_id": site.netlify_site_id,
             "claim_token": site.claim_token, "claim_url": site.claim_url}))
        return folder / "index.html"


def _slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:30].strip("-")
    return f"{slug or 'trappy-site'}-{secrets.token_hex(2)}"


class ShipPage:
    """Free static hosting on ship.page: one POST, no API key, get a live URL back.

    POST https://ship.page/deploy with Content-Type: text/html and the HTML as body.
    Returns {"url": "https://something.ship.place/"}.
    """

    def __init__(self, http: httpx.AsyncClient):
        self.http = http

    async def publish(self, site: Site, name: str) -> Site:
        """Upload ``site.html`` to ship.page and return the site with its public URL."""
        try:
            response = await self.http.post(
                SHIP_PAGE_API,
                content=site.html,
                headers={"Content-Type": "text/html"},
                timeout=60.0,
            )
        except httpx.HTTPError as exc:
            raise WebsiteError(f"ship.page is unreachable ({type(exc).__name__})") from exc
        if response.status_code >= 400:
            raise WebsiteError(f"ship.page answered {response.status_code}: {response.text[:200]}")
        try:
            data = response.json()
        except ValueError as exc:
            raise WebsiteError("ship.page returned an unreadable answer") from exc
        url = data.get("url") or ""
        if not url:
            raise WebsiteError("ship.page did not return a URL")
        claim_token = data.get("claim_token") or ""
        claim_url = data.get("claim_url") or ""
        return Site(site.html, url, "", claim_token, claim_url)
