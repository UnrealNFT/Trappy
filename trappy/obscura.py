"""Local Obscura web search for Trappy.

Runs `obscura fetch` locally (headless browser) to search the web and extract page content.
Used by the Trappy agent to give the LLM web search capabilities without using RAM on Render.

Flow:
  1. obscura fetch "https://www.bing.com/search?q=..." --dump markdown → rendered search results
  2. Parse the markdown to extract result URLs and titles
  3. For each result URL: obscura fetch <url> --dump text → page content
  4. Return everything to the LLM
"""
import asyncio
import base64
import logging
import os
import re
import shutil
from typing import Optional
from urllib.parse import quote_plus

logger = logging.getLogger(__name__)

MAX_PAGES = 3
MAX_CONTENT_CHARS = 8000
FETCH_TIMEOUT = 60

_WS_RE = re.compile(r"\s+")


def _find_obscura_bin() -> str:
    """Find the obscura binary."""
    b = os.getenv("OBSCURA_BIN", "")
    if b and os.path.exists(b):
        return b
    b = shutil.which("obscura")
    if b:
        return b
    candidates = [
        os.path.join(os.getcwd(), "obscura.exe"),
        os.path.join(os.getcwd(), "obscura"),
        # Local build locations
        os.path.join(os.path.expanduser("~"), "azz", "obscura-main", "target", "release", "obscura.exe"),
        os.path.join(os.path.expanduser("~"), "azz", "obscura-main", "target", "release", "deps", "obscura.exe"),
        os.path.join(os.path.expanduser("~"), "obscura", "target", "release", "obscura.exe"),
        "/usr/local/bin/obscura",
        "/usr/bin/obscura",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return ""


async def _obscura_fetch_url(url: str, dump: str = "text", timeout: int = FETCH_TIMEOUT) -> Optional[str]:
    """Run `obscura fetch <url> --dump <dump> --quiet` and return stdout."""
    bin_path = _find_obscura_bin()
    if not bin_path:
        logger.error("Obscura binary not found. Set OBSCURA_BIN or add obscura to PATH.")
        return None
    try:
        cmd = [bin_path, "fetch", url, "--dump", dump, "--quiet", "--stealth",
               "--user-agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"]
        proxy = os.getenv("OBSCURA_PROXY", "")
        if proxy:
            cmd.extend(["--proxy", proxy])
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        output = stdout.decode("utf-8", errors="replace")
        if not output or len(output) < 20:
            return None
        return output
    except asyncio.TimeoutError:
        logger.debug("Obscura timed out for %s", url)
        return None
    except Exception as exc:
        logger.debug("Obscura fetch failed for %s: %s", url, exc)
        return None


def _decode_bing_url(bing_url: str) -> str:
    """Extract the real URL from a Bing redirect (ck/a?...&u=a1<base64>)."""
    u_match = re.search(r'[?&]u=a1([A-Za-z0-9+/=_-]+)', bing_url)
    if u_match:
        try:
            encoded = u_match.group(1).replace("_", "/").replace("-", "+")
            padding = 4 - len(encoded) % 4
            if padding < 4:
                encoded += "=" * padding
            real_url = base64.b64decode(encoded).decode("utf-8", errors="replace")
            if real_url.startswith("http"):
                return real_url
        except Exception:
            pass
    return bing_url


def _parse_bing_markdown(md: str) -> list:
    """Extract search results from Bing's markdown output."""
    results = []
    link_pattern = re.compile(r'\[([^\]]{5,200})\]\((https?://[^\)]{10,500})\)', re.S)
    seen_urls = set()

    skip_titles = {"Images", "Videos", "Maps", "News", "Shopping", "Flights", "More", "Tools",
                   "All", "AI Mode", "About Search Results", "Rewards", "Français",
                   "About search results", "Results ranked by relevance"}

    for title, url in link_pattern.findall(md):
        if "javascript:" in url:
            continue
        clean_title = _WS_RE.sub(" ", title).strip()
        if len(clean_title) < 3:
            continue
        if clean_title in skip_titles or clean_title.startswith("!["):
            continue

        if "bing.com/ck/a" in url:
            url = _decode_bing_url(url)
        if "bing.com" in url:
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        results.append({"url": url, "title": clean_title, "snippet": ""})
        if len(results) >= MAX_PAGES:
            break

    return results


_search_cache: dict[str, dict] = {}
_search_cache_time: dict[str, float] = {}
_last_search_time: float = 0
CACHE_TTL = 1800  # 30 minutes - avoid Bing rate-limit on repeated searches

async def search_web(query: str) -> dict:
    """Search the web using Brave Search API (no rate-limit, free 1000 req/month).

    Returns: {"query": str, "results": [{"url", "title", "snippet", "content"}]}
    """
    import time as _time
    import httpx
    now = _time.time()
    if query in _search_cache and (now - _search_cache_time.get(query, 0)) < CACHE_TTL:
        return _search_cache[query]

    brave_key = os.getenv("BRAVE_SEARCH_API_KEY", "")
    results = []

    # Strategy 1: Brave Search API (free, no rate-limit, best option)
    if brave_key:
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(
                    "https://api.search.brave.com/res/v1/web/search",
                    params={"q": query, "count": MAX_PAGES},
                    headers={
                        "X-Subscription-Token": brave_key,
                        "Accept": "application/json",
                        "Accept-Encoding": "gzip",
                    },
                )
                if resp.status_code == 200:
                    data = resp.json()
                    for item in data.get("web", {}).get("results", [])[:MAX_PAGES]:
                        results.append({
                            "url": item.get("url", ""),
                            "title": item.get("title", ""),
                            "snippet": item.get("description", "")[:200],
                            "content": "",
                        })
        except Exception as exc:
            logger.warning("Brave search failed: %s", exc)

    # Strategy 2: DuckDuckGo Lite via Obscura (fallback if Brave failed)
    if not results:
        bin_path = _find_obscura_bin()
        if bin_path:
            ddg_url = f"https://lite.duckduckgo.com/lite/?q={quote_plus(query)}"
            markdown = await _obscura_fetch_url(ddg_url, dump="markdown", timeout=FETCH_TIMEOUT)
            if markdown:
                import re as _re
                for m in _re.finditer(r'<a[^>]*class="result-link"[^>]*href="([^"]+)"[^>]*>([^<]+)</a>', markdown):
                    url = m.group(1)
                    title = _WS_RE.sub(" ", m.group(2)).strip()
                    if url and title and not url.startswith("javascript:") and "duckduckgo" not in url:
                        results.append({"url": url, "title": title, "snippet": "", "content": ""})

    # Strategy 3: Bing via Obscura (last resort)
    if not results:
        bin_path = _find_obscura_bin()
        if bin_path:
            search_url = f"https://www.bing.com/search?q={quote_plus(query)}&count={MAX_PAGES}"
            markdown = await _obscura_fetch_url(search_url, dump="markdown", timeout=FETCH_TIMEOUT)
            if markdown:
                results = _parse_bing_markdown(markdown)

    if not results:
        result = {"query": query, "results": [], "error": "Search engines blocked or unreachable"}
        _search_cache[query] = result
        _search_cache_time[query] = now
        return result

    # Fetch content for top 3 results via Obscura
    fetch_tasks = [_obscura_fetch_url(r["url"], dump="text", timeout=FETCH_TIMEOUT) for r in results[:3]]
    contents = await asyncio.gather(*fetch_tasks, return_exceptions=True)
    for r, content in zip(results, contents):
        if isinstance(content, str) and content:
            text = _WS_RE.sub(" ", content).strip()
            r["content"] = text[:MAX_CONTENT_CHARS]
            if not r.get("snippet"):
                r["snippet"] = text[:200]

    result = {"query": query, "results": results[:MAX_PAGES]}
    _search_cache[query] = result
    _search_cache_time[query] = now
    return result


WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the web for current information using Obscura (headless browser with JS rendering). "
            "Use this when you need recent news, trends, prices, or any information that may have changed "
            "after your training data. Returns snippets and page content from the top results."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query (in English for best results)"},
            },
            "required": ["query"],
        },
    },
}


async def _http_get(url: str, timeout: int = 30) -> Optional[str]:
    """Direct HTTP GET (no headless browser) — for APIs and raw file URLs that don't need JS."""
    import httpx
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(url, headers={"User-Agent": "Trappy/1.0"})
            if resp.status_code == 200 and len(resp.text) > 20:
                return resp.text
    except Exception:
        return None
    return None


async def browse_page(url: str) -> dict:
    """Fetch a specific URL with Obscura (headless browser, JS rendered) and return its text content."""
    if not url.startswith("http"):
        return {"url": url, "error": "Give a valid http(s) URL"}
    
    content = None  # initialize so the fallback logic always works

    # For GitHub URLs, use direct HTTP (raw.githubusercontent.com / api.github.com)
    if "github.com" in url:
        if "/blob/" in url:
            raw_url = url.replace("github.com/", "raw.githubusercontent.com/").replace("/blob/", "/")
            content = await _http_get(raw_url, timeout=30)
            if content:
                text = _WS_RE.sub(" ", content).strip()
                return {"url": url, "content": text[:MAX_CONTENT_CHARS * 2], "length": len(text)}
        elif "/tree/" in url:
            import re as _re
            m = _re.search(r"github\.com/([^/]+)/([^/]+)/tree/([^/]+)/(.+)", url)
            if m:
                owner, repo, branch, path = m.groups()
                api_url = f"https://api.github.com/repos/{owner}/{repo}/contents/{path}?ref={branch}"
                api_content = await _http_get(api_url, timeout=30)
                if api_content:
                    return {"url": url, "content": api_content[:MAX_CONTENT_CHARS * 2], "length": len(api_content)}
        else:
            import re as _re
            m = _re.search(r"github\.com/([^/]+)/([^/]+)", url)
            if m:
                owner, repo = m.groups()
                api_url = f"https://api.github.com/repos/{owner}/{repo}/contents"
                api_content = await _http_get(api_url, timeout=30)
                if api_content:
                    raw_readme = f"https://raw.githubusercontent.com/{owner}/{repo}/main/README.md"
                    readme = await _http_get(raw_readme, timeout=30)
                    combined = f"=== REPO FILES ===\n{api_content[:4000]}\n\n=== README ===\n{readme or '(not found)'}"
                    return {"url": url, "content": combined[:MAX_CONTENT_CHARS * 2], "length": len(combined)}

    # For ALL non-GitHub URLs, try httpx FIRST (it works on most sites), then Obscura as fallback
    if "github.com" not in url:
        content = await _http_get(url, timeout=30)
        if not content:
            content = await _obscura_fetch_url(url, dump="markdown", timeout=FETCH_TIMEOUT)
        if not content:
            # Last resort: codetabs proxy
            proxy_url = f"https://api.codetabs.com/v1/proxy?quest={url}"
            content = await _http_get(proxy_url, timeout=30)
    elif content is None:
        # GitHub URL that didn't match any pattern — try Obscura as fallback
        content = await _obscura_fetch_url(url, dump="markdown", timeout=FETCH_TIMEOUT)
    if not content:
        return {"url": url, "error": "Could not fetch the page (blocked by anti-bot or unreachable)"}
    text = _WS_RE.sub(" ", content).strip()
    return {"url": url, "content": text[:MAX_CONTENT_CHARS * 2], "length": len(text)}


BROWSE_PAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "browse_page",
        "description": (
            "Visit a specific URL with a headless browser (JS rendered) and return the page content. "
            "Use this to read an article, check a token page, or extract info from any public URL. "
            "For GitHub URLs, it automatically fetches the raw code via raw.githubusercontent.com (no anti-bot). "
            "Can read full source code files, READMEs, and any public page."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The https URL to visit"},
            },
            "required": ["url"],
        },
    },
}


async def screenshot_page(url: str, full_page: bool = True) -> dict:
    """Take a screenshot of a URL with Obscura (headless browser, JS rendered) and return the PNG path + page text."""
    if not url.startswith("http"):
        return {"url": url, "error": "Give a valid http(s) URL"}
    bin_path = _find_obscura_bin()
    if not bin_path:
        return {"url": url, "error": "Obscura binary not found"}
    out_path = os.path.join(os.getenv("DATA_DIR", os.getcwd()), f"screenshot_{int(asyncio.get_event_loop().time())}.png")
    ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    try:
        cmd = [bin_path, "fetch", url, "--screenshot", out_path, "--quiet"]
        proxy = os.getenv("OBSCURA_PROXY", "")
        if proxy:
            cmd.extend(["--proxy", proxy])
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await asyncio.wait_for(proc.communicate(), timeout=FETCH_TIMEOUT)
        result = {"url": url}
        if os.path.exists(out_path) and os.path.getsize(out_path) > 100:
            result["screenshot_path"] = out_path
            result["bytes"] = os.path.getsize(out_path)
        else:
            result["error"] = "Screenshot failed (file not created or empty)"
        # Also fetch the text content via proxy (cspr.live blocks direct access)
        content = await _http_get(f"https://api.codetabs.com/v1/proxy?quest={url}", timeout=30)
        if not content:
            content = await _obscura_fetch_url(url, dump="text", timeout=FETCH_TIMEOUT)
        if content:
            text = _WS_RE.sub(" ", content).strip()
            result["content"] = text[:MAX_CONTENT_CHARS * 2]
            result["content_length"] = len(text)
        return result
    except asyncio.TimeoutError:
        return {"url": url, "error": "Screenshot timed out"}
    except Exception as exc:
        return {"url": url, "error": f"Screenshot failed: {exc}"}


SCREENSHOT_PAGE_TOOL = {
    "type": "function",
    "function": {
        "name": "screenshot_page",
        "description": (
            "Take a screenshot of any public URL with a headless browser (stealth mode, JS rendered). "
            "Returns a PNG file sent to the user AND the text content of the page so you can read it. "
            "Use this to capture what a website looks like, check a token page, or extract info. "
            "The text content is returned in 'content' even if the screenshot fails (anti-bot blocks)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The https URL to screenshot"},
            },
            "required": ["url"],
        },
    },
}