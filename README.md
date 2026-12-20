# Trappy 🤖

**Autonomous Telegram agent for the Casper blockchain.**  
Powered by 27 tools + x402 payments. Deployed on Render 24/7.

A small, open-source **Telegram agent** that creates images, music, videos, 3D models, websites and **Casper tokens** for you, and pays for everything by itself with **x402** (native CSPR payments). You talk to it in plain language, an LLM understands you, and the bot does the rest with the wallet key you gave it. The key never leaves your machine.

> "make me a logo of a football with neon colors" → an image, paid $0.01 in CSPR
> "create a token about football fans" → a token on Casper (testnet or mainnet), live on Ghostminter
> "make a website for it" → a static page (HTML/CSS), free; "put it online" publishes it on ship.page

It talks to the [TrappistAI](https://trappist.land) agent API for the paid services, and to Ghostminter for the
token launch. LLM: any OpenAI-compatible endpoint with tool calling works (set `LLM_MODEL` in `.env`).

## Quick start

```bash
git clone https://github.com/UnrealNFT/Trappy.git && cd Trappy
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                      # then fill it in
python -m trappy
```

The `.env` needs:

| Variable | What |
|---|---|
| `TELEGRAM_BOT_TOKEN` | from [@BotFather](https://t.me/BotFather) |
| `ALLOWED_USER_IDS` | your Telegram user id ([@userinfobot](https://t.me/userinfobot)). Only these people are answered |
| `OPENROUTER_API_KEY` | the LLM, from [openrouter.ai/keys](https://openrouter.ai/keys) |
| `CASPER_KEY_PATH` or `CASPER_PRIVATE_KEY` | your Casper wallet key (PEM file, PEM text, or 64 hex characters) |
| `BRAVE_SEARCH_API_KEY` | Brave Search API key (free 1000 req/month) |
| `OBSCURA_BIN` | path to the Obscura binary (headless browser for web search + screenshots) |
| `TRAPPY_SYSTEM_PROMPT` | (optional) custom system prompt. If not set, uses the built-in default |

`TRAPPIST_API` already points to the public TrappistAI endpoint. Start on the **testnet** (the default): free test
CSPR, nothing real is spent. Fund the wallet from the Casper testnet faucet.

## Using it

Talk to it, or use the commands:

| | |
|---|---|
| `/wallet` | address and balances on both networks |
| `/network` | switch testnet / mainnet for this chat |
| `/image <prompt>` | generate an image directly |
| `/save <name>` | save the current conversation |
| `/load <name>` | load a saved conversation |
| `/sessions` | session dashboard (inline buttons) |
| `/reset` | forget the conversation |

## Tools (27)

The LLM chooses which tool to call based on what you say. You don't need commands — just talk.

| Tool | Price | What it does |
|---|---|---|
| `generate_image` | $0.01 | FLUX.1 Schnell image generation |
| `edit_image` | $0.03 | FLUX Kontext Dev image editing |
| `remove_background` | $0.015 | Transparent PNG background removal |
| `generate_music` | $0.35 | HeartMuLa / MiniMax 2.5 HD music (background) |
| `generate_3d` | $0.50-$0.75 | Hunyuan 3D / Tripo3D models (background) |
| `generate_video` | $0.50-$1 | Seedance 1.5 Pro video (background) |
| `tts` | $0.005 | Edge TTS voice notes |
| `check_job` | free | Poll music/3D/video job status |
| `list_assets` | free | List all generated assets in conversation |
| `prepare_token` | — | Prepare Casper token creation (Ghostminter) |
| `current_network` | free | Check current network (testnet/mainnet) |
| `switch_network` | free | Switch network |
| `wallet_info` | free | Wallet address + balance |
| `write_website` | free | Write static HTML website (ZIP + HTML + Approve/Regenerate/Publish buttons) |
| `publish_website` | free | Publish on ship.page |
| `web_search` | free | Brave Search API + headless browser |
| `browse_page` | free | Read any URL (httpx + headless browser) |
| `screenshot_page` | free | Screenshot any URL |
| `get_account_info` | free | Casper account info (mainnet + testnet, Ed25519 + secp256k1) |
| `get_latest_block` | free | Latest Casper block |
| `get_token_info` | free | CEP-18 token info by contract hash |
| `get_cspr_price` | free | Current CSPR price in USD (cspr.cloud API) |
| `get_token_holders` | free | List holders of a CEP-18 token (cspr.cloud API) |
| `find_token` | free | Find a token on Ghostminter by symbol |
| `transfer_cspr` | CSPR | Transfer CSPR to any address (prepare → confirm → sign → send) |
| `track_deploy` | free | Check deploy status (pending/executed/failed) |
| `get_tweets` | free | Read tweets from any X/Twitter account (fxtwitter API, no key needed) |

## Sessions

Conversations can be saved and restored:

- `/save <name>` — saves the current conversation + all generated assets
- `/load <name>` — restores a saved conversation + assets
- `/sessions` — inline dashboard with save/load/delete buttons

Assets (logo, video, music, 3D) are re-uploaded to catbox.moe for permanent URLs that never expire.

To create a token the bot needs a name, a symbol (3 to 8 letters), a description and a logo (it can generate one).
It then shows a **summary with a Confirm button**. Only your tap creates the token.

## How the payments work

```
You ──► Trappy ──► TrappistAI endpoint ──► 402 Payment Required (price in CSPR)
                   Trappy signs a CSPR transfer with your key and sends it to a Casper node
                   Trappy repeats the request with the proof ──► result (image, transaction...)
```

* **Images, logos, music, video, 3D, TTS**: paid per request with x402, about $0.01 for an image, $0.35 for music, $0.50-$1 for video. Paid
  automatically up to `AUTO_PAY_USD` (default $0.05).
* **Creating a token**: the creation itself is paid **on-chain to Ghostminter** by your wallet when the transaction is
  sent (a mint fee of up to 300 CSPR and your initial buy, 1,000 CSPR minimum). On **mainnet** the TrappistAI service
  fee (about $0.10) is also paid with x402. The testnet is free.
* x402 payments are **always settled on mainnet**, whatever network the token is created on, so even a testnet
  session needs a few real CSPR (about 7 CSPR per image).

## Security model (read this)

Trappy holds a private key and spends from it, so it is built to fail closed:

1. **Use a dedicated wallet** with only what you are ready to spend. This is the most important rule.
2. **Allow-list.** Only `ALLOWED_USER_IDS` are answered, and the bot refuses to start without it.
3. **The LLM never spends on its own.** It can only *prepare* a token; a human button creates it, once, within 15
   minutes, and only the user who asked can press it. Small x402 payments (up to `AUTO_PAY_USD`) are automatic.
4. **Hard limits.** One x402 payment above `MAX_X402_USD` (default $1) is refused, and the balance is checked before
   paying.
5. **The network is never chosen by the LLM.** Only `/network` changes it; the tools have no network argument.
6. **Nothing is signed blindly.** The creation transaction comes from a server, so before signing the bot reads it
   and checks that it is yours, on the right chain, calls the Ghostminter minter contract (read from Ghostminter
   itself, not from TrappistAI), pays no more than the mint fee, and carries exactly the name, symbol, description,
   links, logo and amounts you confirmed. Any difference: nothing is signed.
7. **The creation program is pinned.** The transaction runs a program that cannot be read. The first time, its
   fingerprint is remembered (`data/trusted_programs.json`); if it ever changes, the bot refuses to sign until you
   look into it.
8. **Secrets stay local.** The key is only used to sign here; logs never contain the Telegram token or the keys.

Nothing here can make a program that has your key safe against a compromised machine.

## Project layout

```
trappy/
  casper.py       keys, signatures, the payment Deploy, transaction signing and checking, node RPC
  x402.py         the 402 flow: read the price, pay, send the proof
  trappist.py     client of the TrappistAI agent API (image, create-token, status)
  token_flow.py   confirm -> build -> CHECK -> sign -> send -> follow, plus the pinned program
  tools.py        what the LLM can call, and the human confirmation gate
  agent.py        the LLM loop (bounded) and the system prompt
  brain.py        the LLM client (OpenAI-compatible)
  memory.py       one conversation file per chat
  bot.py          Telegram: commands, conversation, confirmation buttons
  config.py       settings from the environment
```

Signing is done in pure Python (`cryptography`), and checked against test vectors produced by the official
`casper-js-sdk` (`tests/fixtures`): the same hashes, the same signatures.

## Adding a capability

A paid service is one call to `TrappistClient._post` (x402 included). To add one:

1. add a method to `trappist.py` (for example `generate_music`),
2. add a tool in `tools.py` (a schema in `TOOLS` and a handler in `Toolbox.run`),
3. mention it in the system prompt in `agent.py`.

Anything that spends more than a few cents should go through the same *prepare, then confirm* gate as the token.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

119 tests cover the signing against the SDK vectors, the checks that refuse a tampered transaction, the x402 flow,
the confirmation gate, access control and the LLM loop. No network is needed.

## Roadmap

- ✅ Music, video, 3D and text-to-speech through x402 endpoints (HeartMuLa, MiniMax, Seedance, Hunyuan, Tripo3D, Edge TTS)
- ✅ Photo and video upload from Telegram gallery (vision + edit_image)
- ✅ Session management (/save, /load, /sessions with inline dashboard)
- ✅ Permanent asset storage (backend R2/CloudFront + catbox.moe fallback)
- ✅ Network awareness (current_network + switch_network tools)
- ✅ Web search (Brave Search API + Obscura headless browser)
- ✅ Screenshot any URL (Obscura)
- ✅ Browse any page (httpx + Obscura, GitHub raw auto)
- ✅ On-chain data (get_account_info, get_token_info, get_latest_block — mainnet + testnet, Ed25519 + secp256k1)
- ✅ CSPR price (get_cspr_price — cspr.cloud API)
- ✅ Token holders (get_token_holders — cspr.cloud API)
- ✅ Transfer CSPR (transfer_cspr — prepare → confirm → sign → send, human gate)
- ✅ Track deploy (track_deploy — pending/executed/failed status)
- ✅ Find token on Ghostminter (find_token — by symbol)
- ✅ Website with ZIP + Approve/Regenerate/Publish buttons
- ✅ Deploy Trappy on Render for 24/7 availability
- 🔜 Integrate Trappy into TrappistAI bot (free vs paid tiers via /llm)
- 🔜 Replace ship.page with ScreenerLand hosting
- 🔜 Telegram Mini App (session dashboard, asset gallery, project management)
- 🔜 Staking tools (delegate/undelegate via Casper)
- 🔜 DEX tools (swaps via CSPR.trade)

## License

MIT
