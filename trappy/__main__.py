"""Start Trappy:  python -m trappy"""

from __future__ import annotations

import logging
import os
import sys

import httpx
from dotenv import load_dotenv

from . import casper
from .agent import SYSTEM_PROMPT, Agent
from .bot import TrappyBot
from .brain import LLM
from .config import ConfigError, load_settings
from .memory import Memory
from .token_flow import TrustedPrograms
from .tools import Toolbox
from .trappist import TrappistClient

log = logging.getLogger("trappy")


def main() -> int:
    # Load .env if it exists (local dev). On Render, env vars are already set.
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env_path):
        load_dotenv(env_path)
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO)
    # httpx logs full URLs, and a Telegram URL contains the bot token: keep them out of the logs
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    try:
        settings = load_settings()
        key = casper.load_key(settings.casper_private_key, settings.casper_key_algorithm)
    except (ConfigError, casper.CasperError) as exc:
        print(f"Configuration problem: {exc}", file=sys.stderr)
        return 2

    http = httpx.AsyncClient(timeout=180)
    client = TrappistClient(settings, key, http)
    memory = Memory(settings.data_dir / "memory", SYSTEM_PROMPT)
    trust = TrustedPrograms(settings.data_dir / "trusted_programs.json")
    bot = TrappyBot(settings, key, None, None)  # wired just below: the toolbox needs the bot's network setting
    llm = LLM(settings, http)
    toolbox = Toolbox(settings, key, client, trust, bot.network_of, llm=llm,
                      network_setter=bot._set_network)
    bot.toolbox = toolbox
    bot.agent = Agent(llm, toolbox, memory)

    log.info("Trappy starts: wallet %s, default network %s, model %s, %d allowed user(s)",
             key.public_key_hex, settings.network, settings.llm_model, len(settings.allowed_user_ids))
    bot.build().run_polling()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
