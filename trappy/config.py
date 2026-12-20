"""Settings, read from the environment (a ``.env`` file works). Kept small on purpose."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


class ConfigError(Exception):
    """A setting is missing or wrong. The message says what to fix."""


@dataclass(frozen=True)
class Settings:
    telegram_token: str = field(repr=False)
    allowed_user_ids: frozenset
    trappist_api: str
    casper_private_key: str = field(repr=False)  # PEM text or hex, see casper.load_key
    casper_key_algorithm: str | None
    llm_api_key: str = field(repr=False)
    llm_base_url: str
    llm_model: str
    network: str  # "testnet" or "mainnet", the default for every chat
    auto_pay_usd: float  # x402 payments up to this price are made without asking
    max_x402_usd: float  # never pay more than this for one request, whatever the server asks
    data_dir: Path
    netlify_token: str = field(default="", repr=False)  # optional: only needed to publish websites
    cspr_cloud_key: str = field(default="", repr=False)  # optional: cspr.cloud API key for advanced tools


def _read_key_secret(env) -> str:
    """The key comes from CASPER_PRIVATE_KEY (PEM text or hex) or from the file CASPER_KEY_PATH"""
    inline = env.get("CASPER_PRIVATE_KEY", "").strip()
    path = env.get("CASPER_KEY_PATH", "").strip()
    if inline:
        return inline
    if path:
        try:
            return Path(path).expanduser().read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"CASPER_KEY_PATH points to a file that cannot be read: {path}") from exc
    raise ConfigError("Set CASPER_PRIVATE_KEY (PEM or hex) or CASPER_KEY_PATH (path to your .pem file) in .env")


def _number(env, name: str, default: float) -> float:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number") from exc
    if value < 0:
        raise ConfigError(f"{name} cannot be negative")
    return value


def load_settings(env=None) -> Settings:
    """Build the settings from ``env`` (``os.environ`` by default) or raise ConfigError"""
    env = os.environ if env is None else env

    token = env.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise ConfigError("Set TELEGRAM_BOT_TOKEN in .env (create a bot with @BotFather)")

    ids = {int(part) for part in env.get("ALLOWED_USER_IDS", "").replace(" ", "").split(",") if part.isdigit()}
    if not ids:
        raise ConfigError(
            "Set ALLOWED_USER_IDS in .env (your Telegram user id, ask @userinfobot). "
            "Trappy spends money from your wallet, so it only answers to the people you list."
        )

    llm_key = env.get("OPENROUTER_API_KEY", "").strip() or env.get("LLM_API_KEY", "").strip()
    if not llm_key:
        raise ConfigError("Set OPENROUTER_API_KEY in .env (the LLM that understands your requests)")

    llm_model = env.get("LLM_MODEL", "").strip()
    if not llm_model:
        raise ConfigError("Set LLM_MODEL in .env (any OpenAI-compatible model with tool calling)")

    network = env.get("NETWORK", "testnet").strip().lower()
    if network not in ("testnet", "mainnet"):
        raise ConfigError("NETWORK must be testnet or mainnet")

    return Settings(
        telegram_token=token,
        allowed_user_ids=frozenset(ids),
        trappist_api=env.get("TRAPPIST_API", "https://trappistai-backend.onrender.com").strip().rstrip("/"),
        casper_private_key=_read_key_secret(env),
        casper_key_algorithm=env.get("CASPER_KEY_ALGORITHM", "").strip().lower() or None,
        llm_api_key=llm_key,
        llm_base_url=env.get("LLM_BASE_URL", "https://openrouter.ai/api/v1").strip().rstrip("/"),
        llm_model=llm_model,
        network=network,
        auto_pay_usd=_number(env, "AUTO_PAY_USD", 0.05),
        max_x402_usd=_number(env, "MAX_X402_USD", 1.0),
        data_dir=Path(env.get("DATA_DIR", "data")).expanduser(),
        netlify_token=env.get("NETLIFY_TOKEN", "").strip(),
        cspr_cloud_key=env.get("CSPR_CLOUD_KEY", "").strip(),
    )
