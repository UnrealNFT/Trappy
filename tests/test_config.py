import pytest

from trappy.config import ConfigError, load_settings

KEY = "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----"
GOOD = {
    "TELEGRAM_BOT_TOKEN": "123:telegram-secret",
    "ALLOWED_USER_IDS": "11, 22",
    "OPENROUTER_API_KEY": "sk-or-secret",
    "LLM_MODEL": "test-model",
    "CASPER_PRIVATE_KEY": KEY,
}


def test_minimal_environment_works_with_safe_defaults():
    s = load_settings(dict(GOOD))
    assert s.allowed_user_ids == {11, 22}
    assert s.network == "testnet" and s.llm_model == "test-model"
    assert s.trappist_api == "https://trappistai-backend.onrender.com"
    assert s.auto_pay_usd == 0.05 and s.max_x402_usd == 1.0


@pytest.mark.parametrize("missing, hint", [
    ("TELEGRAM_BOT_TOKEN", "TELEGRAM_BOT_TOKEN"),
    ("ALLOWED_USER_IDS", "ALLOWED_USER_IDS"),
    ("OPENROUTER_API_KEY", "OPENROUTER_API_KEY"),
    ("LLM_MODEL", "LLM_MODEL"),
    ("CASPER_PRIVATE_KEY", "CASPER_PRIVATE_KEY"),
])
def test_each_missing_setting_is_named(missing, hint):
    env = dict(GOOD)
    del env[missing]
    with pytest.raises(ConfigError, match=hint):
        load_settings(env)


def test_the_bot_refuses_to_start_open_to_everyone():
    with pytest.raises(ConfigError, match="only answers"):
        load_settings({**GOOD, "ALLOWED_USER_IDS": "abc, "})


def test_key_can_come_from_a_file(tmp_path):
    path = tmp_path / "k.pem"
    path.write_text(KEY)
    env = {k: v for k, v in GOOD.items() if k != "CASPER_PRIVATE_KEY"}
    assert load_settings({**env, "CASPER_KEY_PATH": str(path)}).casper_private_key == KEY
    with pytest.raises(ConfigError, match="cannot be read"):
        load_settings({**env, "CASPER_KEY_PATH": str(tmp_path / "missing.pem")})


@pytest.mark.parametrize("extra, message", [
    ({"NETWORK": "devnet"}, "NETWORK"),
    ({"AUTO_PAY_USD": "lots"}, "AUTO_PAY_USD"),
    ({"MAX_X402_USD": "-1"}, "MAX_X402_USD"),
])
def test_bad_values_are_refused(extra, message):
    with pytest.raises(ConfigError, match=message):
        load_settings({**GOOD, **extra})


def test_settings_never_print_secrets():
    text = repr(load_settings(dict(GOOD)))
    for secret in ("telegram-secret", "sk-or-secret", "BEGIN PRIVATE KEY"):
        assert secret not in text
