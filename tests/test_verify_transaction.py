"""Before signing, the bot checks that the transaction is exactly the token the user asked for."""

import copy
import json
import struct
from pathlib import Path

import pytest

from trappy import casper

FIXTURES = Path(__file__).parent / "fixtures"
KEYS = json.loads((FIXTURES / "keys.json").read_text())
ICON = "https://yeasty-amaranth-planarian.myfilebase.com/ipfs/QmfUjpMSXunb5gaij6ogT3rNtxJ5rJr2mgS4egvK6Vyho2"
MOTES = casper.MOTES_PER_CSPR


@pytest.fixture
def key():
    return casper.load_key(KEYS["ed25519"]["pem"])


@pytest.fixture
def tx():
    return json.loads((FIXTURES / "tx_v1_ed25519.json").read_text())["transaction"]


def named(tx):
    return {n: v for n, v in tx["Version1"]["payload"]["fields"]["args"]["Named"]}


@pytest.fixture
def expected(tx, key):
    minter = named(tx)["package_hash"]["bytes"]
    return dict(
        key=key, chain_name="casper-test", minter_package=minter, max_payment_motes=300 * MOTES,
        name="Oracle Coin", symbol="ORC", description="Test vector for the Python signer",
        project_uri="https://trappist.land", icon_uri=ICON, initial_buy_motes=1000 * MOTES,
        graduation_motes=100_000 * MOTES,
    )


def test_the_requested_transaction_passes_and_returns_the_program_fingerprint(tx, expected):
    fingerprint = casper.verify_creation_transaction(tx, **expected)
    assert len(fingerprint) == 64
    assert casper.verify_creation_transaction(tx, **expected) == fingerprint  # stable


def refuse(tx, expected, message):
    with pytest.raises(casper.UnsafeTransaction, match=message):
        casper.verify_creation_transaction(tx, **expected)


def test_a_transaction_for_another_wallet_is_refused(tx, expected):
    expected["key"] = casper.load_key(KEYS["secp256k1"]["pem"])
    refuse(tx, expected, "your wallet")


def test_a_transaction_for_another_chain_is_refused(tx, expected):
    expected["chain_name"] = "casper"
    refuse(tx, expected, "chain")


def test_a_higher_payment_than_the_mint_fee_is_refused(tx, expected):
    tx["Version1"]["payload"]["pricing_mode"]["PaymentLimited"]["payment_amount"] = 5000 * MOTES
    refuse(tx, expected, "higher payment")


def test_another_contract_is_refused(tx, expected):
    named(tx)["package_hash"]["bytes"] = "ab" * 32
    refuse(tx, expected, "minter contract")


def test_another_entry_point_is_refused(tx, expected):
    raw = b"transfer"
    named(tx)["entry_point"]["bytes"] = (struct.pack("<I", len(raw)) + raw).hex()
    refuse(tx, expected, "create_ft_and_bc")


@pytest.mark.parametrize("arg", ["attached_value", "amount"])
def test_more_cspr_than_the_initial_buy_is_refused(tx, expected, arg):
    named(tx)[arg]["bytes"] = "06" + (5000 * MOTES).to_bytes(6, "little").hex()
    refuse(tx, expected, "initial buy")


def test_an_extra_argument_is_refused(tx, expected):
    tx["Version1"]["payload"]["fields"]["args"]["Named"].append(["recipient", {"cl_type": "String", "bytes": "00000000"}])
    refuse(tx, expected, "unexpected arguments")


@pytest.mark.parametrize("field", ["name", "symbol", "description", "project_uri", "icon_uri"])
def test_a_changed_token_field_is_refused(tx, expected, field):
    key_name = {"project_uri": "project_uri", "icon_uri": "icon_uri"}.get(field, field)
    expected[key_name] = expected[key_name] + "x"
    refuse(tx, expected, "was changed")


def test_a_changed_initial_buy_or_threshold_is_refused(tx, expected):
    expected["graduation_motes"] = 5000 * MOTES
    refuse(tx, expected, "graduation threshold")
    expected["graduation_motes"] = 100_000 * MOTES
    expected["initial_buy_motes"] = 2000 * MOTES
    refuse(tx, expected, "initial buy|attached")


def test_a_native_transfer_instead_of_a_program_is_refused(tx, expected):
    tx["Version1"]["payload"]["fields"]["target"] = {"Native": None}
    refuse(tx, expected, "unexpected format")


def test_garbage_is_refused(expected):
    refuse({"Version1": {}}, expected, "unexpected format")
    refuse({}, expected, "unexpected format")


def test_the_input_transaction_is_not_modified(tx, expected):
    before = copy.deepcopy(tx)
    casper.verify_creation_transaction(tx, **expected)
    assert tx == before
