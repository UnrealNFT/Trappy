"""The Casper module is checked against test vectors produced by the official casper-js-sdk."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature

from trappy import casper

FIXTURES = Path(__file__).parent / "fixtures"
KEYS = json.loads((FIXTURES / "keys.json").read_text())
DEPLOYS = json.loads((FIXTURES / "deploys.json").read_text())
TX_SIGNED = json.loads((FIXTURES / "tx_v1_signed.json").read_text())
ALGOS = ["ed25519", "secp256k1"]


def key(algo):
    return casper.load_key(KEYS[algo]["pem"])


def to_ms(iso):
    return int(datetime.strptime(iso, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc).timestamp() * 1000)


def verify_secp256k1(public_key_hex, message, signature_hex):
    assert signature_hex[:2] == "02" and len(signature_hex) == 130
    raw = bytes.fromhex(signature_hex[2:])
    der = encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big"))
    public = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256K1(), bytes.fromhex(public_key_hex[2:]))
    public.verify(der, message, ec.ECDSA(hashes.SHA256()))  # raises if invalid
    assert int.from_bytes(raw[32:], "big") <= casper._SECP256K1_ORDER // 2  # low-s


@pytest.mark.parametrize("algo", ALGOS)
def test_public_key_matches_the_sdk(algo):
    assert key(algo).public_key_hex == KEYS[algo]["publicKey"]


@pytest.mark.parametrize("algo", ALGOS)
def test_transfer_deploy_is_identical_to_the_sdk_one(algo):
    params = DEPLOYS[algo]["params"]
    deploy = casper.build_transfer_deploy(
        key(algo), params["recipientPublicKeyHex"], int(params["transferAmount"]), params["chainName"],
        transfer_id=int(params["memo"]), timestamp_ms=to_ms(params["timestamp"]),
    )
    expected = DEPLOYS[algo]["signed"]
    assert deploy["hash"] == DEPLOYS[algo]["hash"]
    assert deploy["header"] == expected["header"]  # includes the body hash
    assert deploy["payment"] == expected["payment"] and deploy["session"] == expected["session"]


def test_ed25519_deploy_signature_is_identical_to_the_sdk_one():
    params = DEPLOYS["ed25519"]["params"]
    deploy = casper.build_transfer_deploy(
        key("ed25519"), params["recipientPublicKeyHex"], int(params["transferAmount"]), params["chainName"],
        transfer_id=int(params["memo"]), timestamp_ms=to_ms(params["timestamp"]),
    )
    assert deploy["approvals"] == DEPLOYS["ed25519"]["signed"]["approvals"]


def test_secp256k1_deploy_signature_is_valid():
    params = DEPLOYS["secp256k1"]["params"]
    deploy = casper.build_transfer_deploy(
        key("secp256k1"), params["recipientPublicKeyHex"], int(params["transferAmount"]), params["chainName"],
        transfer_id=int(params["memo"]), timestamp_ms=to_ms(params["timestamp"]),
    )
    approval = deploy["approvals"][0]
    assert approval["signer"] == KEYS["secp256k1"]["publicKey"]
    verify_secp256k1(approval["signer"], bytes.fromhex(deploy["hash"]), approval["signature"])


def test_deploy_is_dated_in_the_past_by_default():
    deploy = casper.build_transfer_deploy(key("ed25519"), "02" + "ab" * 33, 1, "casper")
    assert to_ms(deploy["header"]["timestamp"]) < datetime.now(timezone.utc).timestamp() * 1000 - 30_000


def tx(algo):
    return json.loads((FIXTURES / f"tx_v1_{algo}.json").read_text())["transaction"]


def test_ed25519_transaction_approval_is_identical_to_the_sdk_one():
    signed = casper.sign_transaction(key("ed25519"), tx("ed25519"))
    assert signed["Version1"]["approvals"] == TX_SIGNED["ed25519"]["approvals"]
    assert signed["Version1"]["payload"] == tx("ed25519")["Version1"]["payload"]
    assert tx("ed25519")["Version1"].get("approvals") in (None, [])  # the input is left untouched


def test_secp256k1_transaction_approval_is_valid():
    signed = casper.sign_transaction(key("secp256k1"), tx("secp256k1"))
    approval = signed["Version1"]["approvals"][0]
    verify_secp256k1(approval["signer"], bytes.fromhex(signed["Version1"]["hash"]), approval["signature"])


def test_keys_load_from_hex_and_pem_escapes():
    pem = KEYS["ed25519"]["pem"]
    assert casper.load_key(pem.replace("\n", "\\n")).public_key_hex == KEYS["ed25519"]["publicKey"]
    secret = key("ed25519")._private.private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()).hex()
    assert casper.load_key(secret).public_key_hex == KEYS["ed25519"]["publicKey"]
    secp_secret = hex(key("secp256k1")._private.private_numbers().private_value)[2:].zfill(64)
    assert casper.load_key(secp_secret, "secp256k1").public_key_hex == KEYS["secp256k1"]["publicKey"]


@pytest.mark.parametrize("bad", ["", "not a key", "abcd", "zz" * 32, "-----BEGIN PRIVATE KEY-----\nnope\n-----END PRIVATE KEY-----"])
def test_bad_keys_are_refused_without_echoing_them(bad):
    with pytest.raises(casper.CasperError) as exc:
        casper.load_key(bad)
    assert bad.strip() == "" or bad not in str(exc.value)


def test_key_repr_does_not_leak_the_private_key():
    assert "_private" not in repr(key("ed25519")) and "PRIVATE" not in repr(key("ed25519"))
