"""Minimal Casper toolkit for Trappy: keys, signatures, a native-transfer Deploy (the x402 payment),
signing and checking of the token-creation transaction, and the few node RPC calls the bot needs.

Everything here runs locally. The private key is only ever used by ``CasperKey.sign``; it is never
sent anywhere.
"""

from __future__ import annotations

import copy
import hashlib
import struct
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import httpx
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

NODES = {
    "testnet": "https://node.testnet.casper.network/rpc",
    "mainnet": "https://node.mainnet.casper.network/rpc",
}
CHAIN_NAMES = {"testnet": "casper-test", "mainnet": "casper"}
MOTES_PER_CSPR = 1_000_000_000

# secp256k1 group order: signatures are normalized to the low-s form
_SECP256K1_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141


class CasperError(Exception):
    """Something went wrong while talking to Casper"""


class UnsafeTransaction(CasperError):
    """The transaction does not do what the user asked: it must NOT be signed"""


# ---------------------------------------------------------------------------
# Keys
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CasperKey:
    """A Casper account key (ed25519 or secp256k1)"""

    algorithm: str
    public_key_hex: str  # with the algorithm prefix: 01... (ed25519) or 02... (secp256k1)
    _private: object = field(repr=False, compare=False)

    def sign(self, message: bytes) -> str:
        """Casper signature (algorithm prefix + 64 bytes), hex encoded"""
        if self.algorithm == "ed25519":
            return "01" + self._private.sign(message).hex()
        der = self._private.sign(message, ec.ECDSA(hashes.SHA256()))
        r, s = decode_dss_signature(der)
        if s > _SECP256K1_ORDER // 2:
            s = _SECP256K1_ORDER - s
        return "02" + r.to_bytes(32, "big").hex() + s.to_bytes(32, "big").hex()


def _from_private(private, algorithm: str) -> CasperKey:
    if algorithm == "ed25519":
        raw = private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        return CasperKey("ed25519", "01" + raw.hex(), private)
    raw = private.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.CompressedPoint)
    return CasperKey("secp256k1", "02" + raw.hex(), private)


def load_key(secret: str, algorithm: str | None = None) -> CasperKey:
    """Load a key from PEM text (``\\n`` escapes allowed) or from a 32-byte hex secret.

    The hex form needs ``algorithm`` ("ed25519" by default, or "secp256k1").
    """
    text = secret.strip().replace("\\n", "\n")
    try:
        if "BEGIN" in text:
            private = serialization.load_pem_private_key(text.encode(), password=None)
            if isinstance(private, ed25519.Ed25519PrivateKey):
                return _from_private(private, "ed25519")
            if isinstance(private, ec.EllipticCurvePrivateKey) and private.curve.name == "secp256k1":
                return _from_private(private, "secp256k1")
            raise CasperError("Unsupported key type: use an ed25519 or secp256k1 Casper key")
        raw = bytes.fromhex(text)
        if len(raw) != 32:
            raise CasperError("A hex private key must be 32 bytes (64 hex characters)")
        algo = (algorithm or "ed25519").lower()
        if algo == "ed25519":
            return _from_private(ed25519.Ed25519PrivateKey.from_private_bytes(raw), "ed25519")
        if algo == "secp256k1":
            return _from_private(ec.derive_private_key(int.from_bytes(raw, "big"), ec.SECP256K1()), "secp256k1")
        raise CasperError("CASPER_KEY_ALGORITHM must be ed25519 or secp256k1")
    except (ValueError, TypeError) as exc:
        raise CasperError("Could not read the Casper private key (check the PEM or hex value)") from exc


# ---------------------------------------------------------------------------
# Binary serialization ("bytesrepr") of the few structures we build
# ---------------------------------------------------------------------------
def _u32(n: int) -> bytes:
    return struct.pack("<I", n)


def _u64(n: int) -> bytes:
    return struct.pack("<Q", n)


def _string(s: str) -> bytes:
    raw = s.encode()
    return _u32(len(raw)) + raw


def _big(n: int) -> bytes:
    """U512 / U256 / U128: one length byte, then the value in little endian without leading zeros"""
    if n == 0:
        return b"\x00"
    size = (n.bit_length() + 7) // 8
    return bytes([size]) + n.to_bytes(size, "little")


def _clvalue(value: bytes, cl_type: bytes) -> bytes:
    return _u32(len(value)) + value + cl_type


def _runtime_args(args: list[tuple[str, bytes]]) -> bytes:
    return _u32(len(args)) + b"".join(_string(name) + clvalue for name, clvalue in args)


def _blake2b(data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=32).digest()


_T_U512, _T_PUBLIC_KEY, _T_OPTION_U64 = b"\x08", b"\x16", b"\x0d\x05"


def _iso(timestamp_ms: int) -> str:
    moment = datetime.fromtimestamp(timestamp_ms // 1000, tz=timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{timestamp_ms % 1000:03d}Z"


def build_transfer_deploy(
    key: CasperKey,
    to_public_key_hex: str,
    amount_motes: int,
    chain_name: str,
    transfer_id: int | None = None,
    timestamp_ms: int | None = None,
    ttl_minutes: int = 30,
    payment_motes: int = 100_000_000,
) -> dict:
    """A signed native CSPR transfer in the JSON format the Casper nodes accept (this is the x402 payment).

    The deploy is dated one minute in the past: a node rejects a deploy dated in the future, so a clock a
    few seconds ahead would otherwise make the payment fail.
    """
    now = int(time.time() * 1000)
    timestamp_ms = timestamp_ms if timestamp_ms is not None else now - 60_000
    transfer_id = transfer_id if transfer_id is not None else now
    sender = bytes.fromhex(key.public_key_hex)
    target = bytes.fromhex(to_public_key_hex)

    payment_args = [("amount", _clvalue(_big(payment_motes), _T_U512))]
    session_args = [
        ("amount", _clvalue(_big(amount_motes), _T_U512)),
        ("target", _clvalue(target, _T_PUBLIC_KEY)),
        ("id", _clvalue(b"\x01" + _u64(transfer_id), _T_OPTION_U64)),
    ]
    payment_bytes = b"\x00" + _u32(0) + _runtime_args(payment_args)  # ModuleBytes with no module
    session_bytes = b"\x05" + _runtime_args(session_args)  # Transfer
    body_hash = _blake2b(payment_bytes + session_bytes)

    ttl_ms = ttl_minutes * 60_000
    header_bytes = (
        sender + _u64(timestamp_ms) + _u64(ttl_ms) + _u64(1) + body_hash + _u32(0) + _string(chain_name)
    )
    deploy_hash = _blake2b(header_bytes)

    def arg(name: str, value: bytes, cl_type):
        return [name, {"bytes": value.hex(), "cl_type": cl_type}]

    return {
        "hash": deploy_hash.hex(),
        "header": {
            "account": key.public_key_hex,
            "timestamp": _iso(timestamp_ms),
            "ttl": f"{ttl_minutes}m",
            "gas_price": 1,
            "body_hash": body_hash.hex(),
            "dependencies": [],
            "chain_name": chain_name,
        },
        "payment": {"ModuleBytes": {"module_bytes": "", "args": [arg("amount", _big(payment_motes), "U512")]}},
        "session": {
            "Transfer": {
                "args": [
                    arg("amount", _big(amount_motes), "U512"),
                    arg("target", target, "PublicKey"),
                    arg("id", b"\x01" + _u64(transfer_id), {"Option": "U64"}),
                ]
            }
        },
        "approvals": [{"signer": key.public_key_hex, "signature": key.sign(deploy_hash)}],
    }


# ---------------------------------------------------------------------------
# The token creation transaction (Casper 2.0 "Version1" transaction built by Ghostminter)
# ---------------------------------------------------------------------------
def sign_transaction(key: CasperKey, transaction: dict) -> dict:
    """Return a copy of the transaction with this key's approval (signature over the transaction hash)"""
    signed = copy.deepcopy(transaction)
    v1 = signed["Version1"]
    v1["approvals"] = [{"signer": key.public_key_hex, "signature": key.sign(bytes.fromhex(v1["hash"]))}]
    return signed


_CL_SIMPLE = {0: "Bool", 1: "I32", 2: "I64", 3: "U8", 4: "U32", 5: "U64", 6: "U128", 7: "U256", 8: "U512",
              9: "Unit", 10: "String", 11: "Key", 12: "URef", 21: "Any", 22: "PublicKey"}


def _cl_type(data: bytes, pos: int) -> tuple[str, int]:
    tag = data[pos]
    pos += 1
    if tag in _CL_SIMPLE:
        return _CL_SIMPLE[tag], pos
    if tag in (13, 14):  # Option / List
        inner, pos = _cl_type(data, pos)
        return f"{'Option' if tag == 13 else 'List'}<{inner}>", pos
    if tag == 15:  # ByteArray
        return f"ByteArray({struct.unpack_from('<I', data, pos)[0]})", pos + 4
    raise UnsafeTransaction(f"Unexpected value type in the transaction (tag {tag})")


def parse_runtime_args(data: bytes) -> dict[str, tuple[str, bytes]]:
    """Decode serialized runtime arguments into {name: (type, raw value bytes)}"""
    try:
        pos = 0
        (count,) = struct.unpack_from("<I", data, pos)
        pos += 4
        out: dict[str, tuple[str, bytes]] = {}
        for _ in range(count):
            (name_len,) = struct.unpack_from("<I", data, pos)
            pos += 4
            name = data[pos:pos + name_len].decode()
            pos += name_len
            (value_len,) = struct.unpack_from("<I", data, pos)
            pos += 4
            value = data[pos:pos + value_len]
            pos += value_len
            cl_type, pos = _cl_type(data, pos)
            out[name] = (cl_type, value)
        return out
    except (struct.error, UnicodeDecodeError, IndexError) as exc:
        raise UnsafeTransaction("The transaction arguments are malformed") from exc


def _to_int(value: bytes) -> int:
    return int.from_bytes(value[1:1 + value[0]], "little") if value else 0


def _to_str(value: bytes) -> str:
    (size,) = struct.unpack_from("<I", value, 0)
    return value[4:4 + size].decode()


def verify_creation_transaction(
    transaction: dict,
    *,
    key: CasperKey,
    chain_name: str,
    minter_package: str,
    max_payment_motes: int,
    name: str,
    symbol: str,
    description: str,
    project_uri: str,
    icon_uri: str,
    initial_buy_motes: int,
    graduation_motes: int,
) -> str:
    """Check, before signing, that the transaction is exactly the token creation the user asked for.

    ``minter_package`` and ``max_payment_motes`` must come from Ghostminter itself (not from the server that
    built the transaction). Raises ``UnsafeTransaction`` on any difference and returns the SHA-256 of the
    program (wasm) the transaction runs, so the caller can detect a change over time.
    """

    def fail(reason: str):
        raise UnsafeTransaction(reason)

    try:
        v1 = transaction["Version1"]
        payload = v1["payload"]
        if str(payload["initiator_addr"]["PublicKey"]).lower() != key.public_key_hex.lower():
            fail("the transaction was not built for your wallet")
        if payload["chain_name"] != chain_name:
            fail(f"the transaction is for the chain {payload['chain_name']}, expected {chain_name}")
        pricing = payload["pricing_mode"]["PaymentLimited"]
        if int(pricing["payment_amount"]) > max_payment_motes:
            fail("the transaction asks for a higher payment than the Ghostminter mint fee")

        fields = payload["fields"]
        session = fields["target"]["Session"]
        wasm = bytes.fromhex(session["module_bytes"])
        named = {arg_name: value for arg_name, value in fields["args"]["Named"]}
        if set(named) != {"package_hash", "entry_point", "args", "attached_value", "amount"}:
            fail("the transaction has unexpected arguments")

        if bytes.fromhex(named["package_hash"]["bytes"]).hex() != minter_package.lower():
            fail("the transaction does not call the Ghostminter minter contract")
        if _to_str(bytes.fromhex(named["entry_point"]["bytes"])) != "create_ft_and_bc":
            fail("the transaction does not call create_ft_and_bc")
        for attached in ("attached_value", "amount"):
            if _to_int(bytes.fromhex(named[attached]["bytes"])) != initial_buy_motes:
                fail("the attached CSPR is not your initial buy")

        raw = bytes.fromhex(named["args"]["bytes"])
        (declared,) = struct.unpack_from("<I", raw, 0)
        inner = parse_runtime_args(raw[4:4 + declared])
        expected_inner = {"amount", "symbol", "name", "sell_locked", "graduation_threshold",
                          "graduation_earliest_block_time", "scspr_pool", "description", "icon_uri", "project_uri"}
        if set(inner) != expected_inner:
            fail("the token parameters are not the expected ones")

        for field_name, wanted in (("name", name), ("symbol", symbol), ("description", description),
                                   ("project_uri", project_uri), ("icon_uri", icon_uri)):
            if _to_str(inner[field_name][1]) != wanted:
                fail(f"the token {field_name} was changed")
        if _to_int(inner["amount"][1]) != initial_buy_motes:
            fail("the initial buy was changed")
        if _to_int(inner["graduation_threshold"][1]) != graduation_motes:
            fail("the graduation threshold was changed")
        if inner["sell_locked"][1] != b"\x00":
            fail("the token selling is locked")
    except UnsafeTransaction:
        raise
    except (KeyError, TypeError, ValueError, struct.error, IndexError) as exc:
        raise UnsafeTransaction("the transaction has an unexpected format") from exc

    return hashlib.sha256(wasm).hexdigest()


# ---------------------------------------------------------------------------
# Node RPC
# ---------------------------------------------------------------------------
async def rpc(node_url: str, method: str, params: dict, *, client: httpx.AsyncClient | None = None) -> dict:
    """One JSON-RPC call. Returns ``result`` or raises CasperError with the node's message."""
    payload = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    try:
        if client is None:
            async with httpx.AsyncClient(timeout=30) as owned:
                response = await owned.post(node_url, json=payload)
        else:
            response = await client.post(node_url, json=payload)
        body = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise CasperError(f"Could not reach the Casper node ({type(exc).__name__})") from exc
    if body.get("error"):
        err = body["error"]
        raise CasperError(f"{err.get('message', 'node error')}: {err.get('data', '')}".strip(": "))
    return body.get("result") or {}


async def get_balance_motes(node_url: str, public_key_hex: str) -> int:
    """Balance of the account main purse in motes (0 when the account does not exist yet)"""
    try:
        result = await rpc(node_url, "query_balance",
                           {"purse_identifier": {"main_purse_under_public_key": public_key_hex}})
    except CasperError as exc:
        if "-32026" in str(exc) or "not found" in str(exc).lower() or "failed to get" in str(exc).lower():
            return 0
        raise
    return int(result["balance"])


async def put_deploy(node_url: str, deploy: dict) -> None:
    await rpc(node_url, "account_put_deploy", {"deploy": deploy})


async def put_transaction(node_url: str, transaction: dict) -> None:
    await rpc(node_url, "account_put_transaction", {"transaction": transaction})


# ---------------------------------------------------------------------------
# On-chain reads (what the Casper MCP would give, but lightweight and local)
# ---------------------------------------------------------------------------
async def get_account_info(node_url: str, public_key_hex: str) -> dict:
    """Basic account info: balance (motes), nonce, named keys. Empty dict if account does not exist."""
    try:
        result = await rpc(node_url, "state_get_account_info", {"public_key": public_key_hex})
    except CasperError:
        return {}
    acct = result.get("account", {})
    return {
        "public_key": public_key_hex,
        "nonce": int(acct.get("nonce", 0)),
        "balance_motes": int(acct.get("main_purse_balance", {}).get("motes", 0) or 0),
        "balance_cspr": round(int(acct.get("main_purse_balance", {}).get("motes", 0) or 0) / MOTES_PER_CSPR, 2),
        "named_keys": [k.get("name", "") for k in acct.get("named_keys", [])],
    }


async def get_token_info(node_url: str, token_contract_hash: str) -> dict:
    """CEP-18 token info from a contract hash (e.g. 'hash-abc123...'). Returns name, symbol, supply, decimals."""
    if not token_contract_hash.startswith("hash-"):
        token_contract_hash = f"hash-{token_contract_hash}"
    try:
        result = await rpc(node_url, "query_state", {
            "state_identifier": {"StateIdentifier": "GlobalStateIdentifier"},
            "key": token_contract_hash,
            "path": [],
        })
    except CasperError as exc:
        return {"error": str(exc)}
    # The stored value has named CLValues for name, symbol, total_supply, decimals
    stored = result.get("stored_value", {})
    cl_values = stored.get("Contract", {}).get("stored_keys", [])
    info = {"token_hash": token_contract_hash}
    for item in cl_values:
        name = item.get("name", "")
        cl = item.get("cl_value", {})
        if name == "name":
            info["name"] = cl.get("parsed", str(cl))
        elif name == "symbol":
            info["symbol"] = cl.get("parsed", str(cl))
        elif name == "total_supply":
            info["total_supply"] = cl.get("parsed", str(cl))
        elif name == "decimals":
            info["decimals"] = cl.get("parsed", str(cl))
    return info


async def get_latest_block(node_url: str) -> dict:
    """Get the latest block: height, hash, timestamp, and transfers."""
    try:
        result = await rpc(node_url, "chain_get_block", {})
    except CasperError as exc:
        return {"error": str(exc)}
    # The structure is result.block_with_signatures.block.Version2.header
    bws = result.get("block_with_signatures", {})
    block = bws.get("block", {})
    # Could be Version2 or Version1 depending on the node
    block_data = block.get("Version2") or block.get("Version1") or block
    header = block_data.get("header", {})
    return {
        "height": header.get("height"),
        "hash": block_data.get("hash", ""),
        "timestamp": header.get("timestamp", ""),
        "era_id": header.get("era_id"),
        "proposer": header.get("proposer", ""),
    }
