"""Strict canonical serialization, version ``ccj-1``.

This is a deliberately small, precisely specified subset of JSON (RFC 8259). It
is **not** RFC 8785 (JCS): object keys sort by Unicode code point (equivalently
UTF-8 byte order) instead of UTF-16 code units, and numbers are integers only.

Policy
------
* Output is UTF-8 without BOM and without insignificant whitespace.
* Supported values: ``None``, ``bool``, ``int``, ``str``, ``list`` and ``dict``
  with ``str`` keys. Matching is by exact type: subclasses (including enums),
  tuples, sets, bytes, ``float`` and ``Decimal`` are rejected.
* Numbers: integers with ``abs(n) <= 2**53 - 1`` only. Any ``float`` (finite or
  not) is rejected on encode; ``1.0``, ``1e2``, ``-0``, ``NaN`` and
  ``Infinity`` are rejected on decode. Non-integral quantities must be modelled
  explicitly by the schema (for example a decimal string or an exact
  numerator/denominator pair).
* Strings must be sequences of Unicode scalar values (no lone surrogates). No
  Unicode normalization is applied. Escapes: ``\\"``, ``\\\\``, ``\\b``,
  ``\\f``, ``\\n``, ``\\r``, ``\\t``; every other U+0000-U+001F control is
  ``\\u00xx`` with lowercase hex; everything else (including U+007F, U+2028 and
  astral characters) is emitted as raw UTF-8.
* Object keys sort by code point; duplicates are rejected on decode.
* Nesting is limited to ``MAX_DEPTH`` containers.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .errors import CanonicalError

CANONICAL_VERSION = "ccj-1"
MAX_DEPTH = 64
MAX_SAFE_INT = 2**53 - 1

_ESCAPE_RE = re.compile(r'[\x00-\x1f"\\]')
_SHORT_ESCAPES = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _escape_char(match: re.Match[str]) -> str:
    char = match.group(0)
    return _SHORT_ESCAPES.get(char) or "\\u%04x" % ord(char)


def _check_scalar_string(text: str) -> None:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise CanonicalError("string contains a lone surrogate, which is not a Unicode scalar value") from exc


def _encode_string(text: str) -> str:
    _check_scalar_string(text)
    return '"' + _ESCAPE_RE.sub(_escape_char, text) + '"'


def _encode_into(value: Any, out: list[str], depth: int) -> None:
    kind = type(value)
    if value is None:
        out.append("null")
    elif kind is bool:
        out.append("true" if value else "false")
    elif kind is int:
        if abs(value) > MAX_SAFE_INT:
            raise CanonicalError(f"integer {value} is outside +/-(2**53 - 1); encode large values as strings")
        out.append(str(value))
    elif kind is str:
        out.append(_encode_string(value))
    elif kind is list:
        if depth >= MAX_DEPTH:
            raise CanonicalError(f"nesting exceeds {MAX_DEPTH} levels")
        out.append("[")
        for index, item in enumerate(value):
            if index:
                out.append(",")
            _encode_into(item, out, depth + 1)
        out.append("]")
    elif kind is dict:
        if depth >= MAX_DEPTH:
            raise CanonicalError(f"nesting exceeds {MAX_DEPTH} levels")
        for key in value:
            if type(key) is not str:
                raise CanonicalError(f"object keys must be str, got {type(key).__name__}")
        out.append("{")
        for index, key in enumerate(sorted(value)):
            if index:
                out.append(",")
            out.append(_encode_string(key))
            out.append(":")
            _encode_into(value[key], out, depth + 1)
        out.append("}")
    elif kind is float:
        raise CanonicalError("floats are not supported by ccj-1; use an integer or an explicit string encoding")
    else:
        raise CanonicalError(f"unsupported type {kind.__name__}")


def encode(value: Any) -> bytes:
    """Return the canonical bytes of ``value`` or raise :class:`CanonicalError`."""
    out: list[str] = []
    _encode_into(value, out, 0)
    return "".join(out).encode("utf-8")


def _reject_float(text: str) -> Any:
    raise CanonicalError(f"non-integer number {text!r} is not supported by ccj-1")


def _reject_constant(text: str) -> Any:
    raise CanonicalError(f"{text} is not supported by ccj-1")


def _parse_int(text: str) -> int:
    if text == "-0":
        raise CanonicalError("negative zero is not supported by ccj-1")
    try:
        number = int(text)
    except ValueError as exc:
        raise CanonicalError("integer literal is too long") from exc
    if abs(number) > MAX_SAFE_INT:
        raise CanonicalError(f"integer {text} is outside +/-(2**53 - 1)")
    return number


def _object_from_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise CanonicalError(f"duplicate object key {key!r}")
        result[key] = value
    return result


def _validate_decoded(value: Any, depth: int) -> None:
    kind = type(value)
    if kind is str:
        _check_scalar_string(value)
    elif kind is list or kind is dict:
        if depth >= MAX_DEPTH:
            raise CanonicalError(f"nesting exceeds {MAX_DEPTH} levels")
        if kind is list:
            for item in value:
                _validate_decoded(item, depth + 1)
        else:
            for key, item in value.items():
                _check_scalar_string(key)
                _validate_decoded(item, depth + 1)


def decode(data: bytes) -> Any:
    """Strictly decode JSON text that satisfies the ccj-1 value policy.

    Insignificant whitespace and ``\\uXXXX`` surrogate-pair escapes are
    accepted; use :func:`decode_canonical` to additionally require canonical bytes.
    """
    if type(data) is not bytes:
        raise CanonicalError("decode requires bytes")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CanonicalError("invalid UTF-8") from exc
    if text.startswith("\ufeff"):
        raise CanonicalError("byte order mark is not allowed")
    try:
        value = json.loads(
            text,
            object_pairs_hook=_object_from_pairs,
            parse_float=_reject_float,
            parse_int=_parse_int,
            parse_constant=_reject_constant,
        )
    except CanonicalError:
        raise
    except RecursionError as exc:
        raise CanonicalError("nesting is too deep") from exc
    except ValueError as exc:
        raise CanonicalError(f"invalid JSON: {exc}") from exc
    _validate_decoded(value, 0)
    return value


def decode_canonical(data: bytes) -> Any:
    """Decode and require that ``data`` is byte-for-byte the canonical encoding."""
    value = decode(data)
    if encode(value) != data:
        raise CanonicalError("input is valid but not in canonical form")
    return value


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(value: Any) -> str:
    """SHA-256 (lowercase hex) of the canonical encoding of ``value``."""
    return sha256_hex(encode(value))
