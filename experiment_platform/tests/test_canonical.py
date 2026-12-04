"""Strict canonical serialization (ccj-1): golden vectors and rejection rules."""

import hashlib
import random

import pytest

from cognitive_core import canonical
from cognitive_core.errors import CanonicalError

GOLDEN = [
    # (value, exact canonical bytes, independently computed sha256)
    ({}, b"{}", "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"),
    (
        {"c": "x", "b": 1, "a": [True, False, None]},
        b'{"a":[true,false,null],"b":1,"c":"x"}',
        "210bd8e5501c622e789c4b9e6cd70edbfbe598f4725066bac3c1ffe0176ff0e3",
    ),
    (
        {"\u00e9": "\u00e9\n\u0001\u007f"},
        b'{"\xc3\xa9":"\xc3\xa9\\n\\u0001\x7f"}',
        "24f0adbf66c093b8dfacd69b4587c9d17cb53112dd633300470f630863ac6602",
    ),
    (
        # Code-point (= UTF-8 byte) order, deliberately NOT RFC 8785's UTF-16 order.
        {"\U00010000": 2, "\uffff": 1},
        b'{"\xef\xbf\xbf":1,"\xf0\x90\x80\x80":2}',
        "5d0565db2590e7475bdf0f43c32a52eafabf71219c8a4aa8bf2099d799cefd0c",
    ),
]


@pytest.mark.parametrize("value,expected,digest", GOLDEN)
def test_golden_vectors(value, expected, digest):
    assert canonical.encode(value) == expected
    assert canonical.sha256_hex(expected) == digest == hashlib.sha256(expected).hexdigest()
    assert canonical.digest(value) == digest
    assert canonical.decode_canonical(expected) == value


def test_integer_range_is_the_safe_integer_range():
    top = 2**53 - 1
    assert canonical.encode([top, -top, 0]) == b"[9007199254740991,-9007199254740991,0]"
    for bad in (top + 1, -top - 1):
        with pytest.raises(CanonicalError):
            canonical.encode(bad)
        with pytest.raises(CanonicalError):
            canonical.decode(str(bad).encode())


@pytest.mark.parametrize(
    "bad",
    [
        1.0, 0.5, float("nan"), float("inf"), -float("inf"),
        (1, 2), {1, 2}, b"bytes", bytearray(b"x"), object(),
        {1: "non-string key"}, {None: 1}, {("a",): 1},
        "lone \ud800 surrogate",
    ],
    ids=repr,
)
def test_encode_rejects_unsupported_values(bad):
    with pytest.raises(CanonicalError):
        canonical.encode(bad)


def test_encode_rejects_subclasses_and_excessive_depth():
    class S(str):
        pass

    class D(dict):
        pass

    with pytest.raises(CanonicalError):
        canonical.encode(S("x"))
    with pytest.raises(CanonicalError):
        canonical.encode(D())
    cyclic = []
    cyclic.append(cyclic)
    with pytest.raises(CanonicalError):
        canonical.encode(cyclic)
    nested = 1
    for _ in range(canonical.MAX_DEPTH + 1):
        nested = [nested]
    with pytest.raises(CanonicalError):
        canonical.encode(nested)


@pytest.mark.parametrize(
    "bad",
    [
        b'{"a":1,"a":2}',
        b'{"x":{"a":1,"b":2,"a":3}}',
        b"NaN", b"Infinity", b"-Infinity", b"[NaN]",
        b"1.0", b"1e2", b"1E2", b"-0", b"[0.5]",
        b"01", b"+1", b".5",
        b'"\xff"', b"\xef\xbb\xbf{}", b'"\\ud800"', b'"\\udc00x"',
        b'"raw\ttab"', b"", b"   ", b"{} x", b"{", b"[1,]", b"{'a':1}",
    ],
    ids=repr,
)
def test_decode_rejects_ambiguous_or_invalid_input(bad):
    with pytest.raises(CanonicalError):
        canonical.decode(bad)


def test_decode_requires_bytes_and_bounded_depth():
    with pytest.raises(CanonicalError):
        canonical.decode("{}")
    with pytest.raises(CanonicalError):
        canonical.decode(b"[" * 5000 + b"]" * 5000)


def test_lenient_decode_accepts_whitespace_and_surrogate_pairs_but_canonical_does_not():
    text = b' { "b" : [ 1 , 2 ] , "a" : "\\ud83d\\ude00" } '
    assert canonical.decode(text) == {"b": [1, 2], "a": "\U0001f600"}
    with pytest.raises(CanonicalError):
        canonical.decode_canonical(text)
    with pytest.raises(CanonicalError):
        canonical.decode_canonical(b'{"b":1,"a":2}')  # key order
    assert canonical.decode_canonical(canonical.encode({"a": "\U0001f600"})) == {"a": "\U0001f600"}


# Kept outside the f-string: a backslash inside an f-string expression is a SyntaxError before Python 3.12.
KEY_SUFFIXES = "a\u00e9\U0001f600"


def _random_value(rng, depth=0):
    kinds = ["int", "str", "bool", "none"] + (["list", "dict"] if depth < 4 else [])
    kind = rng.choice(kinds)
    if kind == "int":
        return rng.randint(-(2**53 - 1), 2**53 - 1)
    if kind == "str":
        alphabet = ["a", "\u00e9", "\n", '"', "\\", "\u0000", "\u007f", "\U0001f600", "\u2028", " "]
        return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 6)))
    if kind == "bool":
        return rng.random() < 0.5
    if kind == "none":
        return None
    if kind == "list":
        return [_random_value(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    return {
        f"k{rng.randint(0, 9)}{rng.choice(KEY_SUFFIXES)}": _random_value(rng, depth + 1)
        for _ in range(rng.randint(0, 4))
    }


def test_round_trip_and_idempotence_over_random_values():
    rng = random.Random(20261204)
    for _ in range(300):
        value = _random_value(rng)
        data = canonical.encode(value)
        assert canonical.decode_canonical(data) == value
        assert canonical.encode(canonical.decode(data)) == data
