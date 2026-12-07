"""The page's own SHA-256 (web/ui/src/game/sha256.ts) is SHA-256.

A record names its model by the file's sha256 and its end by the save's. Where the browser has no crypto.subtle --
the page served over plain http on a LAN address -- the page computes the digest itself rather than record "" (a
stored game whose model is named "" seats that side with a person's rules on a reload). Held here to FIPS 180-4's
vectors and to hashlib, on lengths around the padding's block boundaries.
"""
from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any, Dict, List

import pytest

from tests.web.js_runner import run_ts

LENGTHS = [0, 1, 3, 55, 56, 57, 63, 64, 65, 111, 112, 119, 120, 127, 128, 129, 1000, 4096, 1 << 20]

#: FIPS 180-4 / NIST CSRC example values.
VECTORS = {
    "": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "abc": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq":
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
    "a*1000000": "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
}


@pytest.fixture(scope="module")
def digests(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    out = tmp_path_factory.mktemp("sha256")
    rng = random.Random(20261207)
    files: List[str] = []
    for n in LENGTHS:
        path = out / f"bytes_{n}.bin"
        path.write_bytes(bytes(rng.getrandbits(8) for _ in range(n)))
        files.append(str(path))
    result = run_ts("sha256.ts", str(out), *files)
    result["expected"] = [hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files]
    return result


def test_the_standard_vectors(digests: Dict[str, Any]) -> None:
    assert digests["vectors"] == VECTORS


def test_the_page_agrees_with_hashlib_around_every_block_boundary(digests: Dict[str, Any]) -> None:
    assert digests["own"] == digests["expected"]
    assert digests["with_subtle"] == digests["expected"]


def test_without_crypto_subtle_the_page_still_hashes(digests: Dict[str, Any]) -> None:
    assert digests["no_subtle"], "the test did not take crypto.subtle away"
    assert digests["fallback"] == digests["expected"]
    assert digests["fallback_text"] == VECTORS["abc"]
