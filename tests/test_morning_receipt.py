"""Morning quote receipt boundaries and immutability."""

import json

import pytest

pytest.importorskip("pandas")

from ml import morning_receipt as receipt


def test_nonoverlapping_entry_and_ask_windows():
    at = receipt.EVENING
    threshold = at + 8 * 3600
    receipt.clock(at, "entry", at)
    receipt.clock(at, "entry", threshold - 1)
    for t in (at - 1, threshold):
        with pytest.raises(ValueError):
            receipt.clock(at, "entry", t)
    receipt.clock(at, "asks", threshold + 30)
    receipt.clock(at, "asks", threshold + 299)
    for t in (threshold, threshold + 29, threshold + 300):
        with pytest.raises(ValueError):
            receipt.clock(at, "asks", t)
    with pytest.raises(ValueError):
        receipt.clock(at, "unknown", threshold)


def test_receipt_digest_order_and_preservation(tmp_path):
    p = tmp_path / "board.json"
    a = dict(cases=[1, 2], at=32)
    b = dict(at=32, cases=[1, 2])
    receipt.write(p, a)
    assert receipt.fingerprint(a) == receipt.fingerprint(b) == receipt.digest(p)
    assert json.loads(p.read_bytes()) == a
    with pytest.raises(FileExistsError):
        receipt.write(p, {"at": 4})
    assert receipt.read(p) == a
    with pytest.raises(ValueError):
        receipt.fingerprint({"x": float("inf")})
