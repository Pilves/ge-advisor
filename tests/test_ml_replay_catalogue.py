import gzip
import json

import pytest

from ml.replay_catalogue import MAPPING, materialize
from ml.snapshots import open_snapshot


def test_catalogue_uses_first_verified_receipt_and_preserves_unknown_limits(tmp_path):
    items = [
        {"id": 12, "name": "Example", "members": True, "limit": 5, "value": 112},
        {"id": 20, "name": "Second", "members": False},
    ]
    body = json.dumps(items).encode()
    (tmp_path / "body.gz").write_bytes(gzip.compress(body))
    entry = {
        "status": 200,
        "url": MAPPING,
        "t_end_unix": 1750000011.3,
        "raw": "body.gz",
        "body_bytes": len(body),
    }
    index = tmp_path / "requests.jsonl"
    entries = [
        {**entry, "t_end_unix": 1750001010},
        {**entry, "status": 304, "t_end_unix": 1},
        {**entry, "url": MAPPING + "/unexpected", "t_end_unix": 2},
        entry,
    ]
    index.write_text("\n".join(map(json.dumps, entries)))
    dst = tmp_path / "catalogue.db"
    assert materialize(index, dst) == (2, 1750000012)
    with open_snapshot(dst, market_only=True) as c:
        assert [
            tuple(r)
            for r in c.execute("SELECT item_id,buy_limit,updated_at FROM items ORDER BY item_id")
        ] == [
            (12, 5, 1750000012),
            (20, None, 1750000012),
        ]
        assert c.execute("SELECT count(*) FROM bucket_5m").fetchone()[0] == 0
    with pytest.raises(FileExistsError):
        materialize(index, dst)
    index.write_text(json.dumps({**entry, "body_bytes": 1}))
    with pytest.raises(ValueError, match="length differs"):
        materialize(index, tmp_path / "bad.db")
    assert not (tmp_path / "bad.db").exists()
