from types import SimpleNamespace

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import owner_winner_forward as forward  # noqa: E402


def test_collects_only_completed_successful_sources(tmp_path):
    (tmp_path / "daily.log").write_text(
        "2027-01-06T06:06:30Z refresh rc=0 20270106T0605Z\n"
        "2027-01-06T18:06:30Z refresh rc=1 20270106T1805Z\n"
        "2027-01-07T06:06:30Z refresh rc=0 20270107T0605Z\n"
    )
    now = forward.utcstamp("20270106T1850Z")
    assert [r[2] for r in forward.captures(tmp_path, now)] == ["20270106T0605Z"]
    (tmp_path / "snap").mkdir()
    file = tmp_path / "snap/visitor0-20270106T0606Z.db"
    file.touch()
    assert forward.matched_account(tmp_path, *forward.captures(tmp_path, now)[0][:2]) == file
    (tmp_path / "snap/visitor0-20270106T0605Z.db").touch()
    with pytest.raises(ValueError, match="unique"):
        forward.matched_account(tmp_path, *forward.captures(tmp_path, now)[0][:2])


def test_nonempty_receipt_lookback_and_rotated_source(tmp_path, monkeypatch):
    stamp = "20270106T0605Z"
    start = forward.utcstamp(stamp)
    (tmp_path / "daily.log").write_text("2027-01-06T06:06:30Z refresh rc=0 20270106T0605Z\n")
    market_dir = tmp_path / "market"
    market_dir.mkdir()
    market = market_dir / f"market-daily-{stamp}.db"
    market.write_bytes(b"finished market")
    root = tmp_path / "saved"
    root.mkdir()

    from contextlib import nullcontext

    def snapshot(*args, **kwargs):
        row = (forward.START - 2 * forward.DAY, start - 300, start)
        return nullcontext(
            SimpleNamespace(execute=lambda *a: SimpleNamespace(fetchone=lambda: row))
        )

    monkeypatch.setattr(forward, "open_snapshot", snapshot)
    assert forward.preserve(tmp_path, root, "early", start - 1) is None
    info = forward.preserve(tmp_path, root, "early", start + 100)
    market.unlink()
    assert (root / "early/market.db").read_bytes() == b"finished market"
    assert forward.preserve(tmp_path, root, "early", start + forward.DAY) == info


def test_open_session_bid_remains_in_denominator(tmp_path):
    import sqlite3

    account = tmp_path / "account.db"
    with sqlite3.connect(account) as db:
        db.execute(
            "CREATE TABLE event_offers(offer_id INTEGER,placed_ts INTEGER,first_ts INTEGER,"
            "item_id INTEGER,price INTEGER,total INTEGER,side TEXT,opening INTEGER)"
        )
        db.execute(
            "CREATE TABLE ge_bridge_events(event_id INTEGER,type TEXT,"
            "body TEXT,received_at INTEGER)"
        )
        db.execute("INSERT INTO event_offers VALUES(1,151,151,7,30,4,'buy',0)")
        db.execute("INSERT INTO ge_bridge_events VALUES(1,'placed','{}',152)")
    known = pd.DataFrame(columns=forward.model.LABEL_COLUMNS)
    issued, tail = forward.issued(known, account, 100, 200)
    assert len(issued) == tail == 1
    assert issued.iloc[0].placed_observed and not issued.iloc[0].label72_valid
    assert issued.iloc[0].entry_known_ts == 152
