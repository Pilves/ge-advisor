import sqlite3

import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import bank_relist_forward as f  # noqa: E402


def test_receipt_holes_late_waves_and_boundary(tmp_path):
    day = f.DATES[0]
    start, stop = f.start(day), f.close_time(day)
    valuation = start + 56 * 3600
    with sqlite3.connect(tmp_path / "market.db") as db:
        db.execute("CREATE TABLE fetch_log(endpoint,ts,fetched_at,http_status,n_items,revised)")
        db.executemany(
            "INSERT INTO fetch_log VALUES ('5m', ?, ?, 200, 1500, 0)",
            [(t, t + 315) for t in range(start, stop, 300)],
        )
        db.executemany(
            "INSERT INTO fetch_log VALUES ('1h', ?, ?, 200, 1500, 0)",
            [(t, t + 3630) for t in range(start, stop, 3600)],
        )
        assert f.usable(f.coverage(db, day))
        db.execute("DELETE FROM fetch_log WHERE endpoint='1h' AND ts=?", (start,))
        db.execute("UPDATE fetch_log SET revised=1 WHERE ts=?", (start + 300,))
        db.execute("UPDATE fetch_log SET n_items=1 WHERE ts=?", (start + 3600,))
        db.execute(
            "UPDATE fetch_log SET fetched_at=? WHERE ts=?",
            (valuation + 1830, valuation + 300),
        )
        db.execute("UPDATE fetch_log SET fetched_at=? WHERE ts=?", (stop, start + 600))
        audit = f.coverage(db, day)
        assert not f.usable(audit)
        assert audit["missing_issue_1h"] == [start]
        assert audit["missing_5m"] == [start + 300, start + 600, start + 3600]
        assert audit["late_unwind_receipts"] == [valuation + 300]


def test_wait_for_actual_later_bucket_and_gate_clock_before_cached_inputs(tmp_path):
    day = f.DATES[0]
    end = f.close_time(day)
    period = tmp_path / day
    period.mkdir()
    f.save(period / "inputs.json", {"market": "later"})
    assert f.inputs(tmp_path, day, [], end)[1]["status"] == "awaiting close"
    (period / "inputs.json").unlink()
    replay = tmp_path / "captures" / "later"
    replay.mkdir(parents=True)
    (replay / "market.db").touch()
    snapshot = dict(
        stamp="later",
        finished=end + 4000,
        last_5m_receipt=end + 3600,
        last_5m_bucket=end // 300 * 300 - 300,
    )
    _, waiting = f.inputs(tmp_path, day, [snapshot], end + 5000)
    assert waiting["status"] == "awaiting subsequent checkpoint"
    snapshot["last_5m_bucket"] += 300
    _, waiting = f.inputs(tmp_path, day, [snapshot], end + 60)
    assert waiting["status"] == "awaiting subsequent checkpoint"


def test_all_registered_periods_and_both_metrics_must_be_strictly_positive():
    periods = {
        day: dict(
            status="graded",
            versus_native={a: dict(marked_gain_gp=4, after_unwind_gain_gp=2) for a in f.ARMS[1:]},
        )
        for day in f.DATES
    }
    assert f.eligibility({}) is None
    periods[f.DATES[-1]]["versus_native"]["recent_flow"]["after_unwind_gain_gp"] = 0
    assert f.eligibility(periods) == {"bank_fifo": True, "recent_flow": False}
    periods[f.DATES[0]]["status"] = "unresolved receipts"
    assert f.eligibility(periods) is None


def test_capture_survives_rotation_and_freezes_first_complete_market(tmp_path):
    from ge_advisor import db as schema

    root, r65 = tmp_path / "study", tmp_path / "r65"
    root.mkdir()
    (r65 / "market").mkdir(parents=True)
    day = f.DATES[0]
    (root / day).mkdir()
    first, end = f.start(day), f.close_time(day)
    arrivals = [
        ("20261208T1805Z", first - 6 * 3600, first - 7 * 3600),
        ("20261211T1805Z", end + 8 * 3600, first + 3600),
    ]
    completed = []
    for stamp, finished, mapped in arrivals:
        source = r65 / "market" / f"market-daily-{stamp}.db"
        with sqlite3.connect(source) as db:
            db.execute(f"PRAGMA application_id={schema.MARKET_ID}")
            db.execute("CREATE TABLE items(item_id,name,updated_at)")
            db.execute("CREATE TABLE latest(item_id,high,high_time,low,low_time,fetched_at)")
            db.execute("CREATE TABLE fetch_log(endpoint,ts,fetched_at,http_status,n_items,revised)")
            for table in sorted(schema.MARKET_TABLES - {"items", "latest", "fetch_log"}):
                db.execute(f"CREATE TABLE {table}(ts)")
            db.execute("INSERT INTO items VALUES (1,'Potion',?)", (mapped,))
            db.execute("INSERT INTO latest VALUES (1,10,?,9,?,?)", [mapped] * 3)
            for endpoint, step in (("5m", 300), ("1h", 3600)):
                db.executemany(
                    "INSERT INTO fetch_log VALUES (?,?,?,200,1500,0)",
                    [
                        (endpoint, t, t + step + 15)
                        for t in range(first - 8 * 3600, finished - step + 1, step)
                        if t + step + 15 <= finished
                    ],
                )
        when = f.datetime.fromtimestamp(finished, f.UTC).isoformat()
        completed.append(f"{when} refresh rc=0 {stamp}")
        (r65 / "daily.log").write_text("\n".join(completed))
        captures = f.archive(root, r65, finished)
        # R65 can rotate the market immediately after capture.
        source.unlink()
    manifest, waiting = f.inputs(root, day, captures, finished)
    assert waiting is None
    assert manifest["market"] == arrivals[-1][0]
    assert set(manifest["catalogue_sha256"]) == {arrivals[0][0]}
    with sqlite3.connect(root / "captures" / arrivals[0][0] / "catalogue.db") as compact:
        assert compact.execute("SELECT COUNT(*) FROM latest").fetchone()[0] == 1
        assert compact.execute("SELECT updated_at FROM items").fetchone()[0] < first
    assert f.inputs(root, day, [], finished) == (manifest, None)
    assert f.archive(root, r65, finished) == captures


def test_known_rotated_catalogue_leaves_affected_period_unresolved(tmp_path):
    day = f.DATES[0]
    (tmp_path / day).mkdir()
    first, end = f.start(day), f.close_time(day)
    captures = [
        dict(stamp="retained", finished=first - 6 * 3600, last_5m_receipt=first - 6 * 3600),
        dict(stamp="lost", finished=first + 6 * 3600, rotated=True),
    ]
    manifest, waiting = f.inputs(tmp_path, day, captures, end + 8 * 3600)
    assert manifest is None
    assert waiting["status"] == "unresolved catalogues"
    assert waiting["rotated"] == ["lost"]
