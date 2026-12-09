import csv
import json
import sqlite3
from contextlib import closing

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from test_ml_native_candidates import native_plan  # noqa: E402

from ge_advisor import db, screener  # noqa: E402
from ge_advisor.config import Config  # noqa: E402
from ml import native_pick_forecast as live  # noqa: E402

FIT = live.study.FORWARD_START
ISSUE = FIT + 3600
BEFORE = ISSUE - 180


def backup(path, *, catalogue=False):
    cfg = Config(db_path=path)
    db.initialize_storage(cfg)
    with closing(db.market_connection(cfg)) as con, con:
        db.upsert_items(con, [(2, "Item", False, 100, None, None, 5)], FIT - 86400)
        if not catalogue:
            bar = ISSUE - 600
            db.upsert_buckets(con, "5m", bar, [(2, 102, 50, 100, 50)])
            db.record_fetch(con, "5m", bar, bar + 315, 200, 100)
    return path


@pytest.fixture
def history(tmp_path, monkeypatch):
    monkeypatch.setattr(live.time, "time", lambda: BEFORE)
    market = backup(tmp_path / "market.db")
    first = live.study.FIRST_NATIVE
    files = tmp_path / "candidates.csv", tmp_path / "clocks.json"
    ticket = {
        "ts": first,
        "rank": 1,
        "item_id": 123,
        "bid": 100,
        "ask": 110,
        "qty": 10,
        "rank_ep": 5.0,
        "unit_profit": 8,
    }
    with files[0].open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=ticket)
        writer.writeheader()
        writer.writerow(ticket)
    times = list(range(first, FIT, 3600))
    clocks = [{"ts": t, "status": "abstained", "exported": 0} for t in times]
    clocks[0] = dict(ticket, status="order", exported=1)
    files[1].write_text(
        json.dumps(
            dict(
                start=first,
                stop_exclusive=FIT,
                clocks=clocks,
                market="original",
                catalogues=[],
                source_sha256={"original": live.digest(market)},
                candidates_sha256=live.digest(files[0]),
                top_k=5,
            )
        )
    )
    return market, [], *files, ISSUE, tmp_path / "decision.json"


def native_order(conn, ts, cfg, params, ctx, mode):
    assert ts == ISSUE and mode == "session" and ctx.slots == 1
    assert conn.execute("SELECT max(fetched_at) FROM fetch_log").fetchone()[0] < BEFORE
    return native_plan(5, params, ctx), {"passed": 3}


def test_paper_seal_reuses_real_menu_and_never_settles_current_hour(history, monkeypatch):
    monkeypatch.setattr(screener, "run_screen", native_order)
    monkeypatch.setattr(live.study, "past_drop_rates", lambda _, fits: {FIT: (100, 0.1, {5: 0.2})})
    old = live.study.ExecutionTape.outcomes

    def check(self, t, *a):
        assert t + 2 * 3600 < FIT - 300
        return old(self, t, *a)

    monkeypatch.setattr(live.study.ExecutionTape, "outcomes", check)
    record = live.seal_hour(*history)
    assert json.loads(history[-1].read_bytes()) == record
    assert record["status"] == "order" and record["input_receipts_before"] == BEFORE
    assert record["native_label_receipts_before"] == FIT - 300
    assert record["frequency_label_receipts_before"] == FIT - 14400
    assert [r["rank"] for r in record["menu"]] == [1, 2, 3]
    assert record["orders"]["engine"]["item_id"] == 3
    assert record["orders"]["model"] == record["orders"]["engine"]
    assert record["orders"]["frequency"]["item_id"] == 5
    assert record["training"]["frequency_training_rows"] == 100
    assert record["selection"]["model_fallback"]
    with pytest.raises(FileExistsError):
        live.seal_hour(*history)


def test_real_abstention_can_be_sealed_but_unsupported_engine_cannot(history, monkeypatch):
    monkeypatch.setattr(screener, "run_screen", lambda *a, **kw: ([], {"stale": True}))
    with pytest.raises(ValueError, match="unavailable"):
        live.seal_hour(*history)
    assert not history[-1].exists()
    monkeypatch.setattr(screener, "run_screen", lambda *a, **kw: ([], {"passed": 0}))
    monkeypatch.setattr(live.study, "past_drop_rates", lambda _, fits: {FIT: (100, 0.1, {})})
    record = live.seal_hour(*history)
    assert record["status"] == "abstained" and record["menu"] == []
    assert record["orders"] == dict.fromkeys(live.study.ARMS)


def test_wrong_file_future_history_or_missing_training_clock_is_refused(history):
    candidates, clocks = history[2:4]
    manifest = json.loads(clocks.read_bytes())
    cases = [
        (dict(manifest, candidates_sha256="a" * 64), "does not match"),
        (dict(manifest, source_sha256={"original": "a" * 64}), "exact archived sources"),
        (
            dict(manifest, start=manifest["start"] + 3600, clocks=manifest["clocks"][1:]),
            "matching engine clock",
        ),
        (dict(manifest, clocks=manifest["clocks"][:2] + manifest["clocks"][3:]), "missing"),
        (
            dict(
                manifest,
                stop_exclusive=ISSUE + 3600,
                clocks=manifest["clocks"]
                + [
                    {"ts": FIT, "status": "abstained", "exported": 0},
                    {"ts": ISSUE, "status": "abstained", "exported": 0},
                ],
            ),
            "future issue",
        ),
    ]
    for change, msg in cases:
        clocks.write_text(json.dumps(change))
        with pytest.raises(ValueError, match=msg):
            live.seal_hour(*history)
    # A self-consistent compact history can still omit a necessary dated training clock.
    change = dict(manifest, stop_exclusive=FIT - 3 * 3600, clocks=manifest["clocks"][:-3])
    clocks.write_text(json.dumps(change))
    with pytest.raises(ValueError, match="incomplete training grid"):
        live.seal_hour(*history)
    assert not history[-1].exists()


def test_future_source_on_catalogue_without_fetches_or_on_current_market(history, tmp_path):
    directory = tmp_path / "catalogue"
    directory.mkdir()
    catalogue = backup(directory / "old.db", catalogue=True)
    info = live.source_info(catalogue, BEFORE, primary=False)
    assert info["latest_fetch_receipt"] is None
    with closing(sqlite3.connect(catalogue)) as c, c:
        c.execute("UPDATE items SET updated_at=?", (BEFORE,))
    with pytest.raises(ValueError, match="read cutoff"):
        live.seal_hour(history[0], [catalogue], *history[2:])
    with closing(sqlite3.connect(history[0])) as c, c:
        c.execute("UPDATE fetch_log SET fetched_at=?", (ISSUE + 1,))
    with pytest.raises(ValueError, match="read cutoff"):
        live.seal_hour(*history)
    assert not history[-1].exists()


def test_deadline_and_archived_marker_cannot_be_backdated(history, monkeypatch):
    market, *_, path = history
    marker = market.parent / "source.json"
    marker.write_text(
        json.dumps(
            {
                "catalogue_sha256": live.digest(market),
                "release_started_at": BEFORE - 1,
                "archived_at": BEFORE + 1,
            }
        )
    )
    with pytest.raises(ValueError, match="source time"):
        live.seal_hour(*history)
    marker.unlink()
    monkeypatch.setattr(live.time, "time", lambda: ISSUE)
    with pytest.raises(ValueError, match="future whole"):
        live.seal_hour(*history)
    assert not path.exists()


def test_crossing_deadline_during_selection_cannot_publish(history, monkeypatch):
    monkeypatch.setattr(screener, "run_screen", native_order)

    def late(*args):
        monkeypatch.setattr(live.time, "time", lambda: ISSUE)
        return {FIT: (100, 0.1, {})}

    monkeypatch.setattr(live.study, "past_drop_rates", late)
    with pytest.raises(TimeoutError):
        live.seal_hour(*history)
    assert not history[-1].exists()


def test_premature_market_bar_cannot_enter_an_issue_menu(history):
    with closing(sqlite3.connect(history[0])) as con, con:
        db.record_fetch(con, "5m", ISSUE - 300, BEFORE - 1, 200, 100)
    with pytest.raises(ValueError, match="has not closed"):
        live.seal_hour(*history)
    assert not history[-1].exists()
