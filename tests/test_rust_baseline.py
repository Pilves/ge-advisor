"""Offline baseline benchmark on the real API fixtures (tests/fixtures/api/INDEX.md)."""

import gzip
import hashlib
import json
import sys
from contextlib import closing
from pathlib import Path

import pytest

from ge_advisor import db, wiki_api
from ge_advisor.config import Config
from ge_advisor.web.render_cache import DEFAULT_PAGE
from scripts import rust_baseline, rust_hourly_bench

LATEST_AT = 1794907632  # 2026-11-17T09:27:12Z


def _load(name):
    file = Path(__file__).parent / "fixtures" / "api" / f"{name}.json.gz"
    with gzip.open(file, "rt", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def snapshot(tmp_path):
    path = tmp_path / "market.db"
    with closing(db.connect(path)) as conn:
        conn.execute(f"PRAGMA application_id = {db.MARKET_ID}")
        db.migrate(conn)
        db.upsert_items(conn, wiki_api.parse_mapping(_load("mapping")), LATEST_AT + 6)
        db.upsert_latest(conn, wiki_api.parse_latest(_load("latest")), LATEST_AT)
        for period, fetched_at in (("5m", LATEST_AT + 2), ("1h", LATEST_AT + 4)):
            ts, rows = wiki_api.parse_bucket(_load(period))
            db.upsert_buckets(conn, period, ts, rows, fetched_at=fetched_at)
    return path


def test_cli_measures_both_modes_and_leaves_snapshot_untouched(snapshot, monkeypatch, capsys):
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    monkeypatch.setenv("GE_DB_PATH", str(snapshot.parent / "unused.db"))
    monkeypatch.setattr(sys, "argv", ["rust_baseline.py", str(snapshot), "--repeat", "2"])
    rust_baseline.main()
    report = json.loads(capsys.readouterr().out)
    assert report["snapshot_sha256"] == digest == hashlib.sha256(snapshot.read_bytes()).hexdigest()
    assert list(snapshot.parent.iterdir()) == [snapshot]
    assert report["decision_at"] == report["latest_fetched_at"] == LATEST_AT
    assert report["bankroll_gp"] == 100_000_000 and report["slots"] == 8
    assert report["account"] == "empty" and report["screen_profiler"] == "cProfile"
    first, second = report["samples"]
    for mode in ("session", "overnight"):
        assert first[mode]["considered"] == second[mode]["considered"] == 1486
        assert first[mode]["ranked_quotes_sha256"] == second[mode]["ranked_quotes_sha256"]
        assert first[mode]["timings_ms"].keys() >= {"baseline", "evaluate", "rank", "total"}
    for sample in (first, second):
        assert sample["cockpit"]["parts"] == list(DEFAULT_PAGE)
        assert sample["cockpit"]["elapsed_ms"] > 0
        probe = sample["hourly"]
        assert probe["latest_items"] == 4558
        assert probe["rows"] == probe["usable_rows"] == 2964
        for name in ("sqlite_first", "sqlite_warm", "sqlite_and_tuples", "additional_buckets"):
            assert probe[f"{name}_ms"] > 0


def test_rejects_live_or_incomplete_snapshots(snapshot):
    with pytest.raises(ValueError, match="MODEL_EPOCH"):
        rust_baseline.benchmark(snapshot, now=Config().model_epoch - 1)
    with closing(db.connect(snapshot)) as conn:
        conn.execute("DELETE FROM latest")
        conn.commit()
        with pytest.raises(ValueError, match="checkpointed"):
            rust_baseline.benchmark(snapshot)
    with pytest.raises(ValueError, match="no latest prices"):
        rust_baseline.benchmark(snapshot)


def test_hourly_fingerprint_includes_empty_series_and_missing_prices(snapshot, tmp_path):
    private = tmp_path / "private"
    private.mkdir()
    cfg, _, now = rust_baseline._prepare(snapshot, private)

    def fingerprint(buckets):
        assert not buckets[47]
        assert len(buckets[45]) == 1
        assert buckets[45][0].avg_high is None
        return rust_hourly_bench._digest({45: buckets[45], 47: buckets[47]})

    sample = rust_baseline._hourly(cfg, now, fingerprint)
    assert sample["buckets_sha256"] == (
        "b4a369dfa25b012f68c91e9c62ccbad640447eba07e01feadba4beb525871096"
    )


def test_refuses_missing_file_and_empty_runs(tmp_path):
    path = tmp_path / "missing.db"
    with pytest.raises(ValueError, match="market snapshot"):
        rust_baseline.benchmark(path)
    with pytest.raises(ValueError, match="repeat"):
        rust_baseline.benchmark(path, repeat=0)
    assert not path.exists()
