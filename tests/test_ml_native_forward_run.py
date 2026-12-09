import json
from contextlib import closing

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ge_advisor import db, screener  # noqa: E402
from ml import native_bankroll, native_candidates  # noqa: E402
from ml import native_forward_run as runner
from ml import native_pick_replay as study  # noqa: E402
from ml.replay_session_engine import run as engine_replay  # noqa: E402


def put(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data))


def test_watcher_without_terminal_tape_cannot_start_grading(tmp_path, monkeypatch):
    put(tmp_path / "coverage.json", {"terminal_outcome": {"status": "collecting"}})
    monkeypatch.setattr(
        runner.vintages, "file_hash", lambda p: pytest.fail("Unexpected file hashing")
    )
    with pytest.raises(ValueError, match="no completed"):
        runner.run(tmp_path, tmp_path / "absent", tmp_path, tmp_path / "result")
    assert not (tmp_path / "result").exists()


@pytest.fixture
def ready(tmp_path, monkeypatch):
    v = runner.vintages
    archive = tmp_path / "archive"
    source = tmp_path / "original"
    source.mkdir()
    put(source / "old-market", {"data": "old market"})
    put(source / "map", {"data": "prior catalogue"})
    baseline = tmp_path / "baseline.json"
    put(
        baseline,
        {
            "market": "old-market",
            "catalogues": ["map"],
            "source_sha256": {n: v.file_hash(source / n) for n in ("map", "old-market")},
        },
    )
    monkeypatch.setattr(runner, "BASELINE_SHA256", v.file_hash(baseline))
    bars = {
        "5m": {"ts": v.FINAL_EXIT - 300, "fetched_at": v.FINAL_EXIT + 15},
        "1h": {"ts": v.FINAL_EXIT - 3600, "fetched_at": v.FINAL_EXIT + 30},
    }
    market = archive / "outcome/full.db"
    put(market, {"data": "terminal prices"})
    put(
        archive / "outcome/source.json",
        {
            "outcome_archived_at": v.STOP + 60,
            "accepted_bars": bars,
            "source_market_sha256": v.file_hash(market),
        },
    )
    r = archive / "releases/20261120T003000Z-11112222"
    put(r / "market.db", {"data": "archived catalogue"})
    put(
        r / "source.json",
        {
            "release": r.name,
            "release_started_at": v.FIRST_ISSUE + 1800,
            "archived_at": v.FIRST_ISSUE + 2000,
            "catalogue_sha256": v.file_hash(r / "market.db"),
        },
    )
    put(
        archive / "coverage.json",
        {
            "terminal_outcome": {"status": "ready", "source": "outcome/source.json"},
            "archived_releases": 1,
            "failed_releases": {},
            "unverified_rotation_gaps": [],
        },
    )
    monkeypatch.setattr(runner.time, "time", lambda: v.STOP + 65)
    monkeypatch.setattr(
        v, "outcome_coverage", lambda p, t: bars if (p, t) == (market, v.STOP + 60) else None
    )
    return archive, baseline, source, tmp_path / "results"


def test_fixed_week_and_bankroll_are_published_once_and_reverified(ready, monkeypatch):
    archive, baseline, original, output = ready
    v = runner.vintages
    calls = []

    def export(start, stop, market, catalogues, stage, **kwargs):
        calls.append("export")
        assert (start, stop) == (study.FIRST_NATIVE, v.ISSUE_END)
        c = next((archive / "releases").iterdir()) / "market.db"
        assert catalogues == [original / "map", original / "old-market", c]
        assert kwargs == dict(
            top_k=5,
            reference=baseline,
            include_market_catalogue=False,
            catalogue_available_at={c: v.FIRST_ISSUE + 2000},
        )
        put(stage / "native-candidates.csv", {})
        put(stage / "native-clocks.json", {})
        return {
            "source_sha256": {str(p): v.file_hash(p) for p in [market, *catalogues]},
            "native_reference": {"sha256": v.file_hash(baseline)},
        }

    def evaluate(market, csv, clocks, *, forward):
        calls.append("evaluate")
        assert forward and not output.exists()
        return {
            "source_sha256": v.file_hash(market),
            "scenarios": {"bid30m-exit2h-touch0.5": {"common_clocks": 3}},
            "decision": {"status": "missed"},
        }, {v.FIRST_ISSUE: {"model": 1}}

    def bankroll(market, csv, clocks, evaluation, *, forward):
        calls.append("bankroll")
        assert forward and not output.exists()
        assert json.loads((evaluation / "economics.json").read_text())[
            "choices_sha256"
        ] == v.file_hash(evaluation / "choices.json")
        return {"common_clocks": 3}

    monkeypatch.setattr(native_candidates, "export", export)
    monkeypatch.setattr(study, "evaluate", evaluate)
    monkeypatch.setattr(native_bankroll, "run", bankroll)
    first = runner.run(*ready)
    assert runner.run(*ready) == first
    assert calls == ["export", "evaluate", "bankroll"]
    assert set(first["artifacts"]) == set(runner.ARTIFACTS)
    (output / "choices.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        runner.run(*ready)


def test_tamper_and_failure_do_not_publish_partial_results(ready, monkeypatch):
    archive, baseline, original, output = ready

    def fail(stage, *args):
        put(stage / "economics.json", {"unfinished": True})
        raise ValueError("interrupted")

    monkeypatch.setattr(runner, "grade", fail)
    with pytest.raises(ValueError, match="interrupted"):
        runner.run(*ready)
    assert not output.exists() and not list(output.parent.glob(".native-forward-*"))
    (original / "map").write_bytes(b"bad")
    with pytest.raises(ValueError, match="digest mismatch"):
        runner.run(*ready)
    assert not output.exists()


def test_terminal_prices_only_and_later_catalogue_never_backdates_its_metadata(
    tmp_path, monkeypatch
):
    start = study.FORWARD_START

    def source(name, item, stamp, quote):
        path = tmp_path / name
        with closing(db.connect(path)) as con:
            db.migrate(con)
            db.upsert_items(con, [(item, name, False, 500, None, None, 5)], stamp)
            db.upsert_latest(con, [(item, quote, start - 601, quote - 1, start - 601)], start - 600)
        return path

    old = source("old.db", 1, start - 700, 100)
    compact = source("compact.db", 2, start - 650, 200)
    terminal = source("terminal.db", 3, start - 100, 300)
    with closing(db.connect(terminal)) as con:
        db.record_fetch(con, "5m", start - 600, start - 285, 200, 100)
        db.upsert_buckets(con, "5m", start - 600, [(99, 111, 20, 110, 30)])

    def screen(conn, ts, *a, **kwargs):
        assert {r[0] for r in conn.execute("SELECT item_id FROM latest")} == (
            {1} if ts == start else {1, 2}
        )
        assert {r[0] for r in conn.execute("SELECT item_id FROM items")} == (
            {1} if ts == start else {2}
        )
        assert {r[0] for r in conn.execute("SELECT item_id FROM bucket_5m")} == {99}
        return [], {"passed": 0}

    monkeypatch.setattr(screener, "run_screen", screen)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    rows = engine_replay(
        [start, start + 3600],
        terminal,
        [old, compact],
        scratch,
        include_market_catalogue=False,
        catalogue_available_at={compact: start},
    )
    assert [r["status"] for r in rows] == ["abstained", "abstained"]
