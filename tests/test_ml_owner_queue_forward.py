"""Compare the offline queue grader with exact units on a synthetic split checkpoint."""

import hashlib
import json
import sqlite3
import time
from contextlib import closing
from datetime import UTC, datetime

import pytest
from test_policy_fill_labels import event, mark, save
from test_stack_completion_labels import sell

from ge_advisor import db
from ge_advisor.config import Config

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import owner_queue_forward as study  # noqa: E402

START = int(datetime(2026, 11, 20, 2, tzinfo=UTC).timestamp())
STOP = int(datetime(2026, 11, 27, tzinfo=UTC).timestamp())
MATURE = STOP + 1800
CHECKPOINT = MATURE + 600
ITEM = 987654321


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seal(folder):
    files = ("market.db", "accounts/default.db")
    manifest = {
        "version": 1,
        "primary_account": "default.db",
        "sha256": {name: sha(folder / name) for name in files},
    }
    (folder / "backup.json").write_text(json.dumps(manifest))
    return manifest


@pytest.fixture
def backup(tmp_path, monkeypatch, request):
    folder = tmp_path / "set"
    folder.mkdir()
    cfg = Config(db_path=folder / "market.db")
    db.initialize_storage(cfg)
    start = START * 1000

    mode = getattr(request, "param", None)
    make_notice = event if mode == "buy_only" else sell

    def notice(offset_ms, kind, done=0, units=None):
        since = None
        if offset_ms == 900000:
            if mode == "crossing_fill":
                since = start + 899000
            elif mode == "last_unchanged_ms":
                since = start + 899999
        return make_notice(
            start + offset_ms, kind, done, item=ITEM, qty=100, units=units, since=since
        )

    with closing(db.account_connection(cfg)) as c:
        save(
            c,
            [
                mark(start - 60_000, "login"),
                notice(60000, "placed"),
                notice(100000, "fill", 2, 2),
                notice(300000, "fill", 5, 3),
                notice(899999, "fill", 9, 4),
                notice(900000, "fill", 14, 5),
                notice(1110000, "fill", 15, 1),
                notice(1110000, "cancelled", 15),
                notice(1111000, "cleared", 15),
            ],
            until=MATURE * 1000,
        )
        assert c.execute("select count(*) from event_offers").fetchone()[0] == 1
        assert c.execute("select skipped_lines from ge_bridge_event_cursor").fetchone()[0] == 0
    times = range(START - 4 * 3600, MATURE, 300)
    with closing(db.market_connection(cfg)) as c, c:
        c.executemany(
            "INSERT INTO fetch_log(endpoint,ts,fetched_at,http_status,n_items,revised) "
            "VALUES ('5m',?,?,200,1,0)",
            ((t, t + 315) for t in times),
        )
        c.executemany(
            "INSERT INTO bucket_5m(ts,item_id,avg_high,high_vol,avg_low,low_vol) "
            "VALUES (?,?,21,10,21,10)",
            ((t, ITEM) for t in times),
        )
        if mode == "buy_only":
            c.execute("UPDATE bucket_5m SET avg_high=NULL, high_vol=0")
    seal(folder)
    monkeypatch.setattr(time, "time", lambda: CHECKPOINT + 3600)
    return folder


def test_early_gate_precedes_every_file_read(tmp_path, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: MATURE - 1)
    # A nonexistent archive has no manifest and must never be dereferenced at this clock.
    with pytest.raises(ValueError):
        study.grade(tmp_path / "absent", checkpoint=CHECKPOINT)


@pytest.mark.parametrize("name", ["market_sha", "owner_sha", "cursor"])
def test_supplied_pins_must_match_both_verified_files_and_cursor(backup, name):
    invalid = MATURE - 1 if name == "cursor" else "0" * 64
    with pytest.raises(ValueError):
        study.grade(backup, checkpoint=CHECKPOINT, **{name: invalid})


def test_primary_role_must_be_the_default_account(backup):
    marker = backup / "backup.json"
    value = json.loads(marker.read_bytes())
    value["primary_account"] = "alternate.db"
    marker.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        study.grade(backup, checkpoint=CHECKPOINT)


@pytest.mark.parametrize("role", ["market.db", "accounts/default.db"])
def test_retained_nonempty_journal_is_rejected_even_when_main_file_hash_matches(backup, role):
    source = backup / role
    source.with_name(source.name + "-journal").write_bytes(b"uncheckpointed synthetic store")
    with pytest.raises(ValueError):
        study.grade(backup, checkpoint=CHECKPOINT)


def test_layout_markers_are_checked_after_hashes(backup):
    market, owner = backup / "market.db", backup / "accounts/default.db"
    temporary = backup / "swap"
    market.rename(temporary)
    owner.rename(market)
    temporary.rename(owner)
    seal(backup)
    with pytest.raises(ValueError):
        study.grade(backup, checkpoint=CHECKPOINT)


def test_low_confirmed_cursor_precludes_a_grade_even_with_late_physical_capture(backup):
    with closing(sqlite3.connect(backup / "accounts/default.db")) as c, c:
        c.execute("UPDATE ge_bridge_event_cursor SET covered_to=?", (MATURE - 1,))
    seal(backup)
    assert study.grade(backup, checkpoint=CHECKPOINT)["status"] == "incomplete"


def test_one_order_matches_exact_exposure_and_same_side_tape(backup):
    manifest = json.loads((backup / "backup.json").read_bytes())
    result = study.grade(
        backup,
        checkpoint=CHECKPOINT,
        cursor=MATURE,
        market_sha=manifest["sha256"]["market.db"],
        owner_sha=manifest["sha256"]["accounts/default.db"],
    )
    assert result["status"] != "incomplete"
    dates = result["dates"]
    assert list(dates) == [f"2026-11-{day}" for day in range(20, 27)]
    assert all(set(day) == {"buy", "sell"} for day in dates.values())
    assert all(day["buy"]["coverage"].get("placements", 0) == 0 for day in dates.values())
    assert all(
        dates[f"2026-11-{day}"]["sell"]["coverage"].get("placements", 0) == 0
        for day in range(21, 27)
    )
    sell_day = dates["2026-11-20"]["sell"]
    coverage = sell_day["coverage"]
    assert coverage["placements"] == coverage["scored"] == 1
    assert coverage["whole_bars"] == sell_day["unique_item_bars"] == 2
    assert coverage["placement_partial_units"] == 2
    assert coverage["terminal_partial_units"] == 6
    # The joined sell tick starts with four units of queue. It carries across both bars.
    # The right-edge trade at +900s is in the partial bucket. The cancel-time trade counts.
    expected = {"listed:0.5": 3, "listed:1": 8, "smooth:0.5": 4, "smooth:1": 10}
    assert set(sell_day["kernels"]) == set(expected)
    for key, predicted in expected.items():
        cell = sell_day["kernels"][key]
        assert cell["orders"] == 1
        assert cell["actual_units"] == 7
        assert cell["posted_units"] == 100
        assert cell["remaining_units"] == 98
        assert cell["sim_units"] == predicted
        assert cell["signed_error_units"] == predicted - 7
        assert cell["absolute_error_units"] == abs(predicted - 7)
        assert cell["mean_absolute_error_share_posted"] == pytest.approx(abs(predicted - 7) / 100)
        assert cell["largest_order_share_absolute_error"] == 1
        assert cell["signed_error_after_largest"] == 0
    encoded = json.dumps(result).lower()
    assert str(ITEM) not in encoded and str(backup).lower() not in encoded
    assert '"offer_id"' not in encoded and '"item_id"' not in encoded
    assert sha(backup / "market.db") == manifest["sha256"]["market.db"]
    assert sha(backup / "accounts/default.db") == manifest["sha256"]["accounts/default.db"]


@pytest.mark.parametrize("failure", ["missing_whole_bar", "late_queue_receipt"])
def test_incomplete_same_side_tape_excludes_both_kernels(backup, failure):
    with closing(sqlite3.connect(backup / "market.db")) as c, c:
        if failure == "missing_whole_bar":
            c.execute("UPDATE bucket_5m SET avg_high=NULL, high_vol=0 WHERE ts=?", (START + 600,))
        else:
            c.execute(
                "UPDATE fetch_log SET fetched_at=? WHERE ts=? AND endpoint='5m'",
                (START + 10, START - 600),
            )
    seal(backup)
    result = study.grade(backup, checkpoint=CHECKPOINT)
    cells = result["dates"]["2026-11-20"]["sell"]
    assert cells["coverage"]["placements"] == 1 and not cells["coverage"].get("scored", 0)
    assert all(v.get("orders", 0) == 0 for v in cells["kernels"].values())


@pytest.mark.parametrize("backup", ["crossing_fill"], indirect=True)
def test_fill_interval_crossing_eligible_right_edge_excludes_point_estimate(backup):
    result = study.grade(backup, checkpoint=CHECKPOINT)
    cells = result["dates"]["2026-11-20"]["sell"]
    assert cells["coverage"]["placements"] == 1 and not cells["coverage"].get("scored", 0)
    assert all(v.get("orders", 0) == 0 for v in cells["kernels"].values())


def test_missing_terminal_archive_has_no_positive_verdict(tmp_path, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: CHECKPOINT + 1)
    missing = tmp_path / "unavailable" / "set"
    result = study.grade(missing, checkpoint=CHECKPOINT)
    assert result["status"] == "incomplete" and result["reason"]
    assert not missing.exists()


@pytest.mark.parametrize("backup", ["last_unchanged_ms"], indirect=True)
def test_explicit_offline_last_observation_excludes_that_millisecond(backup):
    result = study.grade(backup, checkpoint=CHECKPOINT)
    cell = result["dates"]["2026-11-20"]["sell"]
    # The offline fill at +900000ms was still absent at +899999ms; it is wholly in the tail.
    assert cell["coverage"]["scored"] == 1
    assert cell["kernels"]["listed:1"]["actual_units"] == 7
    assert cell["coverage"]["terminal_partial_units"] == 6


def test_advertised_cli_uses_exact_archive_and_serializes_aggregate_json(backup, capsys):
    def iso(t):
        return datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    assert (
        study.main(
            [
                "--backup-set",
                str(backup),
                "--checkpoint",
                iso(CHECKPOINT),
                "--cursor",
                iso(MATURE),
                "--market-sha256",
                sha(backup / "market.db"),
                "--owner-sha256",
                sha(backup / "accounts/default.db"),
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "complete"
    assert result["overall"]["sell"]["kernels"]["listed:1"]["actual_units"] == 7


def test_replayed_cancel_after_horizon_cannot_prove_continued_execution():
    earlier = {
        "type": "cancelled",
        "state": "CANCELLED_SELL",
        "event_id": 1,
        "t_ms": 800,
        "offline": True,
        "unobserved": False,
        "done": 4,
    }
    later = dict(earlier, event_id=2, t_ms=1200, offline=False)
    stop, reason = study._exit([earlier, later], {}, 10, 1000)
    assert stop is None
    assert reason


@pytest.mark.parametrize("backup", ["buy_only"], indirect=True)
def test_bids_use_seller_initiated_volume_and_keep_both_registered_touches(backup):
    result = study.grade(backup, checkpoint=CHECKPOINT)
    assert result["status"] == "complete"
    assert result["overall"]["sell"]["coverage"]["placements"] == 0
    buy = result["overall"]["buy"]
    assert buy["coverage"]["scored"] == 1 and buy["unique_item_bars"] == 2
    assert set(buy["kernels"]) == {"listed:0.5", "listed:1"}
    assert buy["kernels"]["listed:0.5"]["sim_units"] == 3
    assert buy["kernels"]["listed:1"]["sim_units"] == 8
    assert buy["kernels"]["listed:1"]["actual_units"] == 7


def test_symlink_and_visitor_paths_rejected_before_manifest_access(tmp_path, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: CHECKPOINT + 1)
    root = tmp_path / "set"
    root.mkdir()
    (root / "accounts").symlink_to(tmp_path, target_is_directory=True)
    for path in (root, tmp_path / "visitors" / "sample" / "set"):
        with pytest.raises(ValueError, match="primary-owner backup paths"):
            study.grade(path, checkpoint=CHECKPOINT)


@pytest.mark.parametrize(
    "stamp", ["2026-11-27", "2026-11-27T02:30:00+02:00", "2026-02-30T00:00:00Z"]
)
def test_cli_rejects_ambiguous_or_invalid_physical_clock(stamp, tmp_path):
    with pytest.raises(SystemExit) as exc:
        study.main(["--backup-set", str(tmp_path), "--checkpoint", stamp])
    assert exc.value.code == 2
