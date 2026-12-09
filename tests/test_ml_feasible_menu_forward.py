from types import SimpleNamespace

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from ml import feasible_menu_forward as study  # noqa: E402
from ml.selloff_execution import Bar, Side  # noqa: E402


def test_guard_precedes_archive_access(monkeypatch, tmp_path):
    monkeypatch.setattr(study.time, "time", lambda: study.START)
    with pytest.raises(ValueError, match="November 27"):
        study.run(tmp_path, tmp_path, tmp_path, tmp_path / "out")
    assert list(tmp_path.iterdir()) == []


def test_post_exit_liquidation_uses_one_symbol_at_a_time_and_real_depth():
    t = study.TERMINAL
    account = {
        "cash_change_gp": -500,
        "inventory": {6: {"units": 2, "cost_gp": 200}, 3: {"units": 4, "cost_gp": 200}},
    }
    tape = SimpleNamespace(
        exempt={6},
        bars={
            (3, t - 300): Bar(low=Side(500, 900)),
            (3, t): Bar(low=Side(100.98, 19)),
            (6, t): Bar(low=Side(999, 999)),
            (6, t + 300): Bar(low=Side(111.75, 20)),
            (3, t + 900): Bar(low=Side(49.99, 30)),
        },
    )
    result = study.liquidation(account, tape, set(range(t - 300, t + 1800, 300)))
    assert [(r["item_id"], r["units"]) for r in result["orders"]] == [
        (3, 1),
        (6, 2),
        (3, 0),
        (3, 3),
    ]
    assert result["gain_gp"] == -500 + 98 + 222 + 147
    assert result["additional_occupied_minutes"] == 20
    assert result["unpriced_units_by_item"] == {}


def test_paired_wealth_revalues_shared_units_once_and_uses_highest_lot_cost():
    def account(cash, lots):
        rows = [
            {"event": "released", "item_id": i, "retained_units": n, "retained_cost_gp": n * p}
            for i, n, p in lots
        ]
        return {
            "ending_cash_gp": cash,
            "ledger": rows,
            "inventory": {i: {"units": sum(n for k, n, _ in lots if k == i)} for i, _, _ in lots},
        }

    a = account(100, [(1, 4, 11), (1, 2, 7), (2, 2, 19)])
    b = account(120, [(1, 4, 17), (2, 4, 8)])
    assert study.wealth_stress(a, b) == [-20 - 2 * 19, -20 + 2 * 17]


class Tape:
    bars = {}
    exempt = set()
    latest = study.TERMINAL + 3600

    def __init__(self):
        self.receipts = set(range(study.START, self.latest, 300))

    def known(self, cutoff):
        return self.receipts

    def outcomes(self, ts, rows, scenario, known, cutoff):
        (row,) = rows
        gain = row["qty"] * row["rank"]
        return [
            dict(
                row,
                status="order",
                label_available_at=ts + 7200,
                occupied_minutes=10,
                bought=row["qty"],
                sold_at_ask=row["qty"],
                inventory=0,
                liquidated=0,
                net_cash_flow_gp=gain,
                realized_matched_gp=gain,
                uncertain_active_buckets=0,
            )
        ], "scored"


def fixture_inputs():
    menus = {t: [] for t in study.ISSUES}
    for t in list(menus)[:2]:
        menus[t] = [
            {
                "ts": t,
                "rank": rank,
                "item_id": rank,
                "qty": 2,
                "bid": 100,
                "ask": 110,
                "buy_limit": 2,
                "buy_limit_group": None,
            }
            for rank in range(1, 7)
        ]
    clocks = {t: {"status": "order" if rows else "abstained"} for t, rows in menus.items()}
    rates = {day: (12, 0.2, {6: 0.9}) for day in study.DAYS}
    return menus, clocks, rates


def test_all_dates_full_frequency_and_null_coverage():
    menus, clocks, rates = fixture_inputs()
    tape = Tape()
    report = study.evaluate(menus, clocks, tape, rates, tape.latest)
    assert report["scheduled_hours"] == 167
    assert report["calendar_hours"] == 168
    assert len(report["coverage"]) == 167
    assert report["decision"] == "missed"
    primary = report["scenarios"]["0.5"]["paths"]
    assert primary["first_feasible"]["decisions"][1]["rank"] == 2
    assert primary["rank_one"]["decisions"][1]["action"] == "limit"
    assert primary["frequency"]["decisions"][0]["rank"] == 6
    assert primary["frequency"]["decisions"][1]["rank"] == 1
    assert report["scenarios"]["0.5"]["comparisons"]["rank_one"]["day_block_se"] == 0
    deltas = {d["ts"]: d for d in primary["first_feasible"]["decisions"]}
    assert deltas[study.END - 3600]["action"] == "no_menu"

    tape.receipts.remove(study.TERMINAL + 1500)
    incomplete = study.evaluate(menus, clocks, tape, rates, tape.latest)
    assert incomplete["decision"] == "incomplete"
    assert incomplete["missing_liquidation_buckets"] == [study.TERMINAL + 1500]
    tape.receipts.add(study.TERMINAL + 1500)
    tape.receipts.remove(study.START + 300)
    incomplete = study.evaluate(menus, clocks, tape, rates, tape.latest)
    assert incomplete["coverage"][study.START]["missing_execution_buckets"] == [study.START + 300]
    assert "scenarios" not in incomplete


def test_paired_day_se_uses_covariance_between_policies_with_zero_activity_days():
    dates = [study.native.utc_date(t) for t in study.DAYS]

    def account(gains):
        return {
            "occupied_minutes": 120,
            "gp_per_occupied_hour_at_cost": sum(gains) / 2,
            "days_by_issue": {
                dates[i]: {"gain_at_cost_gp": gp, "occupied_minutes": 60}
                for i, gp in enumerate(gains)
            },
        }

    a = account([10, 30])
    assert study.paired_rate(a, account([15, 35])) == {
        "difference_gp_per_hour": -5,
        "day_block_se": 0,
    }
    assert study.paired_rate(a, account([30, 10]))["day_block_se"] == pytest.approx(
        (7 / 6 * 200) ** 0.5
    )


def test_archive_entrypoint_pins_full_menu_and_rechecks_immutable_output(monkeypatch, tmp_path):
    import csv

    menus, clocks, rates = fixture_inputs()
    archive = tmp_path / "archive"
    marker = archive / "outcome/source.json"
    marker.parent.mkdir(parents=True)
    study.archive_tools.save_json(marker, {"outcome_archived_at": Tape.latest})
    market = archive / "public"
    market.write_text("public test fixture")
    spec = {
        "source_sha256": {str(market): study.archive_tools.file_hash(market)},
        "outcome_marker_sha256": study.archive_tools.file_hash(marker),
    }
    monkeypatch.setattr(study.time, "time", lambda: study.archive_tools.STOP + 1)
    monkeypatch.setattr(study.native_forward_run, "inputs", lambda *args: (market, [], {}, spec))
    monkeypatch.setattr(study.native, "ExecutionTape", lambda *args: Tape())
    monkeypatch.setattr(study.native, "past_drop_rates", lambda *args: rates)
    output = tmp_path / "output"

    def export(start, end, input_market, catalogues, stage, **kw):
        assert start == study.native.FIRST_NATIVE and end == study.END
        assert kw["include_market_catalogue"] is False and kw.get("top_k") is None
        stage.mkdir()
        csv_path = stage / "native-candidates.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(menus[study.START][0]))
            writer.writeheader()
            for rows in menus.values():
                writer.writerows(rows)
        emitted = []
        for t, rows in menus.items():
            clock = dict(clocks[t], ts=t, exported=len(rows))
            if rows:
                clock.update({k: rows[0][k] for k in study.native_candidates.TERMS})
            emitted.append(clock)
        manifest = dict(
            top_k=None,
            clocks=emitted,
            candidates_sha256=study.archive_tools.file_hash(csv_path),
            source_sha256=spec["source_sha256"],
            native_reference={"sha256": study.native_forward_run.BASELINE_SHA256},
        )
        study.archive_tools.save_json(stage / "native-clocks.json", manifest)
        return manifest

    monkeypatch.setattr(study.native_candidates, "export", export)
    args = (archive, tmp_path / "baseline.json", tmp_path, output)
    first = study.run(*args)
    assert first == study.run(*args)
    assert set(first["artifacts"]) == set(study.ARTIFACTS)
    (output / "economics.json").write_text("different")
    with pytest.raises(ValueError, match="digest mismatch"):
        study.run(*args)
