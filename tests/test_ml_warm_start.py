import json

import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import warm_start as study  # noqa: E402
from ml.selloff_execution import Bar, Side  # noqa: E402


def menu(shift=0):
    return [{"item_id": i + shift, "qty": 10, "bid": 30, "ask": 35} for i in range(5)]


def test_fidelity_requires_membership_on_paired_five_item_clocks_and_both_prices():
    original = {t: menu() for t in study.OVERLAP}
    proxy = {t: menu(2) for t in list(study.OVERLAP)[:6]}
    out = study.overlap_summary(proxy, original)
    assert out["passed"] and out["matched_pairs"] == 18 and out["median_common"] == 3
    for candidates in proxy.values():
        candidates[0]["bid"] += 1
        candidates[1]["ask"] += 1
    assert not study.overlap_summary(proxy, original)["passed"]
    assert not study.overlap_summary({t: menu() for t in list(study.OVERLAP)[:5]}, original)[
        "passed"
    ]


def test_no_unannounced_proxy_training_date_or_duplicate_issue():
    with pytest.raises(ValueError, match="disjoint"):
        study.TrainingTape({study.START: []}, {study.START: []}, None)
    with pytest.raises(ValueError, match="disjoint"):
        study.TrainingTape({study.END: []}, {}, None)
    with pytest.raises(ValueError, match="dates or orders"):
        study.fit_days({study.START: [{}]}, {}, None, None, [])


@pytest.mark.parametrize("missing", ["history", "outcome", None])
def test_queue_sees_only_whole_nominal_bars_but_genuine_market_receipts_gate_label(
    missing, monkeypatch
):
    t = study.START + 3600
    hist = list(range(t - 3900, t - 300, 300))
    future = list(range(t, t + 7200, 300))
    row = {"item_id": 1}

    class Tape:
        def __init__(self, market, menus):
            self.trails = {}
            self.bars = {(1, u): Bar(low=Side(u, 2)) for u in hist + [t - 300]}

        def known(self, cutoff):
            assert cutoff == study.CUT
            return {
                u: study.CUT - 1
                for u in hist + future
                if u
                != (
                    hist[-1]
                    if missing == "history"
                    else (future[-1] if missing == "outcome" else 0)
                )
            }

        def outcomes(self, ts, menu, scenario, arrived, cutoff):
            assert ts == t and cutoff == study.CUT
            assert [b.low.price for b in self.trails[t, 1]] == hist
            return [{**row, "label_available_at": study.CUT - 1}], "scored"

    monkeypatch.setattr(study.replay, "ExecutionTape", Tape)
    if missing:
        with pytest.raises(ValueError, match="fit-known five-minute tape"):
            study.TrainingTape({t: [row]}, {}, None)
        return
    tape = study.TrainingTape({t: [row]}, {}, None)
    assert tape.last_known[t] == study.CUT - 1
    labels, status = tape.outcomes(t, [row], study.replay.SCENARIOS[0], {}, study.CUT)
    assert status == "scored" and len(labels) == 1
    with pytest.raises(ValueError, match="cutoff"):
        tape.outcomes(t, [row], study.replay.SCENARIOS[0], {}, study.CUT - 1)


def test_late_synthetic_source_rejected_before_loading_quotes(tmp_path):
    (tmp_path / "native-candidates.csv").write_text("")
    manifest = {
        "artifact_kind": "synthetic_training_only",
        "source_market_sha256": study.MARKET_SHA,
        "catalogue_sha256": study.MAP_SHA,
        "catalogue_actual_receipt": study.END + 9 * 3600 + 27 * 60 + 19,
        "actual_receipt_strict_cutoff": study.CUT + 1,
    }
    (tmp_path / "native-clocks.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="provenance mismatch"):
        study.load_proxy(tmp_path, check=False)


def test_owner_elapsed_target_counts_idle_hours():
    t = study.FITS[0]
    path = {
        "account": {
            "ledger": [
                {
                    "event": "released",
                    "issue": t,
                    "ts": t + 1800,
                    "item_id": 1,
                    "net_cash_flow_gp": 75000,
                    "retained_cost_gp": 0,
                    "retained_units": 0,
                }
            ],
            "gain_at_cost_gp": 75000,
            "occupied_minutes": 30,
            "accepted": 1,
        }
    }
    cell = study.calendar_targets({"0.5": {"warm": path}}, t + 2 * 3600)["0.5"]["warm"]
    assert cell["gp_per_elapsed_hour"] == 37500
    assert cell["tickets_meeting_occupied_targets"] == {"50000": 1, "100000": 1}
    assert cell["meets_elapsed_targets"] == {"50000": False, "100000": False}
