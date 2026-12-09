import json

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import potion_patience as study  # noqa: E402

START = study.midnight("2026-11-11")
STOP = START + study.DAY
CUTOFF = STOP + study.DAY


def ticket(ts, item, rank, *, potion=True, gp=10, gain=10, bought=1, extra=0):
    return {
        "ts": ts,
        "item_id": item,
        "rank": rank,
        "bid": 100,
        "ask": 120,
        "qty": 2,
        "is_potion": potion,
        "f8": 0.1,
        "f5": 0.2,
        "f7": 0.3,
        "known_at": ts + 9 * 3600,
        "bought": bought,
        "ok": True,
        "censor_reason": "",
        "occupied_hours_short": 1,
        "occupied_hours_patient": 1 + extra,
        "marked_gp_short": gp,
        "marked_gp_patient": gp + gain,
        "realized_gp_short": gp,
        "realized_gp_patient": gp + gain,
        "held_short": 0,
        "held_patient": 0,
    }


def test_cost_uses_net_all_native_rank_one_and_both_temporal_boundaries():
    rows = pd.DataFrame(
        [
            ticket(START, 1, 1, gp=20, potion=False),
            ticket(START, 2, 2, gp=900, gain=30, extra=1),
            ticket(START + 3600, 2, 1, gp=-5, gain=25),
            ticket(START + 7200, 1, 1, gp=0, gain=0, bought=0),
            ticket(START + 9000, 8, 1, gp=10000) | {"known_at": STOP},
            ticket(STOP - study.EMBARGO, 3, 1, gp=9000) | {"known_at": STOP - 1},
            ticket(START + 100, 4, 1, gp=7000) | {"ok": False, "censor_reason": "gap"},
            ticket(STOP, 1, 1, gp=6000),
        ]
    )
    model = study.fit(rows, START, STOP, STOP)
    audit = model["training"]
    assert audit["offered_rows"] == 7
    assert audit["embargoed_rows"] == audit["known_too_late_rows"] == 1
    assert audit["unsupported_before_cutoff_rows"] == 1
    assert audit["potion_rows"] == 3
    assert audit["native_rank_one"] == {
        "offered": 6,
        "used": 3,
        "filled": 2,
        "negative_marked": 1,
        "marked_gp": 15,
        "occupied_hours": 3.0,
    }
    assert model["slot_gp_per_hour"] == 5
    assert model["intercept"] == pytest.approx((30 - 5 + 25) / 3)
    clean = rows.loc[0:2, ["rank", "bid", "qty", "f5", "f7", "f8"]]
    assert study.predict(json.loads(json.dumps(model)), clean).shape == (3,)


def test_grade_matched_denominators_cost_per_changed_ticket_and_top_rank_sensitivity():
    model = study.fit(pd.DataFrame([ticket(START, 6, 1)]), START, STOP, CUTOFF)
    hold = CUTOFF
    # StandardScaler assigns scale 1 to constant predictors. Only the f5 feature is active.
    model.update(intercept=0.0, coef=[0, 0, 0, 0, 1, 0])
    rows = pd.DataFrame(
        [
            ticket(hold, 4, 3, potion=False),
            ticket(hold, 1, 1) | {"ok": False, "censor_reason": "gap", "f5": 3.2},
            ticket(hold, 2, 2, gain=40, extra=1) | {"f5": 1.2},
            ticket(hold + 3600, 1, 1, gp=0, gain=0, bought=0) | {"f5": 2.2},
            ticket(hold + 3600, 2, 2, gain=-10, extra=1),
        ]
    )
    result = study.grade(model, rows, hold, hold + 2 * study.DAY)
    assert result["offered_potions"] == 4
    assert result["offered_patient_choices"] == 3
    assert result["censor_reasons"] == {"gap": 1}
    assert result["all"]["paired"] == 3
    all_pat = result["all"]["policies"]["always_patient"]
    sel = result["all"]["policies"]["selective"]
    assert sel["net_delta_vs_short"] == 30
    assert sel["extra_hours_vs_short"] == 1
    assert sel["marked_delta_vs_short"] == 40
    assert sel["patient_choices"] == 2
    assert sel["net_gp_per_patient_choice"] == 15
    assert sel["patient_choices_with_buys"] == 1
    assert all_pat["net_delta_vs_short"] == 10
    assert result["all"]["selective_net_delta_vs_always_patient"] == 20
    assert result["filled_only"]["paired"] == 2
    assert result["concentration"]["selective"]["net_excluding_best_ticket"] == 0
    top = result["top_native_potion_per_clock"]
    assert top["offered"] == 2 and top["paired"] == 1 and top["filled"] == 0
    assert result["daily"]["2026-11-14"]["paired"] == 0
    with pytest.raises(ValueError, match="overlaps"):
        study.grade(model, rows, START, STOP)


def test_missing_or_duplicate_evidence_and_negative_native_rate():
    sample = ticket(START, 6, 1, gp=-10)
    rows = pd.DataFrame([sample])
    assert study.fit(rows, START, STOP, CUTOFF)["slot_gp_per_hour"] == 0
    with pytest.raises(ValueError, match="Duplicate ticket"):
        study.fit(pd.DataFrame([sample, sample]), START, STOP, CUTOFF)
    with pytest.raises(ValueError, match="supported label"):
        study.fit(rows.assign(marked_gp_patient=float("nan")), START, STOP, CUTOFF)
    with pytest.raises(ValueError, match="issue-time predictor"):
        study.fit(rows.assign(f5=float("nan")), START, STOP, CUTOFF)
    with pytest.raises(ValueError, match="native rank-one occupied time"):
        study.fit(rows.assign(occupied_hours_short=0), START, STOP, CUTOFF)
