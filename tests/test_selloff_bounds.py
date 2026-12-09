"""Statistical identification bounds for five-minute advance-warning labels."""

from contextlib import closing
from itertools import product

import pytest

from ge_advisor import db

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import selloff_bounds as sb  # noqa: E402

T = (sb.MODEL_EPOCH // 1800 + 12) * 1800


def _truth(states):
    if states[:2] != "CC":
        return None
    return next((i * 300 for i, s in enumerate(states[2:], 1) if s == "X"), None)


def test_all_seven_bar_patterns_match_all_feasible_completions_and_leads():
    for partial in product("CX?", repeat=7):
        leads = []
        for replacement in product("CX", repeat=partial.count("?")):
            states = iter(replacement)
            leads.append(_truth("".join(next(states) if c == "?" else c for c in partial)))
        hits = [lead for lead in leads if lead is not None]
        assert sb.onset_interval("".join(partial)) == (
            int(len(hits) == len(leads)),
            int(bool(hits)),
            min(hits, default=None),
            max(hits, default=None),
        )


def _row(ts, item, ref, states, model, baseline, as_of=T + 4000):
    lo, hi, first, last = sb.onset_interval(states)
    return {
        "ts": ts,
        "item_id": item,
        "reference_gp": ref,
        "bar_states": states,
        "bar_sources": ",".join("item_missing" if s == "?" else "observed" for s in states),
        "onset_lower": lo,
        "onset_upper": hi,
        "first_start_min_s": first,
        "first_start_max_s": last,
        "horizon_mature": True,
        "grade_as_of": as_of,
        "model": model,
        "baseline": baseline,
    }


@pytest.mark.parametrize("left,right", [(100, 100), (100, 110), (110, 100)])
@pytest.mark.parametrize("signs", [(1, 1), (1, -1), (-1, 1), (-1, -1)])
def test_joint_optimisation_matches_price_completions_on_overlapping_windows(left, right, signs):
    # Unknown shared bar is the only possible positive for the first window,
    # and must be above the second threshold to allow the second onset.
    a, b = "CCCCCC?", "?CCXCCC"
    parts = [_row(T, 1, left, a, True, False), _row(T + 1800, 1, right, b, True, False)]
    real_values = []
    for price in [90, 97, 100, 106.7, 120]:
        a_start = _truth(a[:-1] + ("X" if 100 * price <= 97 * left else "C"))
        b_start = _truth(("X" if 100 * price <= 97 * right else "C") + b[1:])
        real_values.append(signs[0] * (a_start is not None) + signs[1] * (b_start is not None))
    assert sb._joint_total(pd.DataFrame(parts).assign(sign=signs)) == [
        min(real_values),
        max(real_values),
    ]


def test_pairing_cancels_shared_unknowns_and_links_adjacent_item_windows():
    grades = pd.DataFrame(
        [
            _row(T, 11, 100.0, "CCCCCC?", True, False),
            _row(T + 1800, 11, 100.0, "?CXCCCC", True, False),
            _row(T, 22, 100.0, "CCCCCCC", False, True),
            _row(T + 1800, 22, 100.0, "CCCCCCC", False, True),
            _row(T + 3600, 33, 100.0, "???????", True, True),
        ]
    )
    stats = sb.paired_bounds(grades, "model", "baseline")
    assert stats["shared"] == 1
    assert stats["paired_gain_bounds"] == [1, 1]
    assert [(x["gain_lower"], x["gain_upper"]) for x in stats["per_clock"]] == [
        (0, 1),
        (0, 1),
        (0, 0),
    ]
    assert stats["model"]["joint_hit_bounds"] == [1, 2]
    # Different frozen vintages could revise the overlapping boundary value.
    grades.loc[grades.ts.eq(T + 1800), "grade_as_of"] += 1
    assert sb.paired_bounds(grades, "model", "baseline")["paired_gain_bounds"] == [0, 2]
    with pytest.raises(ValueError, match="same clocks"):
        sb.paired_bounds(grades.iloc[[0, 1, 2, 4]], "model", "baseline")


def test_archive_distinguishes_unknown_sources_and_strict_vintages(tmp_path):
    path = tmp_path / "bounds.db"
    with closing(db.connect(path)) as conn:
        db.migrate(conn)
        for step in range(-27, 6):
            bar = T + step * 300
            rows = [(item, 101, 5, 97 if step == 2 else 100, 4) for item in range(1, 15)]
            db.upsert_buckets(conn, "5m", bar, rows, fetched_at=bar + 315)
        conn.execute("UPDATE bucket_5m SET low_vol=0 WHERE ts=? AND item_id=1", (T + 300,))
        conn.execute("DELETE FROM fetch_log WHERE ts=?", (T + 900,))
        conn.execute("UPDATE fetch_log SET n_items=1 WHERE ts=?", (T + 1200,))
        conn.commit()
    watches = pd.DataFrame([{"ts": T, "item_id": 1, "reference_gp": 100.0}])
    full = sb.bound_watches(path, watches).iloc[0]
    assert full.bar_states == "CC?X??C"
    assert full.bar_sources.split(",")[2:6] == [
        "item_missing",
        "observed",
        "feed_gap",
        "suspect_feed",
    ]
    assert (full.onset_lower, full.onset_upper) == (1, 1)
    assert (full.first_start_min_s, full.first_start_max_s) == (300, 600)
    # Exactly at receipt of the crossing vintage it cannot yet be used.
    partial = sb.bound_watches(path, watches, as_of=T + 600 + 315).iloc[0]
    assert partial.bar_states == "CC?????"
    assert partial.bar_sources.split(",")[3:] == ["vintage_unavailable"] + ["pending"] * 3
    assert not partial.horizon_mature
    assert (partial.onset_lower, partial.onset_upper) == (0, 1)
    with pytest.raises(ValueError, match="six clean"):
        sb.bound_watches(path, watches.assign(observed_history_clean=False))
    with pytest.raises(ValueError, match="Duplicate"):
        sb.bound_watches(path, pd.concat([watches, watches]))
