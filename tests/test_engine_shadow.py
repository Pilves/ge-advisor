"""engine/shadow.py: the shadow scores' features (causal by construction, tested here on synthetic
buckets) and the two committed tables (checked against the fits that produced them)."""

import json
import math
import random
from importlib.resources import files
from pathlib import Path

import pytest

from ge_advisor.engine import shadow
from ge_advisor.engine.model import Bucket

ROOT = Path(__file__).resolve().parents[1]
PROBES = Path(__file__).parent / "fixtures" / "shadow"
T = 1795000000 + 137  # a decision time 137 s into a 5m bucket


def market(seed: int, start: int, end: int, period: int) -> dict[int, Bucket]:
    """Random two-sided buckets every `period` s from `start` to `end`, some missing, some
    one-sided."""
    rng = random.Random(seed)
    out, price = {}, 1000.0
    for ts in range(start // period * period, end, period):
        price *= math.exp(rng.gauss(0, 0.004))
        if rng.random() < 0.15:
            continue
        low_vol = (
            rng.choice([0, 0, rng.randint(1, 400)]) if rng.random() < 0.2 else rng.randint(1, 400)
        )
        high_vol = rng.randint(0, 400)
        out[ts] = Bucket(
            ts,
            price * 1.02 if high_vol else None,
            high_vol,
            price * rng.uniform(0.99, 1.0) if low_vol else None,
            low_vol,
        )
    return out


def feats(t, five, hours, bid=1001, qty=50):
    m = shadow.market_features(t, five, hours)
    return m | shadow.bid_features(t, five, m, bid, qty)


def test_windows_end_at_the_newest_bucket_known_at_the_decision_time():
    # a 5m bucket counts from 315 s after its start, an hourly one from 70 min
    five, hours = shadow.five_starts(T), shadow.hour_starts(T)
    assert len(five) == shadow.N_FIVE and len(hours) == shadow.N_HOURS
    assert five[-1] + 315 <= T < five[-1] + 300 + 315
    assert hours[-1] + 4200 <= T < hours[-1] + 3600 + 4200
    assert five == sorted(five) and hours == sorted(hours)
    t_edge = five[-1] + 300 + 315  # the next bucket becomes known exactly here
    assert shadow.five_starts(t_edge)[-1] == five[-1] + 300
    assert shadow.five_starts(t_edge - 1)[-1] == five[-1]


@pytest.mark.parametrize("seed", range(5))
def test_features_never_read_a_bucket_closed_or_published_after_the_decision_time(seed):
    """Leakage: buckets after the windows (including the one closed at t but not yet published,
    and every later one) can hold anything without changing a single feature."""
    five = market(seed, T - 10 * 3600, T + 6 * 3600, 300)
    hours = market(seed + 100, T - 9 * 86400, T + 2 * 86400, 3600)
    known5 = {s: b for s, b in five.items() if s + shadow.FIVE_KNOWN_S <= T}
    known1 = {s: b for s, b in hours.items() if s + shadow.HOUR_KNOWN_S <= T}
    assert len(known5) < len(five) and len(known1) < len(hours)
    base = feats(T, known5, known1)
    rng = random.Random(seed)
    poisoned5 = known5 | {
        s: Bucket(s, rng.uniform(1, 9e6), 10**9, rng.uniform(1, 9e6), 10**9)
        for s in five
        if s not in known5
    }
    poisoned1 = known1 | {
        s: Bucket(s, rng.uniform(1, 9e6), 10**9, rng.uniform(1, 9e6), 10**9)
        for s in hours
        if s not in known1
    }
    assert feats(T, poisoned5, poisoned1) == base
    # ...while the newest known bucket of each kind is read
    newest5, newest1 = max(known5), max(known1)
    bumped5 = known5 | {newest5: Bucket(newest5, 2e6, 7, 1e6, 999)}
    bumped1 = known1 | {newest1: Bucket(newest1, 2e6, 10**6, 1e6, 10**6)}
    assert feats(T, bumped5, known1) != base
    assert feats(T, known5, bumped1)["log_turn24"] != base["log_turn24"]


def test_features_match_a_hand_computation():
    starts = shadow.five_starts(T)
    five = {
        starts[-1]: Bucket(starts[-1], 110.0, 30, 100.0, 10),
        starts[-2]: Bucket(starts[-2], 108.0, 10, 99.0, 0),  # no instant-sells
        starts[-4]: Bucket(starts[-4], 107.0, 0, 98.0, 20),
    }
    h = shadow.hour_starts(T)[-1]
    hours = {h: Bucket(h, 120.0, 5, 100.0, 10)}
    f = feats(T, five, hours, bid=99, qty=9)
    assert f["lv12"] == 30 and f["hv12"] == 40 and f["min_vol"] == 30
    assert f["ofi12"] == pytest.approx(10 / 70)
    assert f["ofi3"] == pytest.approx((40 - 10) / 50)  # the newest three starts
    assert f["since_low"] == 0 and f["nbuck_low12"] == 2 and f["nbuck_high12"] == 2
    assert f["persist12"] == pytest.approx(3 / 12)
    assert f["newest_low"] == 100.0 and f["med_low"] == pytest.approx(99.0)
    assert f["turn24h_gp"] == 10 * 100 + 5 * 120
    assert f["dev24h"] == pytest.approx(math.log(99 / 100))
    # only consecutive traded lows make a 5m change: 99 -> 100
    assert f["sig5"] == 0.0
    # a bid at 99 sits 101 bp over the 98 bucket (capture 0.5) and 101 bp under the 100 one
    # (capture 0.01): the touch curve's bands (engine/fill.py)
    assert f["touch12"] == pytest.approx(0.5 * 20 + 0.01 * 10)
    assert f["cross12"] == 20
    assert f["pos_new_bp"] == pytest.approx((99 - 100) / 99 * 1e4)
    assert f["q_rel"] == pytest.approx(math.log10(10 / (f["touch12"] + 1)))
    empty = feats(T, {}, {})
    assert empty["newest_low"] is None and empty["sig5"] is None and empty["since_low"] == 24
    assert empty["log_turn24"] == 0 and empty["pos_new_bp"] is None


# --- tables ---------------------------------------------------------------------------------


def committed(name):
    return json.loads(files("ge_advisor.data").joinpath("shadow", name).read_text("utf-8"))


def test_the_app_ships_the_tables_ml_committed_byte_for_byte():
    for name in ("ranker_points_a8.json", "fill5_lr8.json"):
        shipped = files("ge_advisor.data").joinpath("shadow", name).read_bytes()
        assert shipped == (ROOT / "ml" / "tables" / name).read_bytes(), name


def test_the_a8_table_reproduces_r22s_lightgbm_fit():
    table = shadow.parse_points(committed("ranker_points_a8.json"))
    probes = json.loads((PROBES / "probes_a8.json").read_text())
    # integer points: within a few gp of the stumps' own sum, edges and missing values included
    for p in probes:
        assert shadow.points_score(table, p["x"]) == pytest.approx(p["lightgbm"], abs=3)
    assert any(v is None for p in probes for v in p["x"].values())


def test_the_fill5_table_reproduces_r22s_logistic():
    table = shadow.parse_logistic(committed("fill5_lr8.json"))
    for p in json.loads((PROBES / "probes_fill5.json").read_text()):
        assert shadow.probability(table, p["x"]) == pytest.approx(p["lr8"], abs=1e-12)


def toy_points():
    return shadow.parse_points(
        {
            "version": "toy",
            "base": 100,
            "slot_cash_gp": 1000,
            "kappa_item_default": 1.0,
            "features": [{"feature": "x", "edges": [1.0, 2.0], "points": [-5, 0, 7], "missing": 3}],
        }
    )


def test_a_value_on_an_edge_falls_in_the_lower_bin_and_missing_values_have_their_points():
    table = toy_points()
    score = [shadow.points_score(table, {"x": v}) for v in (0.5, 1.0, 1.5, 2.0, 2.5, None)]
    assert score == [95, 95, 100, 100, 107, 103]
    assert shadow.points_score(table, {"y": 1.0}) is None  # the input was never computed


def test_the_logistic_clips_at_four_sds_and_reads_a_missing_term_as_its_mean():
    table = shadow.parse_logistic(
        {
            "version": "toy",
            "intercept": 0.0,
            "terms": [{"feature": "x", "mean": 0, "sd": 1, "coef": 1}],
        }
    )
    assert shadow.probability(table, {"x": None}) == 0.5
    assert shadow.probability(table, {"x": 100.0}) == pytest.approx(1 / (1 + math.exp(-4)))
    assert shadow.probability(table, {}) is None


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d["features"][0].update(edges=[2.0, 1.0]),
        lambda d: d["features"][0].update(points=[1, 2]),
        lambda d: d["features"][0].update(points=[1, 2, 2.5]),
        lambda d: d["features"][0].update(missing=True),
        lambda d: d.update(base=float("nan")),
        lambda d: d.update(version=""),
        lambda d: d.update(slot_cash_gp=0),
        lambda d: d.update(features=[]),
        lambda d: d.pop("base"),
    ],
)
def test_a_malformed_points_table_is_refused(change):
    doc = {
        "version": "toy",
        "base": 100,
        "slot_cash_gp": 1000,
        "kappa_item_default": 1.0,
        "features": [{"feature": "x", "edges": [1.0, 2.0], "points": [-5, 0, 7], "missing": 3}],
    }
    change(doc)
    with pytest.raises((ValueError, KeyError)):
        shadow.parse_points(doc)


def test_a8_inputs_use_one_slot_of_the_tables_cash_capped_by_the_buy_limit():
    table = toy_points()  # slot_cash 1000
    m = {"log_turn24": 7.0, "sig5": 10.0}
    x = shadow.a8_features(
        table, m, bid=100, unit_profit=5, e_buy_rank=50.0, e_sell_rank=50.0, limit_remaining=4
    )
    # q = min(4, 1000 // 100) = 4; EP = 5 x 0.545 x min(4, 0.765 x 50) = 10.9
    assert x["log_cash"] == pytest.approx(math.log10(400))
    assert x["log_rank_ep"] == pytest.approx(math.log10(1 + 5 * 0.545 * 4))
    assert x["margin_bp"] == 500 and x["edge_sig"] == pytest.approx(500 / (10 * 3**0.5))
    assert x["kappa_item"] == 1.0
    assert (
        shadow.a8_features(
            table, m, bid=1001, unit_profit=5, e_buy_rank=1, e_sell_rank=1, limit_remaining=4
        )
        is None
    )  # not one unit fits the slot: outside the table's domain


def numbers(**kw):
    return {
        "bid": 1001,
        "unit_profit": 40,
        "E_buy_rank": 30.0,
        "E_sell_rank": 25.0,
        "limit_remaining": 500,
    } | kw


def tables():
    return shadow.Tables(
        shadow.parse_points(committed("ranker_points_a8.json")),
        shadow.parse_logistic(committed("fill5_lr8.json")),
    )


def test_row_scores_need_every_input_and_carry_their_table_versions():
    five = market(1, T - 7 * 3600, T, 300)
    hours = market(2, T - 8 * 86400, T, 3600)
    s = shadow.row_scores(tables(), T, five, hours, mode="flip_now", bid=1001, numbers=numbers())
    assert type(s.a8) is int and 0 < s.fill5 < 1
    assert (s.a8_version, s.fill5_version) == ("r22-fold1118", "r22-owner1117")
    night = shadow.row_scores(tables(), T, five, hours, mode="overnight", bid=1001, numbers={})
    assert night.a8 is None and night.a8_version is None and night.fill5 is not None
    gap = shadow.row_scores(
        tables(), T, five, hours, mode="flip_now", bid=1001, numbers=numbers(E_buy_rank=None)
    )
    assert gap.a8 is None and gap.a8_version is None
    none = shadow.row_scores(shadow.Tables(None, None), T, five, hours, mode="flip_now", bid=1001,
                             numbers=numbers())  # fmt: skip
    assert none == shadow.Scores(None, None, None, None)


def test_a_bid_test_row_scores_a8_at_its_control_quote_and_fill5_at_the_bid_it_shows():
    five = market(3, T - 7 * 3600, T, 300)
    hours = market(4, T - 8 * 86400, T, 3600)
    control = shadow.row_scores(tables(), T, five, hours, mode="flip_now", bid=1001,
                                numbers=numbers())  # fmt: skip
    joined = shadow.row_scores(
        tables(),
        T,
        five,
        hours,
        mode="flip_now",
        bid=1000,
        numbers=numbers(bid=1000, unit_profit=41, control_bid=1001),
    )
    assert joined.a8 == control.a8
    assert joined.fill5 != control.fill5
