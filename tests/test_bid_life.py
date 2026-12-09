"""Params.bid_life_min (r68 P1): off by default and then exactly as before; set, the buy is
planned, timed and called for a bid the owner gives that many minutes.

Identity: `fixtures/bid_life/identity.json` holds the sha256 of each screen, plan, volume-flip
list and group of slot calls below as computed by the production tree before the parameter
existed (d84b182). Rewrite it only from such a tree:
`PYTHONPATH=<that tree>/src:tests uv run python tests/test_bid_life.py --write`."""

import hashlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from test_engine_score import CTX, NOW, flat_item, make_item, recent_window

from ge_advisor import settings
from ge_advisor.engine import max_order, score, verdict
from ge_advisor.engine.model import Bucket, Params

IDENTITY = Path(__file__).parent / "fixtures" / "bid_life" / "identity.json"
# The hand-worked fills below are the trailing hour's, as in test_max_order.
MAX = Params(trailing_flow_weight=1.0)


# --- identity with the tree before the parameter -------------------------------------------


def _items():
    window = {f"vol{v}": make_item(window=recent_window(vol_mult=v)) for v in (0.015, 0.1, 0.3, 3)}
    items = {
        "default": make_item(),
        **window,
        "cash_bound": make_item(buy_limit=100_000, limit_used=0),
        "flat_1k": flat_item(1000.0, 1100.0),
        "flat_cheap": flat_item(50.0, 56.0),
        "flat_dear": flat_item(2_000_000.0, 2_100_000.0, buy_limit=8, limit_used=0),
    }
    return {name: replace(item, item_id=100 + i) for i, (name, item) in enumerate(items.items())}


def _contexts():
    wallet = replace(CTX, bankroll=100_000_000, liquid=100_000_000, slots=8)
    return {
        "14m": CTX,
        "100m_8": wallet,
        "100m_8_plus1s": replace(wallet, now=NOW + 1),
        "100m_8_plus299s": replace(wallet, now=NOW + 299),
        "1m_3": replace(CTX, bankroll=1_000_000, liquid=1_000_000, slots=3),
    }


def _params():
    session = settings.load_params("session")
    return {
        "session": session,
        "trailing": MAX,
        "rank_ep": replace(session, rank_hold_floor_h=0.0),
    }


def _calls():
    at_market = [
        Bucket(NOW - 600, 1100.0, 100, 1000.0, 100),
        Bucket(NOW - 300, 1100.0, 100, 999.0, 50),
    ]
    behind = [
        Bucket(NOW - 600, 1100.0, 100, 1004.0, 100),
        Bucket(NOW - 300, 1100.0, 100, 1006.0, 50),
    ]
    markets = {"at_market": at_market, "behind": behind, "quiet": []}
    fills = {
        "empty": (0, 0, None),
        "part_recent": (30, 30_000, NOW - 120),
        "part_old": (30, 30_000, NOW - 700),
    }
    clocks = {"none": (None, None), "test": (NOW + 600, None), "test_over": (NOW - 1, None),
              "night": (None, NOW + 3600), "night_over": (None, NOW - 1)}  # fmt: skip
    out = {}
    for market, buckets in markets.items():
        for fill, (filled, spent, last) in fills.items():
            for age in (120, 540, 600, 660, 1200, 7200):
                for clock, (test_until, window_end) in clocks.items():
                    for known in (True, False):
                        for stale in (False, True):
                            if last is not None and NOW - last > age:
                                continue
                            key = f"buy/{market}/{fill}/{age}/{clock}/{known}/{stale}"
                            out[key] = dict(
                                side="buy", state="BUYING", price=1_000, qty=100,
                                filled=filled, spent=spent, placed_at=NOW - age,
                                last_fill_at=last, now=NOW, buckets=buckets, latest=None,
                                stale=stale, unit_cost=None, held_since=None, exempt=False,
                                collected_qty=0, collected_gp=0, placed_known=known,
                                quoted_ask=1_090, test_until=test_until, window_end=window_end,
                            )  # fmt: skip
    for market, buckets in markets.items():
        for age in (600, 7200, 9000):
            out[f"sell/{market}/{age}"] = dict(
                side="sell", state="SELLING", price=1_100, qty=100, filled=0, spent=0,
                placed_at=NOW - age, last_fill_at=None, now=NOW, buckets=buckets, latest=None,
                stale=False, unit_cost=1_000, held_since=NOW - age, exempt=False,
            )  # fmt: skip
    return out


def outputs() -> dict:
    """Every screen, plan, volume-flip list and slot call above, as JSON values."""
    items, contexts = _items(), _contexts()
    out = {}
    for pname, params in _params().items():
        for cname, ctx in contexts.items():
            cands = [score.evaluate(item, params, ctx) for item in items.values()]
            ranked, meta = score.rank_plan(cands, params, ctx)
            out[f"{pname}/{cname}"] = {
                "ranked": [asdict(c) for c in ranked],
                "meta": meta,
                "flips": max_order.volume_flips(cands, params, ctx),
            }
    calls: dict[str, dict] = {}
    for key, kw in _calls().items():
        group = "call/" + "/".join(key.split("/")[:3])
        calls.setdefault(group, {})[key] = asdict(
            verdict.slot_call(**kw, params=settings.load_params("session"))
        )
    return out | calls


def digests() -> dict[str, str]:
    """sha256 of each output's canonical JSON."""
    return {
        key: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        for key, value in outputs().items()
    }


def test_off_by_default_every_screen_plan_and_call_is_the_production_trees():
    assert Params().bid_life_min == 0.0 and settings.load_params("session").bid_life_min == 0.0
    expected = json.loads(IDENTITY.read_text())
    got = digests()
    assert got.keys() == expected.keys()
    assert [key for key in expected if got[key] != expected[key]] == []


# --- the buy window ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("life", "buy_n"), [(0.1, 1), (5, 1), (7, 1), (10, 2), (14.9, 2), (30, 6), (500, 21)]
)
def test_the_buy_rests_the_bid_life_in_whole_buckets(life, buy_n):
    # NOW is on a boundary: live from 5 min, 22 usable buckets after the reaction bucket.
    s = max_order.handoff(NOW, 2.0, 5, "UTC", life)
    assert s["buy_end_at"] == NOW + 300 + buy_n * 300
    assert s["sell_start_at"] == s["buy_end_at"] + 300 and s["sell_end_at"] == NOW + 7200
    assert s["buy_phase"] == buy_n / 24 and s["sell_phase"] == (22 - buy_n) / 24
    assert s["buy_window_h"] == buy_n / 12
    assert max_order.handoff(NOW, 2.0, 5, "UTC", 0.0) == max_order.handoff(NOW, 2.0, 5, "UTC")


def test_the_sell_keeps_a_bucket_and_no_room_for_both_legs_is_still_no_schedule():
    # 30 min: 4 usable buckets, so a 10-min bid takes 2 and leaves 2 to sell.
    s = max_order.handoff(NOW, 0.5, 5, "UTC", 10)
    assert (s["buy_phase"], s["sell_phase"]) == (2 / 6, 2 / 6)
    assert max_order.handoff(NOW, 0.5, 5, "UTC", 60)["buy_phase"] == 3 / 6
    # 15 min: one usable bucket, too few for a buy and a sell, with or without a bid life.
    assert max_order.handoff(NOW, 0.25, 5, "UTC", 10) is None
    assert max_order.handoff(NOW, 0.25, 5, "UTC") is None


# --- the forecast, the slot time and the rank --------------------------------------------------


def test_a_ten_minute_bid_forecasts_ten_minutes_of_fills():
    base = score.evaluate(make_item(), MAX, CTX)
    c = score.evaluate(make_item(), replace(MAX, bid_life_min=10), CTX)
    n, n0 = c.numbers, base.numbers
    assert c.passed and (c.bid, c.ask, c.unit_profit, c.qty) == (base.bid, base.ask, 71, 150)
    # 2 of 24 buckets to buy, 20 to sell (22 usable), against 11 and 11.
    assert (n["buy_phase"], n["sell_phase"]) == (2 / 24, 20 / 24)
    # Touch 6,000 / 4,500 an hour at ratio 2 over 2 h; crossing 7,200 / 3,000 at capture 0.1.
    assert n["E_buy"] == pytest.approx(1000) and n["E_sell"] == pytest.approx(7500)
    assert n["E_buy_rank"] == pytest.approx(120) and n["E_sell_rank"] == pytest.approx(500)
    # The rank's B = 0.765 x 120 = 91.8 < 150, C = 0.545 x 91.8: the short bid buys less.
    assert n["rank_ep"] == pytest.approx(71 * 0.545 * 0.765 * 120)
    assert n["rank_ep"] < n0["rank_ep"]
    # The order fills inside ten minutes, so it holds the slot as long as before.
    assert n["expected_sold_units"] == n0["expected_sold_units"] == 81
    assert n["cycle_h"] == pytest.approx(n0["cycle_h"])
    assert n["rank_per_hold_h"] == pytest.approx(n["rank_ep"] / 0.5)


def test_the_slot_holds_the_bid_at_most_its_life_and_then_sells_what_it_bought():
    item = make_item(window=recent_window(vol_mult=0.1))
    c = score.evaluate(item, replace(MAX, bid_life_min=10), CTX)
    n = c.numbers
    # Touch 600 / 450 an hour: E_buy 600 x 2 x 2/24 = 100, B = min(150, 76.5).
    assert n["touch_rate_buy"] == pytest.approx(600) and n["touch_rate_sell"] == pytest.approx(450)
    assert n["expected_bought_qty"] == pytest.approx(0.765 * 100)
    assert n["buy_time_h"] == pytest.approx(10 / 60)  # 150 units would take 0.33 h
    assert n["sell_time_h"] == pytest.approx(0.765 * 100 / (0.765 * 450))
    assert n["cycle_h"] == pytest.approx(10 / 60 + 5 / 60 + 100 / 450)
    # 0.47 h: V1's 0.5 h floor binds; a longer life holds the slot past it.
    assert n["rank_per_hold_h"] == pytest.approx(n["rank_ep"] / 0.5)
    longer = score.evaluate(item, replace(MAX, bid_life_min=15), CTX).numbers
    assert longer["buy_time_h"] == pytest.approx(15 / 60) and longer["cycle_h"] > 0.5
    assert longer["rank_per_hold_h"] == pytest.approx(longer["rank_ep"] / longer["cycle_h"])


def test_an_order_the_short_bid_cannot_sell_five_percent_of_is_dropped():
    item = make_item(window=recent_window(vol_mult=0.015))
    assert score.evaluate(item, MAX, CTX).passed
    c = score.evaluate(item, replace(MAX, bid_life_min=10), CTX)
    assert c.reasons == ("too little expected to sell this session (6 of 150)",)


def test_plans_and_volume_flips_follow_the_shorter_window():
    params = replace(MAX, bid_life_min=10)
    items = [replace(make_item(window=recent_window(vol_mult=v)), item_id=i)
             for i, v in enumerate((0.1, 0.3, 1, 3), start=1)]  # fmt: skip
    cands = [score.evaluate(item, params, CTX) for item in items]
    ranked, meta = score.rank_plan(cands, params, CTX, free_slots=2)
    chosen = [c for c in ranked if c.selected]
    assert len(chosen) == 2 and all(c.numbers["buy_phase"] == 2 / 24 for c in chosen)
    assert [c.item_id for c in ranked] == [
        c.item_id for c in sorted(cands, key=max_order.rank_key) if c.passed
    ] + [c.item_id for c in cands if not c.passed]
    for f in max_order.volume_flips(cands, params, CTX):
        assert f["buy_time_h"] <= 10 / 60


# --- the slot call -----------------------------------------------------------------------------

AT_MARKET = [Bucket(NOW - 600, 1100.0, 100, 1000.0, 100), Bucket(NOW - 300, 1100.0, 100, 999.0, 50)]


def call(life=10, **kw):
    base = dict(
        side="buy", state="BUYING", price=1_000, qty=100, filled=0, spent=0,
        placed_at=NOW - 600, last_fill_at=None, now=NOW, buckets=AT_MARKET, latest=None,
        stale=False, unit_cost=None, held_since=None, exempt=False, quoted_ask=1_090,
        params=replace(MAX, bid_life_min=life),
    )  # fmt: skip
    return verdict.slot_call(**(base | kw))


def test_an_empty_bid_is_cancelled_once_it_has_rested_its_life():
    assert call(placed_at=NOW - 599).verdict == "at_market"
    c = call()
    assert (c.verdict, c.action, c.qty, c.collect_gp) == ("life_over", "cancel", 100, 100_000)
    assert "planned to rest 10 min" in c.reasons[0] and "100,000 gp" in c.reasons[0]
    # Off, the same bid is At market whatever its age.
    assert call(life=0, placed_at=NOW - 7200).verdict == "at_market"


def test_a_part_filled_bid_keeps_while_it_fills_and_lists_what_it_bought_when_it_stops():
    filling = call(placed_at=NOW - 1500, filled=30, spent=30_000, last_fill_at=NOW - 600)
    assert filling.verdict == "filling"
    c = call(
        placed_at=NOW - 1500,
        filled=30,
        spent=30_000,
        last_fill_at=NOW - 601,
        collected_qty=0,
        buckets=[*AT_MARKET, Bucket(NOW - 900, 1100.0, 100, None, 0)],
    )
    assert (c.verdict, c.action, c.qty, c.collect_gp) == ("life_over", "cancel", 70, 70_000)
    assert c.reasons[-1].startswith("List the 30 bought so far at ")


def test_overnight_running_tests_unknown_placement_stale_prices_and_sells_keep_their_calls():
    for kw in (
        {"window_end": NOW + 3600},
        {"window_end": NOW - 1},
        {"test_until": NOW + 300},
        {"placed_known": False},
        {"stale": True},
        {"side": "sell", "state": "SELLING", "price": 1_100, "unit_cost": 1_000},
    ):
        assert call(placed_at=NOW - 7200, **kw) == call(life=0, placed_at=NOW - 7200, **kw), kw
    # The placement test's own 15 min run first; then the bid life applies.
    assert call(test_until=NOW + 1).verdict == "at_market"
    assert call(placed_at=NOW - 900, test_until=NOW).verdict == "life_over"


@pytest.mark.parametrize("age", [599, 600, 899, 900, 7200])
@pytest.mark.parametrize(
    "clock",
    [{}, {"test_until": NOW + 300}, {"test_until": NOW - 200}, {"window_end": NOW + 3600},
     {"placed_known": False}],
)  # fmt: skip
def test_the_life_ends_exactly_when_an_empty_bid_is_called_timed_out(age, clock):
    ends = verdict.life_ends_at(NOW - age, replace(MAX, bid_life_min=10), **clock)
    c = call(placed_at=NOW - age, **clock)
    assert (c.verdict == "life_over") == (ends is not None and NOW >= ends)
    assert verdict.life_ends_at(NOW - age, MAX, **clock) is None  # no bid life: never


if __name__ == "__main__" and sys.argv[1:] == ["--write"]:
    IDENTITY.parent.mkdir(parents=True, exist_ok=True)
    IDENTITY.write_text(json.dumps(digests(), indent=1, sort_keys=True) + "\n")
