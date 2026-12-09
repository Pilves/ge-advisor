"""The hold clock (r68 P3): Params.hold_market_h and Params.hold_dump_h, off by default and then
exactly as before.

Identity: `fixtures/hold_clock/identity.json` holds the sha256 of each group of held-stock calls
(verdict.held_call) and resting-sell calls (verdict.slot_call, sell side) below, as computed by the
tree before the parameters existed (12a94b2). Rewrite it only from such a tree:
`PYTHONPATH=<that tree>/src:tests uv run python tests/test_hold_clock.py --write`."""

import hashlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

from ge_advisor import settings
from ge_advisor.engine import verdict
from ge_advisor.engine.model import Bucket, Params
from ge_advisor.engine.tax import break_even_ask, net_proceeds

IDENTITY = Path(__file__).parent / "fixtures" / "hold_clock" / "identity.json"
NOW = 1_795_000_013  # 13 s after a five-minute boundary
NEWEST = NOW - 13 - 300  # the newest closed bucket's start
H = 3600


def buckets(high, low=None, n=3):
    """`n` closed buckets ending in the last 15 min with instant-buys at `high` (and instant-sells
    at `low`)."""
    return [
        Bucket(NEWEST - 300 * i, high, 100, low, 100 if low is not None else 0) for i in range(n)
    ]


MARKETS = {
    "up": buckets(1_120.0, 1_100.0),  # 15-min price 1,119
    "flat": buckets(1_051.0, 1_040.0),  # 15-min price 1,050
    "down": buckets(990.0, 980.0),  # 15-min price 989: under a 1,000 cost's break-even
    "one": buckets(1_051.0, 1_040.0, n=1),  # too few for a 15-min price
    "none": [],
}
AGES = {"unknown": None, "30m": 1_800, "3h": 3 * H, "5h": 5 * H, "25h": 25 * H, "50h": 50 * H}


def _held():
    out = {}
    for market, bars in MARKETS.items():
        for age, seconds in AGES.items():
            for cost in (None, 1_000, 1_080):
                for quoted in (None, 1_090, 1_200):
                    for stale in (False, True):
                        out[f"held/{market}/{age}/{cost}/{quoted}/{stale}"] = dict(
                            qty=100, unit_cost=cost, now=NOW, buckets=bars, stale=stale,
                            exempt=False, quoted_ask=quoted,
                            held_since=None if seconds is None else NOW - seconds,
                        )  # fmt: skip
    return out


def _sells():
    out = {}
    for market, bars in MARKETS.items():
        for age, seconds in AGES.items():
            for price in (1_000, 1_100, 1_300):
                for placed in (600, 3 * H):
                    for fill in (None, NOW - 300):
                        out[f"sell/{market}/{age}/{price}/{placed}/{fill}"] = dict(
                            side="sell", state="SELLING", price=price, qty=100,
                            filled=0 if fill is None else 10,
                            spent=0 if fill is None else price * 10,
                            placed_at=NOW - placed, last_fill_at=fill, now=NOW, buckets=bars,
                            latest=None, stale=False, unit_cost=1_000, exempt=False,
                            held_since=None if seconds is None else NOW - seconds,
                        )  # fmt: skip
    return out


def outputs(params: Params) -> dict:
    """Every call above as JSON values, grouped by kind and market."""
    out: dict[str, dict] = {}
    for key, kw in _held().items():
        group = "/".join(key.split("/")[:2])
        out.setdefault(group, {})[key] = asdict(verdict.held_call(**kw, params=params))
    for key, kw in _sells().items():
        group = "/".join(key.split("/")[:2])
        out.setdefault(group, {})[key] = asdict(verdict.slot_call(**kw, params=params))
    return out


def digests(params: Params) -> dict[str, str]:
    return {
        key: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        for key, value in outputs(params).items()
    }


def test_off_by_default_every_held_and_resting_sell_call_is_the_production_trees():
    params = settings.load_params("session")
    assert json.loads(IDENTITY.read_text()) == digests(params)


# --- the clock set ---------------------------------------------------------------------------

P = settings.load_params("session")
CLOCK = replace(P, hold_market_h=4.0, hold_dump_h=24.0)
BE = break_even_ask(1_000)


def held(age_h, market="flat", params=CLOCK, **kw):
    return verdict.held_call(
        qty=100, unit_cost=1_000, now=NOW, buckets=MARKETS[market], stale=False, exempt=False,
        held_since=None if age_h is None else NOW - round(age_h * H), params=params,
        quoted_ask=kw.pop("quoted_ask", 1_200), **kw,
    )  # fmt: skip


def test_held_units_past_four_hours_list_at_the_15_min_price_not_the_planned_ask():
    assert (held(3).price, held(3).basis) == (1_199, "planned")  # 1,200 nets as 1,199
    c = held(5)
    assert (c.verdict, c.price, c.basis) == ("list", 1_049, "market")  # 1,050 nets as 1,049
    assert any("past 4 h" in r for r in c.reasons)
    assert held(5, params=P).price == 1_199  # off: as before
    assert held(None).price == 1_199  # age unknown: as before
    # No 15-min price: today's rule, the planned ask.
    assert held(5, market="one").price == 1_199


def test_under_break_even_the_four_hour_step_holds_and_the_day_step_cuts():
    four = held(5, market="down")
    assert (four.verdict, four.price) == ("hold", BE)
    day = held(25, market="down")
    assert (day.verdict, day.action, day.price, day.basis) == ("cut", "list", 989, "market")
    assert day.total_gp == (net_proceeds(989) - 1_000) * 100 < 0
    assert day.note == "held over 24 h"
    # Off, the planned ask still counts and lists above break-even.
    assert (held(25, market="down", params=P).verdict, held(25, market="down", params=P).price) == (
        "list",
        1_199,
    )
    assert held(25, market="down", params=P, quoted_ask=None).verdict == "hold"
    assert held(25, market="down", params=replace(CLOCK, hold_dump_h=0.0)).verdict == "hold"


def sell(age_h, price=1_300, market="flat", params=CLOCK, **kw):
    base = dict(
        side="sell", state="SELLING", price=price, qty=100, filled=0, spent=0,
        placed_at=NOW - 600, last_fill_at=None, now=NOW, buckets=MARKETS[market], latest=None,
        stale=False, unit_cost=1_000, exempt=False, params=params,
        held_since=None if age_h is None else NOW - round(age_h * H),
    )  # fmt: skip
    return verdict.slot_call(**(base | kw))


def test_a_resting_sell_past_four_hours_is_lowered_to_the_15_min_price_without_patience():
    assert sell(3).verdict == "hold"  # patience: placed 10 min ago
    c = sell(5)
    assert (c.verdict, c.action, c.price, c.qty) == ("behind", "reprice", 1_049, 100)
    assert sell(5, params=P).verdict == "hold"
    assert sell(5, market="up").price == 1_119
    # Already at or under the 15-min price, or filling: the usual call.
    for kw in ({"price": 1_049}, {"price": 1_000}, {"filled": 10, "last_fill_at": NOW - 300}):
        assert sell(5, **kw) == sell(5, params=P, **kw), kw
    assert sell(None) == sell(None, params=P)
    assert sell(5, market="one") == sell(5, market="one", params=P)


def test_under_break_even_a_resting_sell_goes_to_break_even_then_after_a_day_under_it():
    four = sell(5, market="down")
    assert (four.verdict, four.price) == ("behind", BE)
    assert sell(5, price=BE, market="down") == sell(5, price=BE, market="down", params=P)
    day = sell(25, market="down")
    assert (day.verdict, day.action, day.price, day.note) == (
        "cut",
        "reprice",
        989,
        "held over 24 h",
    )
    assert day.total_gp == (net_proceeds(989) - 1_000) * 100


def test_a_sell_buyers_are_paying_or_of_unknown_cost_keeps_its_usual_call():
    # Instant-buys at 1,120 in the last 15 min reach an ask of 1,120: At market, kept, even though
    # the 15-min price is 1,119 and the units are a day old.
    assert sell(25, price=1_120, market="up").verdict == "at_market"
    assert sell(25, price=1_120, market="up") == sell(25, price=1_120, market="up", params=P)
    assert sell(25, unit_cost=None) == sell(25, unit_cost=None, params=P)


def test_the_steps_start_at_their_hours_exactly():
    assert P.hold_market_h == P.hold_dump_h == P.hold_no_rebuy_h == 0.0
    assert verdict.hold_step(CLOCK, NOW - 4 * H + 1, NOW) is None
    assert verdict.hold_step(CLOCK, NOW - 4 * H, NOW) == "market"
    assert verdict.hold_step(CLOCK, NOW - 24 * H + 1, NOW) == "market"
    assert verdict.hold_step(CLOCK, NOW - 24 * H, NOW) == "dump"
    assert verdict.hold_step(CLOCK, None, NOW) is None
    # The day step alone, or set shorter than the first, wins from its own hour.
    assert verdict.hold_step(replace(P, hold_dump_h=24.0), NOW - 5 * H, NOW) is None
    assert (
        verdict.hold_step(replace(P, hold_market_h=4.0, hold_dump_h=2.0), NOW - 3 * H, NOW)
        == "dump"
    )
    assert verdict.hold_step(P, NOW - 50 * H, NOW) is None


def test_carried_stock_keeps_its_item_out_of_buy_now_only_with_its_own_flag(monkeypatch):
    from ge_advisor import bridge_views, ge_bridge, screener

    rows = [{"item_id": 11, "bought_ts": NOW - 5 * H}, {"item_id": 12, "bought_ts": NOW - H},
            {"item_id": 13, "bought_ts": None}]  # fmt: skip
    monkeypatch.setattr(ge_bridge, "load", lambda conn, now: {"fresh": True, "ge_loaded": False})
    monkeypatch.setattr(bridge_views, "holdings", lambda conn, ge, now: {"rows": rows})
    assert screener.held_item_ids(None, NOW) == frozenset()
    assert screener.held_item_ids(None, NOW, 4.0) == frozenset({11})
    assert screener.held_item_ids(None, NOW, 5.0) == frozenset({11})  # bought exactly 5 h ago
    assert P.hold_no_rebuy_h == 0.0


if __name__ == "__main__" and sys.argv[1:] == ["--write"]:
    IDENTITY.parent.mkdir(parents=True, exist_ok=True)
    IDENTITY.write_text(
        json.dumps(digests(settings.load_params("session")), indent=1, sort_keys=True) + "\n"
    )
