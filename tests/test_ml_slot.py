"""Buy now chosen by Codex's published ranker (DECISIONS 185, amending 182 and 183): the warm ranker
reproduced in the app, the published model read at runtime, every free slot planned as the scorer's
ml_hooks.ranked_offers plans it, next-up rows chosen the same way, and the single ML slot's record
kept as history."""

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
from test_end_of_session import NOW, save  # noqa: F401 (setup: a fixture)
from test_event_ledger import link, shown
from test_ge_events import ITEM, T0
from test_ge_events import conn as events_conn  # noqa: F401 (a fixture)

from ge_advisor import event_ledger, offer_ledger
from ge_advisor.config import Config
from ge_advisor.engine import max_order, ml_slot
from ge_advisor.engine.model import Candidate, Context, Params

FIXTURES = Path(__file__).parent / "fixtures" / "ml_slot"
MODEL = "warm-20261120-6b4032099fb7"


def sealed() -> ml_slot.Ranker:
    return ml_slot.ranker(json.loads((FIXTURES / "weights.json").read_text()))


# --- the ranker, against Codex's own scores --------------------------------------------------


def test_scores_equal_codex_scorer_on_real_tickets():
    """expected.json: the scorer's account.ticket of real one-slot engine offers on the
    2026-11-20 backup and ml.ranker_refit.load_ranker("sealed").score of each (r55)."""
    expected = json.loads((FIXTURES / "expected.json").read_text())
    weights = (FIXTURES / "weights.json").read_bytes()
    assert hashlib.sha256(weights).hexdigest() == expected["weights_sha256"]
    model = sealed()
    assert len(expected["tickets"]) >= 30
    scores = [ml_slot.score(model, t) for t in expected["tickets"]]
    assert scores == expected["scores"]  # exactly, not approximately
    assert all(s is not None and s > 0 for s in scores)


def ticket(**changes):
    expected = json.loads((FIXTURES / "expected.json").read_text())
    return expected["tickets"][0] | changes


@pytest.mark.parametrize(
    "change",
    [
        {"qty": 0},
        {"qty": -5},
        {"bid": 0},
        {"vol_ratio": None},
        {"rank_ep": math.nan},
        {"touch_rate_buy": math.inf},
        {"margin_fraction": "0.1"},
    ],
)
def test_missing_or_invalid_inputs_abstain(change):
    assert ml_slot.score(sealed(), ticket(**change)) is None
    t = ticket()
    del t["e_sell_rank"]
    assert ml_slot.score(sealed(), t) is None


def test_a_negative_unit_profit_or_rank_counts_as_zero_like_codex():
    model = sealed()
    assert ml_slot.score(model, ticket(unit_profit=-3)) == ml_slot.score(
        model, ticket(unit_profit=0)
    )
    assert ml_slot.score(model, ticket(rank_ep=-1.0)) == ml_slot.score(model, ticket(rank_ep=0))


def leaf_trees(first=None):
    trees = [[[0.0]] for _ in range(ml_slot.TREES)]
    if first is not None:
        trees[0] = first
    return trees


@pytest.mark.parametrize(
    "weights",
    [
        None,
        [],
        {"base": 1.0},
        {"base": math.inf, "trees": leaf_trees()},
        {"base": True, "trees": leaf_trees()},
        {"base": 1.0, "trees": leaf_trees()[:39]},
        {"base": 1.0, "trees": leaf_trees([[10, 0.5, 1, 2], [1.0], [2.0]])},  # no 11th feature
        {"base": 1.0, "trees": leaf_trees([[0, 0.5, 0, 2], [1.0], [2.0]])},  # loops on itself
        {"base": 1.0, "trees": leaf_trees([[0, 0.5, 1, 3], [1.0], [2.0]])},  # outside the tree
        {"base": 1.0, "trees": leaf_trees([[0, "0.5", 1, 2], [1.0], [2.0]])},
        {"base": 1.0, "trees": leaf_trees([[]])},
        {"base": 1.0, "trees": leaf_trees([[1.0, 2.0]])},
    ],
)
def test_damaged_weights_are_no_ranker(weights):
    assert ml_slot.ranker(weights) is None


def test_the_ticket_carries_the_scorers_fields():
    c = Candidate(
        7, "Seven", True, (), (), bid=100, ask=120, unit_profit=17, qty=50, ep=40.0,
        numbers={"rank_ep": 33.5, "E_buy_rank": 1.5, "E_sell_rank": 2.5, "buy_limit": 100,
                 "limit_remaining": 90, "expected_sold_units": 4, "E_buy": 10.0, "E_sell": 11.0,
                 "touch_rate_buy": 6.0, "touch_rate_sell": 7.0, "vol_ratio": 1.2,
                 "margin_fraction": 0.17},
        buy_limit_group=None,
    )  # fmt: skip
    assert ml_slot.ticket(c, 99) == {
        "ts": 99, "item_id": 7, "bid": 100, "ask": 120, "qty": 50, "buy_limit_group": None,
        "family": ("item", 7), "rank_ep": 33.5, "unit_profit": 17, "e_buy_rank": 1.5,
        "e_sell_rank": 2.5, "buy_limit": 100, "limit_remaining": 90, "expected_sold_units": 4,
        "e_buy": 10.0, "e_sell": 11.0, "touch_rate_buy": 6.0, "touch_rate_sell": 7.0,
        "vol_ratio": 1.2, "margin_fraction": 0.17,
    }  # fmt: skip


# --- the plan --------------------------------------------------------------------------------

# Items 2001..2012 in the engine's order; a bid of 2,000 or more scores +500/h, less -1000/h.
BIDS = {2001 + k: b for k, b in enumerate([1_000] * 4 + [1_500, 2_500, 2_600, 1_200] + [3_000] * 4)}
THRESHOLD = math.log1p(1_999)


def splitter():
    return {"base": 0.0, "trees": leaf_trees([[0, THRESHOLD, 1, 2], [-1000.0], [500.0]])}


def candidate(item_id, bid, k, cash):
    qty = cash // bid
    return Candidate(
        item_id, f"Pick {item_id}", True, (), (), bid=bid, ask=bid + 200, unit_profit=176,
        qty=qty, capital_tied=bid * qty, ep=1_000.0 - k,
        numbers={"rank_ep": 1_000.0 - k, "limit_remaining": 10**9, "buy_limit": 10**9,
                 "E_buy": 1e9, "E_sell": 1e9, "E_buy_rank": 5e3, "E_sell_rank": 5e3,
                 "touch_rate_buy": 1e6, "touch_rate_sell": 1e6, "vol_ratio": 1.0,
                 "margin_fraction": 176 / bid, "capture": 0.1, "q_slot": qty},
    )  # fmt: skip


def screen(ctx, params=None):
    params = params or Params()
    cash = max_order.slot_cash(params, ctx)
    cands = [candidate(i, b, k, cash) for k, (i, b) in enumerate(BIDS.items())]
    return max_order.plan(cands, params, ctx, max_order.plan_slots(params, ctx))[0]


def from_json(d):
    return Candidate(**d | {"reasons": tuple(d["reasons"]), "flags": tuple(d["flags"])})


def test_the_plan_is_the_scorers_ranked_offers_on_real_screens():
    """plans.json: research/engine_lab/ml_hooks.ranked_offers (scorer v1) with Codex's sealed ranker
    on 16 real screens of the 2026-11-20 15:53Z backup (4 clocks x 4 budgets), and each screen's
    pool, max_order.top_offers(ranked, n + 4) (r55 make_plans_fixture.py)."""
    data = json.loads((FIXTURES / "plans.json").read_text())
    params = Params(**data["params"])
    assert params.rank_hold_floor_h == 0.5  # V1's ranking, as live
    assert len(data["screens"]) == 16
    for sc in data["screens"]:
        pool = [from_json(d) for d in sc["pool"]]
        planned, meta = ml_slot.plan(sealed(), pool, params, sc["cash"], sc["slots"], sc["now"])
        got = [ml_slot.ticket(c, sc["now"]) for c in planned if c.selected]
        got = [t | {"family": list(t["family"])} for t in got]
        assert got == sc["expected"]  # items, prices, quantities and the rest, exactly
        assert meta["plan_capital"] <= sc["cash"]


def test_every_free_slot_takes_the_best_scores_in_the_pool():
    ctx = Context(now=NOW, bankroll=7_000_000, liquid=7_000_000, slots=7)
    ranked = screen(ctx)
    planned, meta = ml_slot.plan(ml_slot.ranker(splitter()), ranked, Params(), 7_000_000, 7, NOW)
    chosen = [c for c in planned if c.selected]
    # Pool: the first 7 + 4 families, 2001..2011. Scoring +500: 2006, 2007, 2009, 2010, 2011; the
    # rest score below zero, which counts 0, so the engine's order fills the last two slots.
    assert sorted(c.item_id for c in chosen) == [2001, 2002, 2006, 2007, 2009, 2010, 2011]
    assert all(c.qty == 1_000_000 // c.bid for c in chosen)  # one slot's share each
    assert meta["plan_capital"] <= 7_000_000
    # A model that abstains everywhere leaves the engine's own first seven.
    nothing = ml_slot.ranker({"base": math.nan, "trees": splitter()["trees"]})
    assert nothing is None
    zero = ml_slot.ranker({"base": -2_000.0, "trees": splitter()["trees"]})
    planned, _ = ml_slot.plan(zero, ranked, Params(), 7_000_000, 7, NOW)
    assert sorted(c.item_id for c in planned if c.selected) == list(range(2001, 2008))


def test_next_up_rows_are_the_models_best_of_the_next_up_pool():
    ctx = Context(now=NOW, bankroll=4_000_000, liquid=4_000_000, slots=0)
    ranked = screen(ctx)  # every offer sized as one slot of the next-up budget, none planned
    rows, scores = ml_slot.next_up(ml_slot.ranker(splitter()), ranked, 3, NOW)
    assert [c.item_id for c in rows] == [2006, 2007, 2001]  # pool 2001..2007
    assert all(any(c is r for r in ranked) for c in rows)  # exactly as screened
    assert sorted(scores) == list(range(2001, 2008))  # every pool item's own score
    zero = ml_slot.ranker({"base": -2_000.0, "trees": splitter()["trees"]})
    assert ml_slot.next_up(zero, ranked, 3, NOW)[0] == max_order.top_offers(ranked, 3)


# --- the published model ---------------------------------------------------------------------


def config(folder):
    return Config(ml_live_dir=folder)


# --- the cockpit -----------------------------------------------------------------------------


# --- recording and linking -------------------------------------------------------------------


def test_an_ml_card_is_another_recommendation_than_the_same_quote(events_conn):  # noqa: F811
    ctx = Context(now=NOW, bankroll=4_000_000, liquid=4_000_000, slots=4)
    engine_row = screen(ctx)[0]
    ml_row = replace(engine_row, numbers={**engine_row.numbers, "ml_model": MODEL})
    offer_ledger.persist_recommendations(events_conn, [engine_row], now=NOW, mode="session",
                                         window_end_ts=None)  # fmt: skip
    plain = events_conn.execute("SELECT fingerprint FROM screener_recommendations").fetchone()[0]
    identity = ["flip_now", engine_row.item_id, engine_row.bid, engine_row.ask, engine_row.qty,
                None, 0.1]  # fmt: skip
    assert plain == hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()
    offer_ledger.persist_recommendations(events_conn, [ml_row], now=NOW, mode="session",
                                         window_end_ts=None)  # fmt: skip
    rows = events_conn.execute(
        "SELECT fingerprint, ml_model FROM screener_recommendations ORDER BY rec_id"
    ).fetchall()
    assert [r[1] for r in rows] == [None, MODEL] and rows[0][0] == plain != rows[1][0]


def test_a_buy_at_the_ml_cards_price_links_to_it_and_never_counts_in_the_bid_test():
    ml = shown(-60, rec_id=2, ml_model=MODEL)
    armed = shown(-30, rec_id=3, bid_arm="plus1", bid_ref=999.4, ml_model=None)
    got = link(1_000, [armed, ml])
    assert (got["rec_id"], got["ml_model"]) == (2, MODEL)
    assert (got["bid_arm"], got["bid_ref"], got["bid_test"]) == (None, None, None)
    # An ML card off screen long before the engine's row explains nothing.
    old = shown(-1_200, rec_id=2, ml_model=MODEL)
    got = link(1_000, [armed, old])
    assert (got["rec_id"], got["ml_model"], got["bid_test"]) == (3, None, 1)
    # A buy at an exact engine price stays the engine's, even near an ML card's price.
    near = shown(-60, rec_id=2, bid=1_002, ml_model=MODEL)
    assert link(1_000, [armed, near])["rec_id"] == 3
    # Without ML rows the link is exactly as before.
    assert link(1_000, [shown(-60)]) == event_ledger.link_buy(
        ITEM, 1_000, T0 // 1000, [shown(-60)], T0 // 1000 - 3_600
    )


def recommend(conn, rec_id, shown_ts, *, ml_model=None, bid=976):
    with conn:
        conn.execute(
            "INSERT INTO screener_recommendations (rec_id, fingerprint, mode, item_id, "
            "rec_buy_price, rec_sell_price, rec_qty, liquidity_tier, created_ts, last_seen_ts, "
            "assumed_capture_rate, expected_sold_qty, bid_arm, bid_ref, ml_model) "
            "VALUES (?, ?, 'flip_now', ?, ?, 1100, 4334, 2, ?, ?, 0.05, 12.5, ?, ?, ?)",
            (rec_id, f"fp{rec_id}", ITEM, bid, shown_ts, shown_ts,
             None if ml_model else "plus1", None if ml_model else 975.4, ml_model),
        )  # fmt: skip
        conn.execute(
            "INSERT INTO recommendation_exposures (rec_id, shown_ts) VALUES (?, ?)",
            (rec_id, shown_ts),
        )


def test_compose_keeps_the_model_mounted_read_only_but_unset_in_both_services():
    # DECISIONS 197: the ranker is off; the mount stays so turning it back on is one line each.
    lines = (Path(__file__).parents[1] / "compose.yaml").read_text().splitlines()
    text = "\n".join(line for line in lines if not line.lstrip().startswith("#"))
    services = text.split("\n  ge-public:\n")
    assert len(services) == 2
    for service in services:
        assert "GE_ML_LIVE_DIR: /ml-live" not in service
        assert "${GE_ML_LIVE_HOST_DIR:-./ml-live}:/ml-live:ro" in service


def test_fixture_copy_is_the_published_sealed_weights():
    pointer = json.loads((FIXTURES / "current.json").read_text())
    data = (FIXTURES / pointer["file"]).read_bytes()
    assert pointer["schema"] == ml_slot.SCHEMA
    assert hashlib.sha256(data).hexdigest() == pointer["sha256"]
