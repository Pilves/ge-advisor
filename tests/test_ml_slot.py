"""Buy now chosen by Codex's published ranker (DECISIONS 185, amending 182 and 183): the warm ranker
reproduced in the app, the published model read at runtime, every free slot planned as the scorer's
ml_hooks.ranked_offers plans it, next-up rows chosen the same way, and the single ML slot's record
kept as history."""

import hashlib
import json
import logging
import math
import os
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_end_of_session import NOW, save, setup  # noqa: F401 (setup: a fixture)
from test_event_ledger import link, shown
from test_ge_events import ITEM, T0, batch, partial_buy_cancelled, quick_sale
from test_ge_events import conn as events_conn  # noqa: F401 (a fixture)

from ge_advisor import (
    bid_test,
    db,
    event_ledger,
    ge_events,
    ml_live,
    offer_ledger,
    screener,
    settings,
)
from ge_advisor.config import Config
from ge_advisor.engine import max_order, ml_slot
from ge_advisor.engine.model import Candidate, Context, Params
from ge_advisor.web import cockpit
from ge_advisor.web.app import create_app

FIXTURES = Path(__file__).parent / "fixtures" / "ml_slot"
MODEL = "warm-20261120-6b4032099fb7"


@pytest.fixture(autouse=True)
def _fresh_model_cache(monkeypatch):
    monkeypatch.setattr(ml_live, "_cache", None)
    monkeypatch.setattr(ml_live, "_reported", None)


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


def publish(folder: Path, *, model_id=MODEL, weights=None, **pointer):
    folder.mkdir(parents=True, exist_ok=True)
    data = (
        (FIXTURES / "weights.json").read_bytes()
        if weights is None
        else json.dumps(weights).encode()
    )
    (folder / "weights.json").write_bytes(data)
    body = {
        "schema": ml_slot.SCHEMA,
        "model_id": model_id,
        "file": "weights.json",
        "sha256": hashlib.sha256(data).hexdigest(),
        "published_utc": "2026-11-20T10:10:24Z",
        "evidence": "test",
    } | pointer
    (folder / ml_live.POINTER).write_text(json.dumps(body))
    return folder


def config(folder):
    return Config(ml_live_dir=folder)


def test_the_published_model_is_read_once_and_a_new_pointer_takes_over(tmp_path, monkeypatch):
    folder = publish(tmp_path / "live")
    first = ml_live.current(config(folder))
    assert first.model_id == MODEL and first.ranker == sealed()
    reads = []
    real = ml_live._read
    monkeypatch.setattr(ml_live, "_read", lambda f: reads.append(f) or real(f))
    assert ml_live.current(config(folder)) is first and reads == []
    publish(folder, model_id="next", weights=splitter())
    stamp = os.stat(folder / ml_live.POINTER)
    os.utime(folder / ml_live.POINTER, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 10**9))
    second = ml_live.current(config(folder))
    assert second.model_id == "next" and len(reads) == 1


def test_off_unset_and_nothing_valid_published_means_no_model(tmp_path, caplog):
    assert ml_live.current(Config()) is None
    caplog.set_level(logging.INFO, logger="ge_advisor.ml_live")
    cases = {
        "missing": lambda f: None,
        "empty": lambda f: f.mkdir(),
        "not json": lambda f: (f.mkdir(), (f / ml_live.POINTER).write_text("{")),
        "schema": lambda f: publish(f, schema="native-warm-eleven-v2"),
        "digest": lambda f: publish(f, sha256="0" * 64),
        "path": lambda f: publish(f, file="../weights.json"),
        "no id": lambda f: publish(f, model_id=""),
        "weights": lambda f: publish(f, weights={"base": 1.0, "trees": []}),
        "missing weights": lambda f: (publish(f), (f / "weights.json").unlink()),
    }
    for name, make in cases.items():
        folder = tmp_path / name.replace(" ", "-")
        make(folder)
        caplog.clear()
        for _ in range(3):
            assert ml_live.current(config(folder)) is None, name
        assert len([r for r in caplog.records if "ML slot off" in r.message]) == 1, name


# --- the cockpit -----------------------------------------------------------------------------


@pytest.fixture
def engine(setup, monkeypatch, tmp_path):  # noqa: F811 (the imported fixture)
    cfg, _ = setup

    def run_screen(conn, now, cfg_, params, ctx, mode="session", **kw):
        return screen(ctx, params), {"newest_ts": NOW - 400, "free_slots": ctx.slots}

    monkeypatch.setattr(screener, "run_screen", run_screen)
    folder = publish(tmp_path / "live", weights=splitter())
    return cfg, replace(cfg, ml_live_dir=folder)


def buy_section(cfg):
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        return client.get("/flip/section/buy").text


def test_off_or_without_a_valid_model_buy_now_is_exactly_as_before(engine, tmp_path):
    off, on = engine
    save(off, {0: ("BUYING", 1001, 5_000, 100, 0, 0)}, cash=7_000_000)
    before = buy_section(off)
    assert before.count('<tbody id="plan-') == 7
    for broken in ("empty", "schema"):
        folder = tmp_path / broken
        folder.mkdir() if broken == "empty" else publish(folder, schema="other")
        assert buy_section(replace(on, ml_live_dir=folder)) == before
    with closing(db.account_connection(off)) as conn:
        assert conn.execute("SELECT count(*) FROM settings WHERE key LIKE 'ml%'").fetchone()[0] == 0


def test_buy_now_is_the_models_plan_and_ideas_keep_one_slot_sizing(engine):
    off, on = engine
    save(on, {0: ("BUYING", 1001, 5_000, 100, 0, 0)}, cash=7_000_000)
    with closing(db.account_connection(on)) as conn:
        conn.execute("BEGIN")
        c = cockpit.Cockpit(conn, NOW, on, {})
        assert c.budget["slots"] == 7
        assert sorted(r.item_id for r in c.plan_rows) == [2001, 2002, 2006, 2007, 2009, 2010, 2011]
        assert all(r.qty == 1_000_000 // r.bid for r in c.plan_rows)
        ideas = {i.item_id: i for i in c.ideas}
        # 2003..2005 were the engine's own picks; More ideas shows them as screened for one slot.
        assert {2003, 2004, 2005, 2008, 2012} <= set(ideas)
        assert all(
            ideas[i].qty == 1_000_000 // ideas[i].bid and not ideas[i].selected for i in ideas
        )
        assert all(f["in_plan"] == (f["item_id"] in {r.item_id for r in c.plan_rows})
                   for f in c.volume_flips)  # fmt: skip
    body = buy_section(on)
    assert body.count('<tbody id="plan-') == 7 and "ml-slot" not in body
    assert "7 offers</b> for 7 slots" in body
    with closing(db.account_connection(on)) as conn:
        stamped = conn.execute(
            "SELECT count(*) FROM screener_recommendations WHERE ml_model IS NOT NULL"
        ).fetchone()[0]
        recorded = {
            r[0]
            for r in conn.execute(
                "SELECT item_id FROM screener_recommendations WHERE record_only IS NULL"
            )
        }
        all_from = conn.execute(
            "SELECT value_json FROM settings WHERE key = ?", (ml_live.ALL_KEY,)
        ).fetchone()
    assert stamped == 0 and recorded == {2001, 2002, 2006, 2007, 2009, 2010, 2011}
    assert json.loads(all_from[0]) == NOW
    # The same rows from the engine alone: the first seven, as before.
    with closing(db.account_connection(off)) as conn:
        conn.execute("BEGIN")
        assert [r.item_id for r in cockpit.Cockpit(conn, NOW, off, {}).plan_rows] == list(
            range(2001, 2008)
        )


def test_with_every_slot_taken_the_next_up_rows_are_the_models(engine):
    off, on = engine
    save(on, {i: ("BUYING", 1001 + i, 5_000, 100, 0, 0) for i in range(8)}, cash=7_000_000)
    with closing(db.account_connection(on)) as conn:
        conn.execute("BEGIN")
        c = cockpit.Cockpit(conn, NOW, on, {})
        assert c.next_up is not None and not c.plan_rows
        assert [r.item_id for r in c.next_up_rows] == [2006, 2007, 2001]
        screened = {r.item_id: r for r in c.candidates}
        assert all((r.bid, r.qty) == (screened[r.item_id].bid, screened[r.item_id].qty)
                   for r in c.next_up_rows)  # fmt: skip
        d = cockpit.Cockpit(conn, NOW, off, {})
        assert [r.item_id for r in d.next_up_rows] == [2001, 2002, 2003]


@pytest.mark.parametrize(
    ("slots", "rows"),
    [({0: ("BUYING", 1001, 5_000, 100, 0, 0)}, "plan"),
     ({i: ("BUYING", 1001 + i, 5_000, 100, 0, 0) for i in range(8)}, "next_up")],
)  # fmt: skip
def test_with_the_bid_life_set_the_ranker_is_not_consulted(engine, monkeypatch, slots, rows):
    # Its inputs (E_buy and the rest) were fitted on the half-session buy window (r68 P1).
    _, on = engine
    real = settings.load_params
    life = replace(real("session"), bid_life_min=10.0)
    monkeypatch.setattr(
        settings, "load_params", lambda mode="session": life if mode == "session" else real(mode)
    )
    monkeypatch.setattr(ml_live, "current", lambda cfg: pytest.fail("the ranker was consulted"))
    save(on, slots, cash=7_000_000)
    with closing(db.account_connection(on)) as conn:
        conn.execute("BEGIN")
        c = cockpit.Cockpit(conn, NOW, on, {})
        assert c.params.bid_life_min == 10.0 and c.model is None
        # The engine's own order, as with the setting unset.
        if rows == "plan":
            assert [r.item_id for r in c.plan_rows] == list(range(2001, 2008))
        else:
            assert [r.item_id for r in c.next_up_rows] == [2001, 2002, 2003]


def test_a_what_if_plan_is_the_models_too(engine):
    _, on = engine
    save(on, {}, cash=7_000_000)
    with closing(db.account_connection(on)) as conn:
        conn.execute("BEGIN")
        c = cockpit.Cockpit(conn, NOW, on, {"budget": "3000000", "slots": "3"})
        # Pool 2001..2007: 2006 and 2007 score, then the engine's first.
        assert sorted(r.item_id for r in c.plan_rows) == [2001, 2006, 2007]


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


def test_the_record_compares_ml_buys_with_the_engines(events_conn):  # noqa: F811
    conn = events_conn
    placed = T0 // 1000
    with conn:
        conn.execute(
            "INSERT INTO settings (key, value_json) VALUES (?, ?)",
            (ml_live.STARTED_KEY, json.dumps(placed - 600)),
        )
    recommend(conn, 1, placed - 120, ml_model=MODEL)
    # The ML buy: 40 bought for 39,040, cleared, then all 40 sold at 1,100 (slot 4).
    events = partial_buy_cancelled() + quick_sale(100)
    # Later an engine row of the same item, and a buy from it that is still held.
    recommend(conn, 2, placed + 1_000)
    events += partial_buy_cancelled(s=1_100, slot=5, qty=10, gp=9_760)
    ge_events.save(conn, batch(events), placed + 2_000)
    linked = conn.execute(
        "SELECT offer_id, rec_id, ml_model, bid_test FROM event_offer_links ORDER BY offer_id"
    ).fetchall()
    assert [tuple(r) for r in linked] == [(1, 1, MODEL, None), (9, 2, None, 1)]
    now = placed + 3_600
    rec = ml_live.record(conn, now)
    profit = 40 * 1_100 - 40 * 22 - 39_040
    (ml,) = rec["models"]
    assert ml == {
        "model_id": MODEL, "offers": 1, "completed": 1, "profit_gp": profit, "held": 0,
        "slot_s": 25 + 4, "gp_per_slot_hour": round(profit * 3600 / 29),
    }  # fmt: skip
    engine = rec["engine"]
    assert (engine["offers"], engine["completed"], engine["profit_gp"], engine["held"]) == (
        1, 0, 0, 10
    )  # fmt: skip
    assert engine["slot_s"] == 25 and engine["gp_per_slot_hour"] == 0
    # The ML buy is not in the bid placement test's count.
    assert sum(bid_test.counts(conn).values()) == 1
    # Once the model chose every slot (DECISIONS 185) the engine row stops: its later buys carry
    # no ML stamp, so they would count as the engine's.
    with conn:
        ml_live.mark_all_started(conn, placed + 1_000)
    rec = ml_live.record(conn, now)
    assert rec["until"] == placed + 1_000 and rec["models"] == [ml]
    assert rec["engine"]["offers"] == 0


def test_calibration_keeps_the_ml_slot_record_as_history(engine):
    off, on = engine
    save(on, {}, cash=7_000_000)
    with TestClient(create_app(off, run_ingest=False, clock=lambda: NOW)) as client:
        assert 'id="ml-slot"' not in client.get("/calibration").text
    with closing(db.account_connection(on)) as conn, conn:
        conn.execute(
            "INSERT INTO settings (key, value_json) VALUES (?, ?)",
            (ml_live.STARTED_KEY, json.dumps(NOW - 86_400)),
        )
    with TestClient(create_app(on, run_ingest=False, clock=lambda: NOW)) as client:
        client.get("/flip/section/buy")  # records the model's plan: the ML slot's record ends
        page = client.get("/calibration").text
    assert 'id="ml-slot-h">ML slot<' in page and ">Engine<" in page
    assert "while one slot was the model's" in page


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


def test_weights_written_after_the_pointer_are_picked_up(tmp_path):
    folder = publish(tmp_path / "live")
    good = (folder / "weights.json").read_bytes()
    (folder / "weights.json").write_bytes(b"{}")  # the pointer is ahead of its weights
    assert ml_live.current(config(folder)) is None
    (folder / "weights.json").write_bytes(good)
    assert ml_live.current(config(folder)).model_id == MODEL
    (folder / "weights.json").unlink()
    assert ml_live.current(config(folder)) is None
