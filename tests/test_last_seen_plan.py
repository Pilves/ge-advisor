"""Buy now while logged out or on a stale snapshot: the last seen slots and carried items are the
best truth (offers keep trading while logged out), so the plan leaves out what is in a slot or
carried, keeps the gp that sits in open offers out of the budget and plans only the slots shown
empty. A fresh snapshot plans exactly as before."""

from contextlib import closing
from dataclasses import replace

import pytest
from store_fixture import seed_connection

from ge_advisor import db, ge_bridge, screener
from ge_advisor.config import Config
from ge_advisor.engine.model import Params
from ge_advisor.web import trade_log

H0 = 1794906000  # 2026-11-17T09:00Z
T = H0 + 3 * 3600
NOW = T + 13
M5, H1 = 300, 3600
BOUGHT, CARRIED, FREE = 2, 4, 6  # in a buy slot, carried in the inventory, neither


@pytest.fixture(autouse=True)
def _empty_cache(monkeypatch):
    monkeypatch.setattr(screener, "_cached", None)
    monkeypatch.setattr(screener, "_hour_relative", None)


@pytest.fixture
def cfg(tmp_path):
    cfg = Config(db_path=tmp_path / "last-seen.db")
    with closing(seed_connection(cfg)) as c:
        db.migrate(c)
        db.upsert_items(
            c, [(i, f"Item {i}", True, 11000, None, None, 5) for i in (BOUGHT, CARRIED, FREE)], H0
        )
        rows = [(i, 1100.0, 500, 1000.0, 500) for i in (BOUGHT, CARRIED, FREE)]
        for ts in range(T - 6 * H1, T, M5):
            db.upsert_buckets(c, "5m", ts, rows)
            db.record_fetch(c, "5m", ts, ts + 400, 200, 1500)
        for ts in range(T - 14 * 86400, T, H1):
            db.upsert_buckets(c, "1h", ts, [(i, 1100.0, 6000, 1000.0, 6000) for i, *_ in rows])
            db.record_fetch(c, "1h", ts, ts + 400, 200, 3000)
    return cfg


def save(cfg, at, *, logged_in=True):
    slots = [
        dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for i in range(8)
    ]
    slots[0].update(state="BUYING", item_id=BOUGHT, price=1_000, qty=5_000, filled=0, spent=0)
    payload = dict(saved_at=at, logged_in=logged_in, bank_seen=at, bank_loaded=True,
                   inventory_loaded=True, ge_loaded=True, bank_cash=9_000_000,
                   inventory_cash=3_000_000, slots=slots,
                   inventory=[{"item_id": CARRIED, "qty": 4_000, "name": "Item 4"}])  # fmt: skip
    with closing(db.account_connection(cfg)) as c:
        ge_bridge.save(c, payload, at)


def plan(cfg, now):
    with closing(db.account_connection(cfg)) as c, c:
        c.execute("BEGIN")
        ctx, budget = trade_log.plan_context(c, now, cfg, frozenset(), Params())
        cands, _ = screener.run_screen(c, now, cfg, Params(), ctx)
        return budget, {x.item_id: x for x in cands}


def test_logged_out_the_plan_leaves_out_what_the_last_snapshot_holds(cfg):
    save(cfg, NOW - 5_000, logged_in=False)
    budget, cands = plan(cfg, NOW)
    # The carried coins only (the buy's 5M stays in its offer); the empty slots less one kept to
    # list the carried stock.
    assert (budget["source"], budget["amount"]) == ("last_seen", 3_000_000)
    assert (budget["slots"], budget["reserved_slots"]) == (6, 1)
    assert cands[BOUGHT].reasons == ("buy already active for this item",)
    assert cands[CARRIED].reasons == ("inventory already recorded or observed for this item",)
    assert cands[FREE].passed and cands[FREE].selected


def test_a_fresh_snapshot_plans_as_before(cfg):
    save(cfg, NOW - 30)
    budget, cands = plan(cfg, NOW)
    assert (budget["source"], budget["amount"]) == ("live", 3_000_000)
    assert (budget["slots"], budget["reserved_slots"]) == (6, 1)
    assert cands[BOUGHT].reasons == ("buy already active for this item",)
    # Unchanged on purpose: a fresh snapshot's carried stock was never excluded from Buy now.
    assert cands[CARRIED].passed and cands[FREE].passed


def test_exclusions_follow_the_last_seen_slots_and_carried_items(cfg):
    save(cfg, NOW - 5_000, logged_in=False)
    with closing(db.account_connection(cfg)) as c:
        assert screener.active_buy_items(c, NOW) == frozenset({BOUGHT})
        assert screener.held_item_ids(c, NOW) == frozenset({CARRIED})
        assert screener.free_slots(c, Params(), NOW) == 7
        # Overnight plans from the same last seen slots, with the bank coins it may use.
        _, night = trade_log.plan_context(
            c, NOW, cfg, frozenset(), replace(Params(), horizon_h=8.0), mode="overnight"
        )
        assert (night["amount"], night["slots"]) == (12_000_000, 6)
