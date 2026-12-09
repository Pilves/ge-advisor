"""Documented Prayer-dose capacity and exposure, without inferring other potion families."""

from dataclasses import replace

import pytest

from ge_advisor import db, ge_bridge, reference_data, screener
from ge_advisor.config import Config
from ge_advisor.engine import overnight_rule, score
from ge_advisor.engine.model import OVERNIGHT_DEFAULTS, Context, Params

NOW = 1794906013
HOUR = 3600
MEMBERS = frozenset({139, 141, 143, 2434})
OTHER = 3008  # Energy potion(4): a similar name is not evidence of shared membership.
CFG = Config(db_path="unused")
CTX = Context(NOW, 1_000_000, 1_000_000)


@pytest.fixture
def conn(monkeypatch):
    monkeypatch.setattr(screener, "_cached", None)
    c = db.connect(":memory:")
    db.migrate(c)
    db.upsert_items(
        c,
        [
            (item, f"Prayer potion({dose})", True, 2000, None, None, 1)
            for item, dose in ((139, 3), (141, 2), (143, 1), (2434, 4))
        ]
        + [(OTHER, "Energy potion(4)", True, 2000, None, None, 1)],
        updated_at=NOW,
    )
    # Only one sibling needs market rows; validation still checks all four catalog entries.
    for ts in range(NOW - NOW % 300 - HOUR, NOW - NOW % 300, 300):
        db.upsert_buckets(c, "5m", ts, [(143, 1100, 500, 1000, 500)])
        db.record_fetch(c, "5m", ts, ts + 300, 200, 1500)
    yield c
    c.close()


def bridge(state="BUYING", filled=10, seen=True):
    slots = [
        dict(slot=n, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for n in range(8)
    ]
    slots[0].update(
        state=state,
        item_id=2434,
        price=1000,
        qty=100,
        filled=filled,
        spent=filled * 1000,
        seen=seen,
    )
    return dict(
        saved_at=NOW,
        logged_in=True,
        bank_seen=NOW,
        bank_loaded=True,
        inventory_loaded=True,
        ge_loaded=True,
        bank_cash=1000,
        inventory_cash=1000,
        slots=slots,
    )


def test_reference_membership_is_explicit_and_has_provenance():
    groups = reference_data.load_buy_limit_groups()
    assert len(groups) == 1
    group = groups[0]
    assert group.group_id == 139 and frozenset(group.item_ids) == MEMBERS
    assert group.name == "Prayer potions (1–4 doses)"
    assert group.source == "https://oldschool.runescape.wiki/w/Grand_Exchange/Buying_limits"
    assert group.verified_at == "2026-11-17"
    assert group.group_id in group.item_ids
    assert len(set(group.item_ids)) == len(group.item_ids)
    all_members = [item_id for group in groups for item_id in group.item_ids]
    assert len(all_members) == len(set(all_members))
    assert OTHER not in group.item_ids


def test_sold_dose_still_consumes_sibling_buy_capacity(conn):
    bought = bridge("BOUGHT", filled=2000) | {"saved_at": NOW - 90, "bank_seen": NOW - 90}
    bought["slots"][0]["qty"] = 2000
    ge_bridge.save(conn, bought, NOW - 90)
    sold = bridge("SOLD", filled=2000) | {"saved_at": NOW - 70, "bank_seen": NOW - 70}
    sold["slots"][0]["qty"] = 2000
    ge_bridge.save(conn, sold, NOW - 70)
    empty = bridge("EMPTY") | {"saved_at": NOW - 60, "bank_seen": NOW - 60}
    ge_bridge.save(conn, empty, NOW - 60)
    assert screener.held_item_ids(conn, NOW) == frozenset()
    usage = screener.load_limit_used(conn, NOW)
    items, _ = screener.load_stage1(conn, NOW, CFG, Params(), usage)
    sibling = items[0]
    assert sibling.item_id == 143 and sibling.buy_limit_group == 139
    assert sibling.buy_limit - sibling.limit_used == 0


@pytest.mark.parametrize("missing", ["absent", "unknown", "conflict", "zero"])
def test_all_member_limits_required_and_unknown_session_fallback_is_disabled(conn, missing):
    with conn:
        if missing == "absent":
            conn.execute("DELETE FROM items WHERE item_id = 2434")
        else:
            value = {"unknown": None, "conflict": 3000, "zero": 0}[missing]
            conn.execute("UPDATE items SET buy_limit = ? WHERE item_id = 2434", (value,))
    items, _ = screener.load_stage1(conn, NOW, CFG, Params())
    item = items[0]
    assert item.buy_limit_group == 139 and item.buy_limit is None
    result = score.evaluate(item, Params(), CTX)
    assert not result.passed
    assert result.reasons == ("shared buy limit unavailable or inconsistent",)
    assert result.numbers["shared_limit"] is None
    assert not score.prefilter(item, Params())
    night = overnight_rule.evaluate(item, OVERNIGHT_DEFAULTS, CTX)
    assert night.reasons == ("buy limit unknown; cannot size an overnight slot",)


def test_current_common_cap_is_used_without_hardcoding(conn):
    with conn:
        conn.execute("UPDATE items SET buy_limit = 1250 WHERE item_id != ?", (OTHER,))
    item = screener.load_stage1(conn, NOW, CFG, Params())[0][0]
    assert item.buy_limit == 1250 and item.buy_limit_group == 139


def test_fresh_observed_buys_block_family_and_positive_purchases_survive_staleness(conn):
    data = bridge()
    data["slots"][1].update(data["slots"][0] | {"slot": 1, "item_id": 143})
    ge_bridge.save(conn, data, NOW)
    assert screener.load_limit_used(conn, NOW) == dict.fromkeys(MEMBERS, 2000)
    assert screener.active_buy_items(conn, NOW) == MEMBERS
    # The two observed purchases remain reserved after the current snapshot goes stale.
    assert screener.load_limit_used(conn, NOW + 181) == dict.fromkeys(MEMBERS, 20)
    assert screener.active_buy_items(conn, NOW + 181) == MEMBERS  # The last seen buys stay.


def test_observed_family_buy_blocks_even_without_catalog_limit(conn):
    with conn:
        conn.execute("DELETE FROM items WHERE item_id = 2434")
    ge_bridge.save(conn, bridge(), NOW)
    assert screener.active_buy_items(conn, NOW) == MEMBERS
    # Positive purchase evidence survives even though no numeric allowance can be trusted.
    assert screener.load_limit_used(conn, NOW) == dict.fromkeys(MEMBERS, 10)
    # Stale or logged out, the last seen buy still blocks its family.
    assert screener.active_buy_items(conn, NOW + 181) == MEMBERS


@pytest.mark.parametrize(
    "state,filled,held",
    [
        ("BOUGHT", 100, True),
        ("CANCELLED_BUY", 10, True),
        ("CANCELLED_BUY", 0, False),
        ("SELLING", 10, True),
        ("CANCELLED_SELL", 10, True),
        ("SOLD", 100, False),
        ("CANCELLED_SELL", 100, False),
    ],
)
def test_observed_holdings_block_all_siblings_fresh_or_last_seen(conn, state, filled, held):
    ge_bridge.save(conn, bridge(state, filled), NOW)
    assert screener.held_item_ids(conn, NOW) == (MEMBERS if held else frozenset())
    assert screener.held_item_ids(conn, NOW + 181) == (MEMBERS if held else frozenset())


def test_same_second_catalog_conflict_and_restore_invalidate_cached_screen(conn):
    def run():
        candidates, meta = screener.run_screen(conn, NOW, CFG, Params(), CTX)
        return candidates[0], meta["cached"]

    first, cached = run()
    assert not cached and first.numbers["shared_limit"] == 2000
    assert first.numbers["shared_group"] == "Prayer potions (1–4 doses)"
    assert run()[1]
    # Same updated_at: the old max(updated_at) key alone could keep a stale trusted limit.
    with conn:
        conn.execute("UPDATE items SET buy_limit = 1000 WHERE item_id = 2434")
    blocked, cached = run()
    assert not cached and blocked.reasons == ("shared buy limit unavailable or inconsistent",)
    assert run()[1]
    with conn:
        conn.execute("UPDATE items SET buy_limit = 2000 WHERE item_id = 2434")
    assert not run()[1]


def test_new_sibling_trade_changes_cached_usage_even_after_position_is_fully_sold(conn):
    def run():
        candidates, meta = screener.run_screen(conn, NOW, CFG, Params(), CTX)
        return candidates[0], meta["cached"]

    assert run()[0].numbers["shared_used"] == 0
    assert run()[1]
    bought = bridge("BOUGHT", filled=500) | {"saved_at": NOW - 9}
    bought["slots"][0]["qty"] = 500
    ge_bridge.save(conn, bought, NOW - 9)
    ge_bridge.save(conn, bridge("EMPTY") | {"saved_at": NOW - 7}, NOW - 7)  # collected and sold
    candidate, cached = run()
    assert not cached and candidate.numbers["shared_used"] == 500
    assert screener.active_buy_items(conn, NOW) == frozenset()
    assert screener.held_item_ids(conn, NOW) == frozenset()
    assert run()[1]


def test_active_family_buy_blocks_live_screen_and_unrelated_potion_stays_ungrouped(conn):
    ge_bridge.save(conn, bridge(), NOW)
    live, _ = screener.run_screen(conn, NOW, CFG, Params(), CTX)
    assert live[0].reasons == ("buy already active for this shared buy-limit family",)
    # An unrelated potion remains ungrouped even when its name resembles the family.
    item = screener.load_stage1(conn, NOW, CFG, Params())[0][0]
    other = replace(item, item_id=OTHER, name="Energy potion(4)", buy_limit_group=None)
    assert score.evaluate(other, Params(), CTX).buy_limit_group is None


@pytest.mark.parametrize("end", ["working", "cancelled", "completed", "cleared"])
def test_incoming_buy_precedes_its_snapshot_and_blocks_the_whole_family(conn, end):
    from test_allowance_followup import offer

    from ge_advisor import ge_events

    now = NOW + 10
    old = bridge("EMPTY", 0)
    old["slots"][0].update(item_id=0, price=0, qty=0, spent=0)
    ge_bridge.save(conn, old, NOW)
    # Same client second as the old board, including a subsecond placement.
    placed = offer(NOW, "placed", item=2434, qty=2000) | {"t": NOW * 1000 + 200}
    add = [placed]
    if end in ("completed", "cleared"):
        add += [
            offer(NOW + 1, "fill", item=2434, qty=2000, done=2000, gp=146_000) | {"qty": 2000},
            offer(NOW + 1, "completed", item=2434, qty=2000, done=2000),
        ]
        if end == "cleared":
            add.append(offer(NOW + 2, "cleared", item=2434, qty=2000, done=2000))
    elif end == "cancelled":
        add.append(offer(NOW + 1, "cancelled", item=2434, qty=2000))
    ge_events.save(
        conn,
        {
            "from": 0,
            "to": 40,
            "anchor": "bc" * 32,
            "eof": True,
            "read_at": now * 1000,
            "skipped": 0,
            "events": add,
        },
        now,
    )
    assert screener.active_buy_items(conn, now) == MEMBERS
    # A sparse newer snapshot cannot certify the slot. The unchanged purchase budget alone
    # cannot establish that the already-placed order was cancelled or that its units were free.
    later = old | {"saved_at": now, "slots": [r | {"seen": False} for r in old["slots"]]}
    ge_bridge.save(conn, later, now)
    assert screener.active_buy_items(conn, now) == (MEMBERS if end == "working" else set())
    later = (bridge() if end == "working" else old) | {"saved_at": now + 1}
    ge_bridge.save(conn, later, now + 1)
    assert screener.active_buy_items(conn, now + 1) == (MEMBERS if end == "working" else set())


def test_confirmed_empty_board_after_a_hidden_sibling_fill_keeps_only_one_unit_available(conn):
    from test_allowance_followup import bought

    from ge_advisor import ge_events

    ge_bridge.save(conn, bridge("EMPTY", 0) | {"saved_at": NOW - 15}, NOW - 15)
    events = bought(NOW - 5, 1999, item=2434)
    ge_events.save(
        conn,
        {
            "from": 0,
            "to": 125,
            "anchor": "ac" * 32,
            "eof": True,
            "read_at": NOW * 1000,
            "skipped": 0,
            "events": events,
        },
        NOW,
    )
    ge_bridge.save(conn, bridge("EMPTY", 0), NOW)
    assert not screener.active_buy_items(conn, NOW)
    assert screener.load_limit_used(conn, NOW) == {}
    candidates, _ = screener.run_screen(conn, NOW, CFG, Params(), CTX)
    [sibling] = [c for c in candidates if c.item_id == 143]
    assert sibling.numbers["shared_used"] == 1999
    assert sibling.qty <= 1
