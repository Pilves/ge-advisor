"""Holdings, flip profit and slot needs derived from the GE Bridge offer ledger and inventory."""

from contextlib import closing

import pytest

from ge_advisor import bank_snapshot, bridge_views, db, ge_bridge
from ge_advisor.bridge_views import Lot

T0 = 1_794_906_000  # 2026-11-17T09:00Z, 11:00 in Tallinn
ITEM, OTHER, QUIET = 4151, 11840, 20997


def snapshot(at, slots=(), *, inventory=None, logged_in=True):
    rows = [
        dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for i in range(8)
    ]
    for index, (state, item, price, qty, filled, spent) in dict(slots).items():
        rows[index].update(
            state=state, item_id=item, price=price, qty=qty, filled=filled, spent=spent
        )
    payload = dict(
        saved_at=at,
        logged_in=logged_in,
        bank_seen=at,
        bank_loaded=True,
        inventory_loaded=True,
        ge_loaded=True,
        bank_cash=0,
        inventory_cash=0,
        slots=rows,
    )
    if inventory is not None:
        payload["inventory"] = [{"item_id": i, "qty": q} for i, q in inventory]
    return payload


@pytest.fixture
def conn(tmp_path):
    with closing(db.connect(tmp_path / "views.db")) as connection:
        db.migrate(connection)
        db.upsert_items(
            connection,
            [
                (ITEM, "Abyssal whip", True, 70, None, None, None),
                (OTHER, "Dragon boots", True, 70, None, None, None),
                (QUIET, "Twisted bow", True, 8, None, None, None),
            ],
            T0,
        )
        for ts in range(T0 - 6 * 3600, T0 + 6 * 3600, 3600):
            db.upsert_buckets(
                connection,
                "1h",
                ts,
                [(ITEM, 1_100.0, 50, 1_000.0, 50), (OTHER, 1_100.0, 50, 1_000.0, 50)],
            )
        yield connection


def feed(conn, *steps):
    for at, slots, *inventory in steps:
        payload = snapshot(T0 + at, slots, inventory=inventory[0] if inventory else None)
        ge_bridge.save(conn, payload, T0 + at)


def held(conn, at):
    return bridge_views.holdings(conn, ge_bridge.load(conn, T0 + at), T0 + at)


# --- lots and holdings -------------------------------------------------------------------------


def test_taking_units_splits_lot_costs_exactly():
    lots = [Lot(1, 3, 10, T0), Lot(2, 4, None, T0 + 1), Lot(3, 2, 7, T0 + 2)]
    oldest, rest = bridge_views.take(lots, 4)
    assert oldest == [Lot(1, 3, 10, T0), Lot(2, 1, None, T0 + 1)]
    assert rest == [Lot(2, 3, None, T0 + 1), Lot(3, 2, 7, T0 + 2)]
    newest, rest = bridge_views.take([Lot(1, 3, 10, T0)], 2, newest=True)
    assert [lot.qty for lot in newest] == [2] and [lot.qty for lot in rest] == [1]
    assert newest[0].cost_gp + rest[0].cost_gp == 10


def test_carried_units_take_the_newest_unsold_buys_and_listings_the_oldest(conn):
    feed(
        conn,
        (0, {}),
        (60, {0: ("BOUGHT", ITEM, 1_000, 4, 4, 3_960)}),  # 990 each
        (120, {1: ("BOUGHT", ITEM, 1_100, 3, 3, 3_150)}),  # 1,050 each
        (180, {2: ("SELLING", ITEM, 1_300, 2, 0, 0)}, [(ITEM, 5)]),
    )
    (row,) = held(conn, 180)["rows"]
    # Seven bought, two listed (backed by the oldest), five carried: two at 990, three at 1,050.
    assert (row["qty"], row["listed_qty"], row["cost_status"]) == (5, 2, "full")
    assert (row["cost_qty"], row["cost_gp"]) == (5, 2 * 990 + 3_150)
    assert row["bought_ts"] == T0 + 60


@pytest.mark.parametrize(
    "carried,status,cost_qty", [(3, "full", 3), (5, "partial", 3), (2, "full", 2)]
)
def test_carried_units_beyond_observed_buys_have_unknown_cost(conn, carried, status, cost_qty):
    feed(
        conn, (0, {}), (60, {0: ("BOUGHT", ITEM, 1_000, 3, 3, 3_000)}), (120, {}, [(ITEM, carried)])
    )
    (row,) = held(conn, 120)["rows"]
    assert (row["qty"], row["cost_status"], row["cost_qty"]) == (carried, status, cost_qty)
    assert row["cost_gp"] == 1_000 * cost_qty


def test_items_without_an_observed_buy_show_with_unknown_cost(conn):
    feed(conn, (0, {}, [(OTHER, 2)]))
    (row,) = held(conn, 0)["rows"]
    assert (row["cost_status"], row["cost_gp"], row["bought_ts"]) == ("unknown", None, None)


def test_coins_untraded_and_unknown_ids_are_not_offered_for_sale(conn):
    feed(conn, (0, {}, [(995, 1_000), (QUIET, 1), (13442, 9)]))
    view = held(conn, 0)
    assert view["rows"] == []  # the bow has no recent two-sided trading
    assert view["unrecognised"] == [{"item_id": 13442, "qty": 9}]


def test_a_noted_stack_counts_as_its_item(conn):
    # A noted stack has the item's id + 1 and the item's own name; it is the same stock as the
    # unnoted stack beside it and takes the cost of the observed buy.
    feed(conn, (0, {}), (60, {0: ("BOUGHT", ITEM, 1_000, 3, 3, 3_000)}))
    payload = snapshot(T0 + 120)
    payload["inventory"] = [
        {"item_id": ITEM, "qty": 1, "name": "Abyssal whip"},
        {"item_id": ITEM + 1, "qty": 2, "name": "abyssal Whip"},  # case is not significant
    ]
    ge_bridge.save(conn, payload, T0 + 120)
    view = held(conn, 120)
    (row,) = view["rows"]
    assert (row["item_id"], row["qty"], row["cost_status"], row["cost_gp"]) == (
        ITEM,
        3,
        "full",
        3_000,
    )
    assert view["unrecognised"] == []


@pytest.mark.parametrize("name", [None, "Some other item"])
def test_an_unknown_id_is_a_noted_stack_only_with_the_items_name(conn, name):
    # The id after a tradeable item can be an unrelated untradeable one, so the name must match;
    # older forwarders send no name at all.
    entry = {"item_id": ITEM + 1, "qty": 2} | ({"name": name} if name else {})
    payload = snapshot(T0) | {"inventory": [entry]}
    ge_bridge.save(conn, payload, T0)
    view = held(conn, 0)
    assert view["rows"] == []
    assert view["unrecognised"] == [{"item_id": ITEM + 1, "qty": 2}]


def test_bought_items_no_longer_carried_drop_off(conn):
    feed(conn, (0, {}), (60, {0: ("BOUGHT", ITEM, 1_000, 3, 3, 3_000)}), (120, {}, [(OTHER, 1)]))
    assert [row["item_id"] for row in held(conn, 120)["rows"]] == [OTHER]


def test_a_logged_out_snapshot_keeps_the_carried_items_as_the_rows(conn):
    feed(conn, (0, {}), (60, {0: ("BOUGHT", ITEM, 1_000, 3, 3, 3_000)}))
    # Logged out, the last inventory still describes what is carried; its age is reported.
    payload = snapshot(T0 + 120, inventory=[(ITEM, 2), (OTHER, 1)], logged_in=False)
    ge_bridge.save(conn, payload, T0 + 120)
    view = held(conn, 120 + 3_600)
    assert view["source"] == "inventory" and view["inventory_age_s"] == 3_600
    assert [(r["item_id"], r["qty"], r["cost_gp"]) for r in view["rows"]] == [
        (ITEM, 2, 2_000),
        (OTHER, 1, None),
    ]


def test_without_any_inventory_observation_nothing_is_claimed_held(conn):
    feed(conn, (0, {}), (60, {0: ("BOUGHT", ITEM, 1_000, 3, 3, 3_000)}), (120, {}))
    view = held(conn, 120)  # this forwarder sends no inventory
    assert (view["source"], view["rows"], view["not_carried"]) == ("none", [], None)


def test_bought_units_that_are_not_carried_are_not_rows_and_banked_ones_are_not_gone(conn):
    feed(
        conn,
        (0, {}),
        (60, {0: ("BOUGHT", ITEM, 1_000, 3, 3, 3_000), 1: ("BOUGHT", OTHER, 500, 2, 2, 1_000)}),
        (120, {}, [(QUIET, 1)]),
    )
    view = held(conn, 120)
    assert view["rows"] == [] and view["not_carried"] == 2
    # Banked units are the Bank panel's: no row, and not counted as gone either.
    bank_snapshot.save(
        conn, {"saved_at": T0 + 90, "items": [{"item_id": OTHER, "qty": 2}]}, T0 + 90
    )
    view = held(conn, 120)
    assert view["rows"] == [] and view["not_carried"] == 1


def test_units_waiting_in_a_buy_slot_belong_to_that_slot(conn):
    feed(
        conn,
        (0, {}),
        (60, {0: ("BUYING", ITEM, 1_000, 10, 4, 4_000)}),
        (120, {0: ("BUYING", ITEM, 1_000, 10, 6, 6_000)}, [(ITEM, 2)]),
    )
    view = held(conn, 120)
    # Two of the six bought were collected and are carried; the rest wait in slot 0.
    (row,) = view["rows"]
    assert (row["qty"], row["cost_gp"], row["in_buy_slot_qty"]) == (2, 2_000, 0)
    assert not row["possibly_sold"] and view["not_carried"] == 0
    feed(conn, (180, {0: ("BOUGHT", ITEM, 1_000, 10, 10, 10_000)}, []))
    assert held(conn, 180)["rows"] == [] and held(conn, 180)["not_carried"] == 0


def test_restore_undoes_a_dismissal(conn):
    bridge_views.dismiss(conn, ITEM, 4, T0)
    assert bridge_views.restore(conn, ITEM) is True
    assert bridge_views._dismissed(conn) == {}
    assert bridge_views.restore(conn, ITEM) is False


def test_dismissal_holds_until_the_quantity_changes(conn):
    feed(conn, (0, {}, [(ITEM, 4)]))
    bridge_views.dismiss(conn, ITEM, 4, T0)
    assert held(conn, 0)["rows"] == []
    feed(conn, (60, {}, [(ITEM, 5)]))
    assert [row["qty"] for row in held(conn, 60)["rows"]] == [5]


def test_plans_keep_slots_for_selling_only_with_the_inventory_known(tmp_path, conn):
    from ge_advisor.config import Config
    from ge_advisor.engine.model import Params
    from ge_advisor.web import trade_log

    cfg = Config(db_path=tmp_path / "views.db")

    def plan(at, **kw):
        return trade_log.plan_context(conn, T0 + at, cfg, frozenset(), Params(), **kw)[1]

    feed(conn, (0, {}), (60, {0: ("BOUGHT", ITEM, 1_000, 3, 3, 3_000)}))
    assert (plan(60)["slots"], plan(60)["reserved_slots"]) == (7, 0)  # no inventory sent
    feed(conn, (120, {}, [(ITEM, 3), (OTHER, 1)]))
    budget = plan(120)
    assert (budget["source"], budget["slots"], budget["reserved_slots"]) == ("live", 6, 2)
    # Never below zero: seven occupied slots leave one free, and only one can be kept.
    busy = {i: ("BUYING", OTHER, 1_000, 1, 0, 0) for i in range(7)}
    feed(conn, (180, busy, [(ITEM, 3), (QUIET, 1)]))
    assert (plan(180)["slots"], plan(180)["reserved_slots"]) == (0, 1)
    # An explicit what-if slot count is taken as given.
    assert (plan(120, slots=5)["slots"], plan(120, slots=5)["reserved_slots"]) == (5, 0)


def test_reserved_sell_slots_count_items_to_list(tmp_path, conn):
    from ge_advisor import ge_bridge
    from ge_advisor.config import Config
    from ge_advisor.engine.model import Params
    from ge_advisor.web import trade_log

    def reserved(at):
        snap = trade_log.Snapshot(
            conn, T0 + at, Config(db_path=tmp_path / "v.db"), Params(), frozenset()
        )
        return trade_log.reserved_sell_slots(snap, ge_bridge.load(conn, T0 + at), 1_000_000)

    feed(
        conn,
        (0, {}),
        (60, {0: ("BOUGHT", ITEM, 1_000, 3, 3, 3_000), 1: ("BOUGHT", OTHER, 1_000, 1, 1, 1_000)}),
    )
    # Both items wait in finished buy slots, which free when collected.
    assert reserved(60) == 0
    feed(conn, (120, {}, [(ITEM, 3), (OTHER, 1)]))
    assert reserved(120) == 2


# --- flip profit -------------------------------------------------------------------------------


def test_flip_profit_reports_windows_items_and_liquidations(conn):
    day = 86_400
    feed(
        conn,
        (-2 * day, {}),
        (-2 * day + 60, {0: ("BOUGHT", ITEM, 1_000, 2, 2, 2_000)}),
        (-2 * day + 120, {}),
        (-2 * day + 3_720, {1: ("SOLD", ITEM, 1_200, 2, 2, 2_400)}),  # +352 after tax
        (-2 * day + 3_780, {}),
        (0, {0: ("BOUGHT", ITEM, 1_000, 1, 1, 1_000)}),
        (60, {}),
        (1_800, {1: ("SOLD", ITEM, 1_100, 3, 3, 3_300)}),  # 1 paired (+78), 2 bank units
    )
    flips = bridge_views.flip_profit(conn, now=T0 + 3_600, tz="Europe/Tallinn")
    today, week = flips["today"], flips["last_7_days"]
    assert (today["profit_gp"], today["units"], today["round_trips"]) == (78, 1, 1)
    assert today["elapsed_s"] == 1_800  # from the buy offer's first observation to the sale
    assert (week["profit_gp"], week["units"], week["round_trips"]) == (430, 3, 2)
    assert week["elapsed_s"] == 3_660 + 1_800
    assert week["gp_per_hour"] == pytest.approx(430 * 3600 / (3_660 + 1_800))
    (item,) = flips["per_item"]
    assert (item["profit_gp"], item["gross_gp"], item["tax_gp"], item["cost_gp"]) == (
        430,
        2_400 + 1_100,
        48 + 22,
        3_000,
    )
    assert flips["liquidations"] == {"units": 2, "net_proceeds_gp": 2_200 - 44, "unknown_units": 0}
