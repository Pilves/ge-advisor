"""GE Bridge offer lifecycles, fill deltas and FIFO profit pairs, from synthetic snapshot sequences
shaped like real ones (slot reuse, logouts, collection between observations, bank-stock sales)."""

from contextlib import closing

import pytest

from ge_advisor import db, ge_bridge, offer_ledger
from ge_advisor.config import Config
from ge_advisor.engine.model import Candidate

T0 = 1_794_906_000
ITEM, OTHER = 4151, 11840
BOND = 13190  # tax-exempt


def snapshot(at, slots=(), *, logged_in=True):
    """`slots` maps slot index -> (state, item_id, price, qty, filled, spent)."""
    rows = [
        dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for i in range(8)
    ]
    for index, (state, item_id, price, qty, filled, spent) in dict(slots).items():
        rows[index].update(
            state=state, item_id=item_id, price=price, qty=qty, filled=filled, spent=spent
        )
    return dict(
        saved_at=at,
        logged_in=logged_in,
        bank_seen=at,
        bank_loaded=True,
        inventory_loaded=True,
        ge_loaded=True,
        bank_cash=0,
        inventory_cash=1_000_000,
        slots=rows,
    )


@pytest.fixture
def conn(tmp_path):
    with closing(db.connect(tmp_path / "ledger.db")) as connection:
        db.migrate(connection)
        yield connection


def feed(conn, *steps, cfg=None):
    """Save (offset, slots[, logged_in]) snapshots in order."""
    for step in steps:
        offset, slots, *rest = step
        ge_bridge.save(
            conn,
            snapshot(T0 + offset, slots, logged_in=rest[0] if rest else True),
            T0 + offset,
            cfg=cfg,
        )


def lifecycles(conn):
    return [
        dict(row) for row in conn.execute("SELECT * FROM offer_lifecycles ORDER BY lifecycle_id")
    ]


def events(conn):
    return [
        dict(row)
        for row in conn.execute(
            "SELECT e.*, l.side FROM offer_fill_events e JOIN offer_lifecycles l "
            "USING (lifecycle_id) ORDER BY event_id"
        )
    ]


def pairs(conn):
    return [dict(row) for row in conn.execute("SELECT * FROM offer_fill_pairs ORDER BY pair_id")]


def test_sell_proceeds_come_from_spent_and_realised_profit_is_after_tax(conn):
    feed(
        conn,
        (0, {}),
        (60, {0: ("BUYING", ITEM, 100, 10, 4, 400)}),
        (120, {0: ("BOUGHT", ITEM, 100, 10, 10, 990)}),  # six more for 590: some under the limit
        (180, {}),
        (240, {1: ("SELLING", ITEM, 120, 10, 3, 360)}),
        (300, {1: ("SOLD", ITEM, 120, 10, 10, 1_250)}),  # seven more for 890, some above
    )
    sells = [e for e in events(conn) if e["side"] == "SELL"]
    assert [(e["qty_delta"], e["spent_delta"], e["spend_known"]) for e in sells] == [
        (3, 360, 1),
        (7, 890, 1),
    ]
    got = pairs(conn)
    assert sum(p["quantity"] for p in got) == 10
    assert sum(p["buy_cost_gp"] for p in got) == 990
    assert sum(p["sell_gross_gp"] for p in got) == 1_250
    # Tax per unit from each sale's average price: 120 -> 2 gp, 127 (890 / 7) -> 2 gp.
    assert sum(p["sell_tax_gp"] for p in got) == 20
    assert sum(p["realised_profit_gp"] for p in got) == 1_250 - 20 - 990
    assert all(
        p["realised_profit_gp"] == p["sell_gross_gp"] - p["sell_tax_gp"] - p["buy_cost_gp"]
        for p in got
    )


def test_partial_sales_split_buy_cost_exactly_without_losing_the_last_pair(conn):
    # Seven units bought for 11 gp, then sold one per observation.
    steps = [(0, {}), (60, {0: ("BOUGHT", ITEM, 2, 7, 7, 11)}), (120, {})]
    for n in range(1, 8):
        steps.append((120 + 60 * n, {1: ("SELLING", ITEM, 3, 7, n, 3 * n)}))
    feed(conn, *steps)
    got = pairs(conn)
    assert len(got) == 7 and [p["quantity"] for p in got] == [1] * 7
    assert sum(p["buy_cost_gp"] for p in got) == 11
    assert all(p["buy_cost_gp"] >= 0 for p in got)
    assert sum(p["sell_gross_gp"] for p in got) == 21


def test_a_sale_listed_in_the_same_interval_as_its_buy_is_paired(conn):
    # One observation gap covers the buy filling, collection and the sell being listed.
    feed(
        conn,
        (0, {}),
        (
            1_320,
            {
                3: ("BUYING", ITEM, 32_028, 10, 2, 64_056),
                4: ("SELLING", ITEM, 33_756, 2, 1, 33_756),
            },
        ),
    )
    got = pairs(conn)
    assert [(p["quantity"], p["buy_cost_gp"], p["sell_gross_gp"]) for p in got] == [
        (1, 32_028, 33_756)
    ]
    assert got[0]["realised_profit_gp"] == 33_756 - 675 - 32_028


def test_a_buy_seen_only_after_the_sell_was_listed_is_not_its_cost(conn):
    feed(
        conn,
        (0, {}),
        (60, {1: ("SELLING", ITEM, 150, 5, 0, 0)}),
        (120, {0: ("BOUGHT", ITEM, 100, 5, 5, 500), 1: ("SELLING", ITEM, 150, 5, 0, 0)}),
        (180, {0: ("BOUGHT", ITEM, 100, 5, 5, 500), 1: ("SOLD", ITEM, 150, 5, 5, 750)}),
    )
    assert pairs(conn) == []  # bank stock was listed before the observed buy filled


def test_sales_of_bank_stock_keep_known_proceeds_without_a_pair(conn):
    feed(
        conn,
        (0, {}),
        (60, {2: ("SELLING", ITEM, 1_419, 1_750, 611, 867_009)}),
        (120, {2: ("SOLD", ITEM, 1_419, 1_750, 1_750, 2_483_250)}),
    )
    assert pairs(conn) == []
    sells = events(conn)
    assert sum(e["spent_delta"] for e in sells) == 2_483_250
    assert all(e["spend_known"] for e in sells)


def test_proceeds_inconsistent_with_the_limit_are_unknown(conn):
    feed(
        conn,
        (0, {}),
        (60, {0: ("BOUGHT", ITEM, 100, 2, 2, 200)}),
        (120, {}),
        (180, {1: ("SOLD", ITEM, 120, 2, 2, 235)}),  # net of tax, not the gross a sale reports
    )
    (pair,) = pairs(conn)
    assert pair["sell_gross_gp"] is None and pair["realised_profit_gp"] is None
    assert pair["buy_cost_gp"] == 200


@pytest.mark.parametrize("item, profit", [(1755, 100_000), (BOND, None)])
def test_tax_exempt_sales_pay_no_tax_and_bond_profit_needs_the_conversion_fee(conn, item, profit):
    feed(
        conn,
        (0, {}),
        (60, {0: ("BOUGHT", item, 9_000_000, 1, 1, 9_000_000)}),
        (120, {}),
        (180, {1: ("SOLD", item, 9_100_000, 1, 1, 9_100_000)}),
    )
    (pair,) = pairs(conn)
    assert (pair["buy_cost_gp"], pair["sell_gross_gp"], pair["sell_tax_gp"]) == (
        9_000_000,
        9_100_000,
        0,
    )
    assert pair["realised_profit_gp"] == pair["min_after_tax_profit_gp"] == profit


def test_an_empty_slot_seen_before_a_logout_still_brackets_the_next_offer(conn):
    feed(
        conn,
        (0, {}),
        (600, {2: ("BUYING", ITEM, 100, 10, 0, 0)}, False),  # logged out: not processed
        (40_000, {2: ("BUYING", ITEM, 100, 10, 6, 600)}),
    )
    (life,) = lifecycles(conn)
    assert life["open_quality"] == "BRACKETED"
    assert (life["opened_min_ts"], life["opened_max_ts"]) == (T0, T0 + 40_000)
    (event,) = events(conn)
    assert (event["qty_delta"], event["interval_low_ts"]) == (6, T0)


def test_a_cancelled_offer_seen_again_after_login_is_not_a_new_lifecycle(conn):
    feed(
        conn,
        (0, {}),
        (60, {0: ("BUYING", ITEM, 100, 10, 3, 300)}),
        (120, {0: ("CANCELLED_BUY", ITEM, 100, 10, 3, 300)}),
        (180, {0: ("CANCELLED_BUY", ITEM, 100, 10, 3, 300)}, False),
        (9_000, {0: ("CANCELLED_BUY", ITEM, 100, 10, 3, 300)}),
        (9_060, {0: ("CANCELLED_BUY", ITEM, 100, 10, 3, 300)}),
    )
    (life,) = lifecycles(conn)
    assert life["state"] == "CANCELLED" and life["filled_qty"] == 3


def test_an_identical_offer_placed_again_is_a_new_lifecycle_with_its_own_fills(conn):
    feed(
        conn,
        (0, {}),
        (60, {0: ("BOUGHT", ITEM, 100, 10, 10, 1_000)}),
        # Collected and placed again with the same price and quantity between observations.
        (120, {0: ("BUYING", ITEM, 100, 10, 4, 400)}),
        (180, {0: ("BUYING", ITEM, 100, 10, 9, 900)}),
    )
    first, second = lifecycles(conn)
    assert (first["state"], first["filled_qty"]) == ("FILLED", 10)
    assert (second["state"], second["filled_qty"], second["open_quality"]) == (
        "OPEN",
        9,
        "BRACKETED",
    )
    assert [e["qty_delta"] for e in events(conn)] == [10, 4, 5]


def test_slot_changes_close_lifecycles_with_unknown_final_fills(conn):
    feed(
        conn,
        (0, {}),
        (60, {0: ("BUYING", ITEM, 100, 10, 4, 400)}),
        (120, {0: ("SELLING", ITEM, 130, 10, 0, 0)}),
    )
    buy, sell = lifecycles(conn)
    assert (buy["state"], buy["fill_count_complete"]) == ("CANCELLED", 0)
    assert (sell["side"], sell["open_quality"], sell["opened_min_ts"]) == (
        "SELL",
        "BRACKETED",
        T0 + 60,
    )


def test_new_offers_record_their_liquidity_tier_when_configured(conn, tmp_path):
    cfg = Config(db_path=tmp_path / "unused.db", model_epoch=0)
    for item, volume in ((ITEM, 10), (OTHER, 25_000)):
        db.upsert_buckets(conn, "1h", T0 - 7200, [(item, 120.0, volume, 100.0, volume)])
    feed(
        conn,
        (0, {}),
        (60, {0: ("BUYING", ITEM, 100, 10, 0, 0), 1: ("BUYING", OTHER, 100, 10, 0, 0)}),
        cfg=cfg,
    )
    assert [life["liquidity_tier"] for life in lifecycles(conn)] == [1, 3]


def test_attribution_uses_integer_price_and_quantity_bounds(conn):
    with conn:
        conn.execute(
            "INSERT INTO screener_recommendations (fingerprint, mode, item_id, rec_buy_price, "
            "rec_sell_price, rec_qty, liquidity_tier, created_ts, last_seen_ts, "
            "assumed_capture_rate) VALUES ('a', 'flip_now', ?, 1000, 1100, 100, 2, ?, ?, 0.05)",
            (ITEM, T0 + 30, T0 + 30),
        )
        conn.execute(
            "INSERT INTO recommendation_exposures (rec_id, shown_ts) VALUES (1, ?)", (T0 + 30,)
        )
    # 1,005 is exactly 0.5% above 1,000 and 125 exactly 1.25x the quantity.
    feed(conn, (0, {}), (60, {0: ("BUYING", ITEM, 1_005, 125, 0, 0)}))
    (life,) = lifecycles(conn)
    assert (life["attribution_status"], life["recommendation_id"]) == ("EXACT", 1)


def candidate(item_id=ITEM, *, bid=1_000, remaining=50, **numbers):
    return Candidate(
        item_id=item_id,
        name="item",
        passed=True,
        reasons=(),
        flags=(),
        bid=bid,
        ask=1_100,
        qty=20,
        selected=True,
        numbers={
            "capture": 0.05,
            "liquidity_tier": 2,
            "buy_limit": 70,
            "limit_remaining": remaining,
        }
        | numbers,
    )


def persist(conn, candidates, at):
    with conn:
        offer_ledger.persist_recommendations(
            conn, candidates, now=at, mode="session", window_end_ts=None
        )


def test_refreshing_a_shown_card_writes_one_exposure_per_interval(conn):
    persist(conn, [candidate()], T0)
    persist(conn, [candidate()], T0 + 60)  # the page's minute refresh
    persist(conn, [candidate()], T0 + 240)
    assert conn.execute("SELECT count(*) FROM recommendation_exposures").fetchone()[0] == 1
    persist(conn, [candidate()], T0 + offer_ledger.EXPOSURE_INTERVAL_S)
    persist(conn, [candidate(remaining=30)], T0 + offer_ledger.EXPOSURE_INTERVAL_S + 60)
    shown = conn.execute("SELECT shown_ts, remaining_limit FROM recommendation_exposures")
    assert [tuple(row) for row in shown] == [
        (T0, 50),
        (T0 + offer_ledger.EXPOSURE_INTERVAL_S, 50),
        (T0 + offer_ledger.EXPOSURE_INTERVAL_S + 60, 30),
    ]
    assert conn.execute("SELECT count(*) FROM screener_recommendations").fetchone()[0] == 1


def test_a_card_keeps_its_latest_expected_units_sold(conn):
    persist(conn, [candidate(expected_completed_qty=7.25)], T0)
    persist(conn, [candidate(expected_completed_qty=8)], T0 + offer_ledger.EXPOSURE_INTERVAL_S)
    # Shown again without a forecast: the stored one stays.
    persist(conn, [candidate(remaining=45)], T0 + offer_ledger.EXPOSURE_INTERVAL_S + 60)
    persist(conn, [candidate(bid=999, expected_completed_qty=float("nan"))], T0 + 900)
    rows = conn.execute("SELECT expected_sold_qty FROM screener_recommendations ORDER BY rec_id")
    assert [row[0] for row in rows] == [8.0, None]


def test_a_card_without_its_assumed_capture_is_not_recorded(conn):
    persist(conn, [candidate(capture=None)], T0)
    assert conn.execute("SELECT count(*) FROM screener_recommendations").fetchone()[0] == 0


def test_old_unlinked_recommendations_are_pruned_and_linked_ones_kept(conn):
    persist(conn, [candidate(), candidate(OTHER)], T0)
    feed(conn, (30, {}), (60, {0: ("BUYING", OTHER, 1_000, 20, 0, 0)}))
    later = T0 + offer_ledger.RECOMMENDATION_RETENTION_S + 1
    persist(conn, [candidate(bid=990)], later)
    kept = conn.execute("SELECT item_id, rec_buy_price FROM screener_recommendations ORDER BY 1")
    assert [tuple(row) for row in kept] == [(ITEM, 990), (OTHER, 1_000)]
    assert conn.execute("SELECT count(*) FROM recommendation_exposures").fetchone()[0] == 2


def test_an_identical_offer_completed_between_observations_is_a_new_lifecycle(conn):
    feed(
        conn,
        (0, {}),
        (60, {1: ("SOLD", ITEM, 120, 2, 2, 240)}),
        # Collected, relisted identically and sold again, above the limit this time.
        (120, {1: ("SOLD", ITEM, 120, 2, 2, 250)}),
    )
    assert [life["filled_qty"] for life in lifecycles(conn)] == [2, 2]
    assert [e["spent_delta"] for e in events(conn)] == [240, 250]


def test_a_sale_pairs_with_a_buy_first_seen_in_the_same_snapshot_in_a_later_slot(conn):
    feed(
        conn,
        (0, {}),
        (60, {5: ("BUYING", ITEM, 100, 10, 0, 0)}),
        (120, {0: ("SELLING", ITEM, 130, 4, 4, 520), 5: ("BUYING", ITEM, 100, 10, 4, 400)}),
    )
    (pair,) = pairs(conn)
    assert (pair["quantity"], pair["buy_cost_gp"], pair["realised_profit_gp"]) == (4, 400, 112)
