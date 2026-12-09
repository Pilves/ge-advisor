"""The Profit page's arithmetic (profit.py): logged-in and slot time, round trips, the marked
equity curve and drawdown, unsold stock, app picks against own picks, plan against outcome."""

from fractions import Fraction

import pytest

from ge_advisor import profit

T = 1_794_906_000  # 2026-11-17T09:00Z, a 5m bucket boundary
WHIP, BOND, HOUSE_TELEPORT = 4151, 13190, 8013
EXEMPT = frozenset({BOND, HOUSE_TELEPORT})


# --- time ----------------------------------------------------------------------------------------


def test_logged_in_time_skips_logout_gaps_and_runs_an_open_session_to_its_end():
    marks = [
        (T, "start", None),  # the plugin started while logged in
        (T + 600, "logout", T + 550),
        (T + 3_600, "login", T + 600),
        (T + 5_400, "logout", T + 5_000),
        (T + 9_000, "login", T + 5_400),
    ]
    sessions = profit.logged_in(marks, T + 9_900)
    assert sessions == [(T, T + 600), (T + 3_600, T + 5_400), (T + 9_000, T + 9_900)]
    assert profit.seconds_within(sessions, T, T + 9_900) == 600 + 1_800 + 900
    # Clipped to a window that starts inside the second session.
    assert profit.seconds_within(sessions, T + 4_000, T + 9_900) == 1_400 + 900


def test_a_restart_without_a_logout_ends_the_session_at_the_last_event_before_it():
    marks = [(T, "login", None), (T + 7_200, "start", T + 1_200), (T + 7_260, "login", T + 7_200)]
    # The client stopped after T + 1,200; the plugin start opens a session that the login
    # right after replaces (no events in between).
    assert profit.logged_in(marks, T + 7_800) == [
        (T, T + 1_200),
        (T + 7_200, T + 7_200),
        (T + 7_260, T + 7_800),
    ]
    assert profit.logged_in([(T, "logout", None)], T + 60) == []  # nothing open to close


def test_rates_need_time_and_are_whole_gp():
    assert profit.per_hour(1_000, 0) is None
    assert profit.per_hour(1_000, 7_200) == 500
    assert profit.per_hour(-1_000, 3_000) == -1_200


# --- round trips ---------------------------------------------------------------------------------


def piece(offer, qty, cost, gross, profit_gp, sold, placed=T, item=WHIP):
    return {
        "item_id": item,
        "qty": qty,
        "buy_offer_id": offer,
        "cost_gp": cost,
        "gross_gp": gross,
        "profit_gp": profit_gp,
        "sold_ts": sold,
        "buy_placed_ts": placed,
        "bought_ts": placed + 60,
    }


def test_round_trips_are_buy_offers_and_a_flat_trip_is_a_loss():
    pieces = [
        piece(1, 10, 10_000, 11_000, 780, T + 600),
        piece(1, 5, 5_000, 5_500, 390, T + 1_200),  # same buy, another sale
        piece(2, 4, 4_000, 4_080, 0, T + 900),  # flat after tax
        piece(3, 2, 2_000, 1_900, -138, T + 1_500),
        piece(None, 3, None, 3_000, None, T + 300),  # no known buy: not a trip
    ]
    trips = profit.trips(pieces)
    assert sorted(trips) == [1, 2, 3]
    assert (trips[1]["qty"], trips[1]["profit_gp"], trips[1]["last_sold_ts"]) == (
        15,
        1_170,
        T + 1_200,
    )
    # Hold time per unit from placing the buy: (10 x 600 + 5 x 1,200) / 15.
    assert trips[1]["held_qty_s"] // trips[1]["qty"] == 800
    summary = profit.trip_summary(t["profit_gp"] for t in trips.values())
    assert summary == {
        "count": 3,
        "wins": 1,
        "hit_rate": pytest.approx(1 / 3),
        "avg_win_gp": 1_170,
        "avg_loss_gp": 69,
        "profit_factor": pytest.approx(1_170 / 138),
    }
    assert profit.trip_summary([500])["profit_factor"] is None
    assert profit.trip_summary([])["hit_rate"] is None


def test_recent_trips_are_newest_first_with_average_prices():
    rows = profit.recent_trips(
        profit.trips(
            [piece(1, 3, 3_001, 3_300, 233, T + 600), piece(2, 1, 900, 1_000, 80, T + 900)]
        )
    )
    assert [r["buy_offer_id"] for r in rows] == [2, 1]
    # 3,001 / 3 rounds half up to 1,000.
    assert (rows[1]["buy_price"], rows[1]["sell_price"], rows[1]["hold_s"]) == (1_000, 1_100, 600)


def test_per_item_margin_median_wait_and_units_still_held():
    pieces = [
        piece(1, 10, 10_000, 11_000, 780, T + 600),
        piece(2, 30, 30_000, 33_000, 2_340, T + 6_000, placed=T + 60),
        piece(3, 1, 1_000, 1_000, -1_000, T + 60, item=BOND),
        piece(None, 2, None, 2_000, None, T + 60),
    ]
    rows = profit.per_item(pieces, {WHIP: 7})
    whip, bond = rows
    assert (whip["profit_gp"], whip["units"], whip["round_trips"]) == (3_120, 40, 2)
    assert whip["held"] == 7
    assert whip["margin"] == pytest.approx(3_120 / 40_000)
    # 10 units waited 10 min and 30 units 99 min: the per-unit median is 99.
    assert whip["median_min"] == 99
    assert (bond["profit_gp"], bond["held"]) == (-1_000, 0)
    assert profit.weighted_median([]) is None


# --- marking and the equity curve ----------------------------------------------------------------


def test_marks_use_only_closed_buckets_that_are_recent_enough():
    prices = [(T - 600, 900), (T - 300, 950), (T, 1_000)]
    assert profit.mark(prices, T) == 950  # the T bucket is still open at T
    assert profit.mark(prices, T + 300) == 1_000
    assert profit.mark(prices, T + profit.MARK_MAX_AGE_S) == 1_000
    assert profit.mark(prices, T + 300 + profit.MARK_MAX_AGE_S) is None
    assert profit.mark([], T) is None


P4, P3, P1 = 2434, 139, 143  # Prayer potion (4), (3), (1)
DOSES = {P4: 4, P3: 3, P1: 1}
FAMILIES = dict.fromkeys(DOSES, DOSES)


def every_bucket(price, n=12, end=T):
    """A 5m print in each of the n buckets closed by `end`."""
    return [(end - 300 * k, price) for k in range(n, 0, -1)]


def test_a_dose_family_is_marked_per_dose_at_its_best_really_trading_variant():
    marks = {P4: every_bucket(4_000), P3: every_bucket(2_400)}  # 1,000 vs 800 per dose
    sided = {P4: [ts for ts, _ in marks[P4]], P3: [ts for ts, _ in marks[P3]]}
    value = profit.unit_value(P3, T, marks, EXEMPT, FAMILIES, sided)
    # Three doses at the (4)'s 4,000 - 80 tax per four doses.
    assert value == Fraction(3 * 3_920, 4)
    # The curve values the stock the same way, floored to gp at the position: 7 (3)s bought
    # for 14,000 are marked at 7 x 3 x 3,920 / 4 = 20,580.
    flows = [(T - 150, P3, 7, 14_000)]
    curve = profit.equity_curve(T - 300, T, {}, flows, [], marks, EXEMPT, FAMILIES, sided)
    assert curve["marked"][-1] == 20_580 - 14_000
    plain = profit.equity_curve(T - 300, T, {}, flows, [], marks, EXEMPT)
    assert plain["marked"][-1] == 7 * (2_400 - 48) - 14_000
    held = profit.unsold({P3: [(7, 14_000)]}, {P3: 2_400}, {}, EXEMPT, {P3: value})
    assert held["at_bid_gp"] == (7 * 3 * 3_920) // 4
    # The (1), which never traded, is priced through the family too; alone it has no mark.
    assert profit.unit_value(P1, T, marks, EXEMPT, FAMILIES, sided) == Fraction(3_920, 4)
    assert profit.unit_value(P1, T, marks, EXEMPT) is None


def test_a_variant_must_trade_both_sides_in_half_the_hour_to_mark_its_family():
    marks = {P4: every_bucket(4_000), P3: every_bucket(2_400)}
    own = Fraction(2_400 - 48)
    for buckets, uses_the_4 in ((6, True), (5, False)):
        sided = {P4: [ts for ts, _ in marks[P4]][-buckets:], P3: []}
        value = profit.unit_value(P3, T, marks, EXEMPT, FAMILIES, sided)
        assert value == (Fraction(3 * 3_920, 4) if uses_the_4 else own)
    # A variant without a print in the last 24 h cannot mark, however two-sided it was.
    sided = {P4: [ts for ts, _ in marks[P4]]}
    later = T + profit.MARK_MAX_AGE_S + 300
    assert profit.unit_value(P3, later, {P4: marks[P4]}, EXEMPT, FAMILIES, sided) is None


def test_a_cheaper_variant_never_lowers_the_mark_and_one_way_families_are_not_passed():
    # The (4) is cheaper per dose here: the (3) keeps its own price.
    marks = {P4: every_bucket(3_000), P3: every_bucket(2_400)}
    sided = {i: [ts for ts, _ in m] for i, m in marks.items()}
    assert profit.unit_value(P3, T, marks, EXEMPT, FAMILIES, sided) == Fraction(2_400 - 48)
    # Items outside a reversible family (bridge_views passes only those) keep their own mark.
    assert profit.unit_value(WHIP, T, {WHIP: every_bucket(1_000)}, EXEMPT, FAMILIES, sided) == 980


def test_the_marked_curve_values_held_stock_at_instant_sell_after_tax():
    # 100 whips bought at 1,000 at T+60; 60 sold at T+700 for 1,100 each.
    flows = [(T + 60, WHIP, 100, 100_000), (T + 700, WHIP, -60, -60_000)]
    sales = [(T + 700, 60 * (1_100 - 22) - 60_000)]  # 4,680
    marks = {WHIP: [(T, 990), (T + 300, 1_010), (T + 600, 1_020)]}
    curve = profit.equity_curve(T, T + 1_000, {}, flows, sales, marks, EXEMPT)
    assert curve["ts"] == [T, T + 300, T + 600, T + 900, T + 1_000]
    assert curve["realised"] == [0, 0, 0, 4_680, 4_680]
    # At T+300: 100 x (990 - 19 tax) - 100,000 = -2,900. At T+600: 100 x (1,010 - 20) - cost.
    # From T+900: 40 left, 40 x (1,020 - 20) - 40,000 = 0, so marked = realised.
    assert curve["marked"] == [0, -2_900, -1_000, 4_680, 4_680]
    assert profit.drawdown(curve["realised"]) == 0
    assert profit.drawdown(curve["marked"]) == 2_900


def test_stock_held_at_the_start_is_the_baseline_and_only_its_change_counts():
    opening = {HOUSE_TELEPORT: (2, 2_000)}  # bought before the window
    marks = {HOUSE_TELEPORT: [(T - 300, 1_200), (T, 900)]}
    curve = profit.equity_curve(T, T + 300, opening, [], [], marks, EXEMPT)
    assert curve["marked"] == [0, -600]


def test_stock_without_a_mark_is_left_out_and_counted_not_valued_at_zero():
    flows = [(T + 10, WHIP, 5, 5_000), (T + 10, BOND, 1, 10_000_000)]
    marks = {WHIP: [(T, 1_100)]}  # nothing for the bond
    curve = profit.equity_curve(T, T + 300, {}, flows, [], marks, EXEMPT)
    assert curve["marked"] == [0, 5 * (1_100 - 22) - 5_000]
    assert curve["unpriced"] == [0, 1]


def test_since_rebases_a_curve_at_a_later_start():
    curve = {"ts": [T, T + 300, T + 600], "realised": [0, 50, 80], "marked": [0, -20, 90]}
    part = profit.since(curve, T + 300)
    assert part == {"ts": [T + 300, T + 600], "realised": [0, 30], "marked": [0, 110]}
    assert profit.drawdown([0, 100, 40, 120, 10, 50]) == 110


def test_unsold_stock_counts_unknown_cost_and_unpriced_items_apart():
    lots = {WHIP: [(10, 10_000), (2, None)], BOND: [(1, 10_000_000)], 1925: [(3, 30)]}
    got = profit.unsold(lots, {WHIP: 990, BOND: 9_800_000}, {WHIP: 1_049, BOND: 11_000_000}, EXEMPT)
    assert got == {
        "units": 16,
        "cost_gp": 10_010_030,
        "unknown_cost_units": 2,
        "priced_cost_gp": 10_000,
        "at_bid_gp": 10 * (990 - 19),
        "at_ask_gp": 10 * (1_049 - 20),
        "priced_ask_cost_gp": 10_000,
        "unpriced_items": 2,
        "unpriced_bond_units": 1,
    }


def test_unsold_ask_values_known_cost_stock_without_an_instant_sell_print():
    got = profit.unsold({WHIP: [(3, 3_000)]}, {}, {WHIP: 1_100}, EXEMPT, {})
    assert got["at_ask_gp"] == 3 * (1_100 - 22)
    assert got["priced_ask_cost_gp"] == 3_000
    assert got["at_bid_gp"] == got["priced_cost_gp"] == 0 and got["unpriced_items"] == 1


# --- app picks and plan against outcome ----------------------------------------------------------


def buy(status, *, qty_sold=0, cost=0, profit_gp=0, slot_s=600, held=0):
    return {
        "status": status,
        "slot_s": slot_s,
        "qty_sold": qty_sold,
        "cost_gp": cost,
        "profit_gp": profit_gp,
        "held_gp": held,
    }


def test_buys_grouped_by_pick_with_return_hit_rate_and_slot_rate():
    rows = profit.by_pick(
        [
            buy("none", qty_sold=10, cost=10_000, profit_gp=500, slot_s=1_800, held=-40),
            buy("app", qty_sold=5, cost=5_000, profit_gp=250, slot_s=900),
            buy("app", slot_s=900, held=None),  # never filled; its stock has no price
            buy("none", qty_sold=4, cost=4_000, profit_gp=-100, slot_s=1_800),
        ]
    )
    app, own = rows
    assert (app["status"], app["buys"], app["round_trips"], app["capital_gp"]) == (
        "app",
        2,
        1,
        5_000,
    )
    assert app["return"] == pytest.approx(0.05) and app["gp_per_slot_hour"] == 500
    assert (app["held_gp"], app["held_unpriced"]) == (0, 1)
    assert (own["realised_gp"], own["hit_rate"], own["held_gp"]) == (400, 0.5, -40)
    assert own["gp_per_slot_hour"] == 400


def pick(day, *, total=100, rec_qty=100, sold=40.0, qty_sold=50, profit_gp=2_000, held=0):
    return {
        "day": day,
        "total": total,
        "rec_bid": 1_000,
        "rec_ask": 1_100,
        "rec_qty": rec_qty,
        "expected_sold_qty": sold,
        "exempt": False,
        "qty_sold": qty_sold,
        "profit_gp": profit_gp,
        "held_gp": held,
    }


def test_plan_and_outcome_add_up_exactly():
    plan = profit.plan_outcome(
        [
            pick("2026-11-18"),
            pick("2026-11-18", total=50, sold=12.5, qty_sold=0, profit_gp=0, held=-300),
            pick("2026-11-19", sold=33.3, qty_sold=7, profit_gp=-91, held=None),
        ]
    )
    quoted = 1_100 - 22 - 1_000  # 78 per unit at the shown quote
    first, second = plan["days"]
    # 40 x 78 shown; 50 sold at the quote would be 3,900, and 2,000 was realised.
    # The second buy ordered half the shown size; its card credited 12 whole sales.
    assert first["shown_gp"] == 40 * quoted + 6 * quoted
    assert second["shown_gp"] == 33 * quoted
    assert first["fill_gap_gp"] == 50 * quoted - first["shown_gp"]
    assert first["price_gap_gp"] == 2_000 - 50 * quoted
    assert (first["held_gp"], first["held_unpriced"]) == (-300, 0)
    assert (second["held_gp"], second["held_unpriced"]) == (0, 1)
    for row in (*plan["days"], plan["total"]):
        assert row["shown_gp"] + row["fill_gap_gp"] + row["price_gap_gp"] == row["realised_gp"]
        assert all(type(row[k]) is int for k in ("shown_gp", "fill_gap_gp", "price_gap_gp"))
    assert (plan["total"]["buys"], plan["total"]["realised_gp"]) == (3, 1_909)
    assert profit.plan_outcome([]) == {
        "days": [],
        "total": {
            "day": None,
            "buys": 0,
            "shown_gp": 0,
            "fill_gap_gp": 0,
            "price_gap_gp": 0,
            "realised_gp": 0,
            "held_gp": 0,
            "held_unpriced": 0,
        },
    }
