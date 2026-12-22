"""Exact trades folded from synthetic GE Bridge event logs: fills, lots, round trips, decants."""

import json

from ge_advisor import db, event_ledger, ge_events
from ge_advisor.event_ledger import Context, State, fold

T0 = 1_794_906_000_000  # ms; 2026-11-17T09:00Z
ITEM, OTHER, CHEAP, EXEMPT = 4151, 11840, 1925, 1755
STAM4, STAM3, STAM1 = 12625, 12627, 12631
NAMES = {
    ITEM: "Abyssal whip",
    OTHER: "Dragon boots",
    CHEAP: "Bucket",
    EXEMPT: "Chisel",
    STAM4: "Stamina potion(4)",
    STAM3: "Stamina potion(3)",
    STAM1: "Stamina potion(1)",
}
CTX = Context(exempt=frozenset({EXEMPT, 13190}), names=NAMES)
STATES = {
    ("buy", "placed"): "BUYING",
    ("buy", "fill"): "BUYING",
    ("buy", "collected"): "BUYING",
    ("buy", "cancelled"): "CANCELLED_BUY",
    ("buy", "completed"): "BOUGHT",
    ("sell", "placed"): "SELLING",
    ("sell", "fill"): "SELLING",
    ("sell", "collected"): "SELLING",
    ("sell", "cancelled"): "CANCELLED_SELL",
    ("sell", "completed"): "SOLD",
}


class Offer:
    """Builds the events of one offer in one slot, tracking its cumulative counters."""

    def __init__(self, slot, side, item, price, total):
        self.slot, self.side, self.item, self.price, self.total = slot, side, item, price, total
        self.done = self.spent = 0
        self.state = STATES[(side, "placed")]

    def event(self, kind, s, **extra):
        self.state = STATES.get((self.side, kind), self.state)
        return {
            "t": T0 + int(s * 1000),
            "type": kind,
            "slot": self.slot,
            "itemId": self.item,
            "side": self.side,
            "state": self.state,
            "price": self.price,
            "total": self.total,
            "done": self.done,
            "spent": self.spent,
            **extra,
        }

    def placed(self, s):
        return self.event("placed", s)

    def baseline(self, s, done, spent):
        self.done, self.spent = done, spent
        return self.event("baseline", s)

    def fill(self, s, qty, gp, **extra):
        self.done += qty
        self.spent += gp
        return self.event("fill", s, qty=qty, gp=gp, **extra)

    def cancelled(self, s):
        return self.event("cancelled", s)

    def completed(self, s):
        return self.event("completed", s)

    def cleared(self, s, **extra):
        return self.event("cleared", s, **extra)


def run(events, state=None):
    state = state or State()
    changes = fold(state, enumerate(events, state.last_event_id + 1), CTX)
    return state, changes


def lots(state, item):
    return [(lot["qty"], lot["cost"]) for lot in state.lots.get(item, [])]


def flip(buy_price=1000, buy_gp=9_950, sell_price=1100, sell_gp=11_000, item=ITEM, qty=10):
    buy, sell = Offer(0, "buy", item, buy_price, qty), Offer(1, "sell", item, sell_price, qty)
    return [
        buy.placed(0),
        buy.fill(2, qty, buy_gp),
        buy.completed(2),
        buy.cleared(4),
        sell.placed(6),
        sell.fill(9, qty, sell_gp),
        sell.completed(9),
        sell.cleared(12),
    ]


def test_partial_buy_cancelled_and_collected_within_a_minute_keeps_its_exact_cost():
    buy = Offer(3, "buy", ITEM, 976, 4334)
    state, changes = run(
        [buy.placed(0), buy.fill(5, 40, 39_040), buy.cancelled(20), buy.cleared(25)]
    )
    assert lots(state, ITEM) == [(40, 39_040)]
    (offer,) = changes.offers.values()
    assert offer["ended"] == "cancelled" and offer["done"] == 40 and offer["spent"] == 39_040
    assert offer["placed_ts"] == T0 // 1000 and offer["cleared_ts"] == T0 // 1000 + 25
    assert not offer["unobserved"] and state.slots == {}
    (fill,) = changes.fills
    assert (fill["qty"], fill["gp"], fill["gp_known"], fill["basis"]) == (40, 39_040, 1, "exact")


def test_offer_placed_and_collected_between_snapshots_is_an_exact_round_trip():
    state, changes = run(flip())
    (trip,) = changes.trips
    # 11,000 gross less 22 gp tax on each 1,100 gp unit, less the 9,950 paid.
    assert (trip["qty"], trip["cost_gp"], trip["gross_gp"], trip["tax_gp"]) == (
        10,
        9_950,
        11_000,
        220,
    )
    assert trip["profit_gp"] == 830
    assert trip["buy_placed_ts"] == T0 // 1000 and trip["sold_ts"] == T0 // 1000 + 9
    assert state.lots.get(ITEM, []) == []


def test_repricing_is_two_offers_whose_lots_are_sold_oldest_first():
    first, second = Offer(0, "buy", ITEM, 100, 50), Offer(0, "buy", ITEM, 101, 50)
    sell = Offer(1, "sell", ITEM, 110, 40)
    state, changes = run(
        [
            first.placed(0),
            first.fill(5, 20, 2_000),
            first.cancelled(10),
            first.cleared(11),
            second.placed(12),
            second.fill(15, 30, 3_030),
            sell.placed(20),
            sell.fill(25, 40, 4_400),
        ]
    )
    assert len(changes.offers) == 3
    assert [(t["qty"], t["cost_gp"], t["buy_offer_id"]) for t in changes.trips] == [
        (20, 2_000, 1),
        (20, 2_020, 5),
    ]
    assert lots(state, ITEM) == [(10, 1_010)]
    assert sum(t["gross_gp"] for t in changes.trips) == 4_400


def test_fills_while_logged_out_are_bounded_by_the_logout():
    buy = Offer(2, "buy", ITEM, 1000, 100)
    since = T0 + 60_000
    state, changes = run(
        [
            buy.placed(0),
            {"t": since, "type": "logout"},
            {"t": T0 + 3_600_000, "type": "login"},
            buy.fill(3_601, 70, 69_300, offline=True, since=since),
        ]
    )
    (fill,) = changes.fills
    assert (fill["basis"], fill["low_ts"], fill["ts"]) == (
        "offline",
        since // 1000,
        T0 // 1000 + 3_601,
    )
    assert lots(state, ITEM) == [(70, 69_300)]


def test_counters_that_moved_without_a_fill_event_become_an_exact_gap_fill():
    buy = Offer(0, "buy", ITEM, 1000, 100)
    events = [buy.placed(0), buy.fill(5, 10, 10_000)]
    buy.done, buy.spent = 30, 29_800  # a missed fill of 20 units for 19,800 gp
    events.append(buy.fill(9, 5, 4_950))
    state, changes = run(events)
    assert [(f["basis"], f["qty"], f["gp"], f["low_ts"]) for f in changes.fills] == [
        ("exact", 10, 10_000, None),
        ("gap", 20, 19_800, T0 // 1000 + 5),
        ("exact", 5, 4_950, None),
    ]
    assert sum(qty for qty, _ in lots(state, ITEM)) == 35


def test_sale_without_a_logged_buy_has_unknown_cost_but_known_proceeds():
    sell = Offer(4, "sell", OTHER, 144_000, 2)
    state, changes = run([sell.placed(0), sell.fill(3, 2, 288_000)])
    (trip,) = changes.trips
    assert trip["lot_id"] is None and trip["cost_gp"] is None and trip["profit_gp"] is None
    assert (trip["gross_gp"], trip["tax_gp"]) == (288_000, 2 * 2_880)


def test_bond_trade_preserves_cash_flows_with_unknown_conversion_cost():
    _, changes = run(
        flip(
            item=13190,
            qty=1,
            buy_price=9_000_000,
            buy_gp=9_000_000,
            sell_price=9_100_000,
            sell_gp=9_100_000,
        )
    )
    (trip,) = changes.trips
    assert (trip["qty"], trip["cost_gp"], trip["gross_gp"], trip["tax_gp"]) == (
        1,
        9_000_000,
        9_100_000,
        0,
    )
    assert trip["lot_id"] is not None and trip["profit_gp"] is None


def test_tax_follows_the_project_helper_including_untaxed_cheap_items():
    for price, exempt_item, unit_tax in ((49, CHEAP, 0), (50, CHEAP, 1), (1_000, EXEMPT, 0)):
        _, changes = run(
            flip(
                buy_price=price,
                buy_gp=10 * price,
                sell_price=price,
                sell_gp=10 * price,
                item=exempt_item,
            )
        )
        (trip,) = changes.trips
        assert trip["tax_gp"] == 10 * unit_tax
        assert trip["profit_gp"] == -10 * unit_tax
    # Units filled at mixed prices are taxed on their average: 10 units for 10,505 gp average
    # 1,051 (rounded half up), taxed 21 each.
    _, changes = run(flip(sell_price=1_050, sell_gp=10_505))
    assert changes.trips[0]["tax_gp"] == 210


def test_units_bought_after_a_sell_offer_was_listed_are_not_what_it_sold():
    sell, buy = Offer(1, "sell", ITEM, 1_100, 5), Offer(0, "buy", ITEM, 1_000, 5)
    state, changes = run(
        [sell.placed(0), buy.placed(1), buy.fill(2, 5, 5_000), sell.fill(3, 5, 5_500)]
    )
    assert [t["lot_id"] for t in changes.trips] == [None]
    assert lots(state, ITEM) == [(5, 5_000)]


def test_opening_balance_keeps_bought_units_and_ignores_sales_before_the_log():
    held, selling = Offer(3, "buy", ITEM, 1_385, 7_000), Offer(1, "sell", OTHER, 5_504, 1_700)
    buyer = Offer(0, "sell", ITEM, 1_451, 700)
    state, changes = run(
        [
            {"t": T0, "type": "start"},
            selling.baseline(0, 375, 2_064_000),
            held.baseline(0, 653, 904_405),
            selling.fill(8, 10, 55_040),
            buyer.placed(9),
            buyer.fill(10, 700, 1_015_700),
        ]
    )
    opening = [f for f in changes.fills if f["basis"] == "opening"]
    assert [(f["qty"], f["gp"]) for f in opening] == [(653, 904_405)]
    # The brew sale before the log is not a trade; its later fill is, with no known buy.
    brew = [t for t in changes.trips if t["item_id"] == OTHER]
    assert [(t["qty"], t["lot_id"]) for t in brew] == [(10, None)]
    # The opening lot backs the first 653 units sold; the rest has no known buy.
    papaya = [(t["qty"], t["cost_gp"]) for t in changes.trips if t["item_id"] == ITEM]
    assert papaya == [(653, 904_405), (47, None)]
    offers = {o["item_id"]: o for o in changes.offers.values() if o["opening"]}
    assert offers[OTHER]["done_before"] == 375 and offers[OTHER]["placed_ts"] is None
    assert state.lots.get(ITEM, []) == []


def test_a_restart_turns_fills_missed_while_the_plugin_was_down_into_gap_fills():
    buy = Offer(5, "buy", ITEM, 1_000, 100)
    events = [{"t": T0, "type": "start"}, buy.placed(1), buy.fill(2, 10, 10_000)]
    events.append({"t": T0 + 100_000, "type": "start"})
    events.append(buy.baseline(101, 25, 24_850))
    state, changes = run(events)
    assert [(f["basis"], f["qty"], f["gp"], f["low_ts"]) for f in changes.fills] == [
        ("exact", 10, 10_000, None),
        ("gap", 15, 14_850, T0 // 1000 + 2),
    ]
    assert len(changes.offers) == 1 and state.slots[5]["done"] == 25


def test_an_offer_gone_from_its_slot_unobserved_is_flagged():
    sell = Offer(0, "sell", ITEM, 1_020, 4_000)
    state, changes = run(
        [sell.placed(0), sell.cleared(60, offline=True, since=T0 + 30_000, unobserved=True)]
    )
    (row,) = changes.offers.values()
    assert row["unobserved"] == 1 and row["cleared_ts"] == T0 // 1000 + 60 and state.slots == {}
    # A placement over an occupied slot ends the old offer as unobserved too.
    replaced = Offer(2, "buy", ITEM, 1_000, 5)
    _, changes = run([replaced.placed(0), Offer(2, "buy", OTHER, 100, 5).placed(5)])
    assert [o["unobserved"] for o in changes.offers.values()] == [1, 0]


def test_decanting_moves_cost_by_doses_and_keeps_unknown_doses_unknown():
    buy = Offer(0, "buy", STAM4, 1_000, 10)
    events = [buy.placed(0), buy.fill(1, 10, 10_000)]
    # Noted ids (item id + 1), as the decanter reports them: 40 doses -> 13 x (3) + 1 x (1).
    events.append(
        {
            "t": T0 + 10_000,
            "type": "decant",
            "doses": 40,
            "from": [{"id": STAM4 + 1, "quantity": 10}],
            "to": [{"id": STAM3 + 1, "quantity": 13}, {"id": STAM1 + 1, "quantity": 1}],
        }
    )
    state, _ = run(events)
    assert lots(state, STAM4) == []
    assert lots(state, STAM3) == [(13, 9_750)] and lots(state, STAM1) == [(1, 250)]
    # Back to (4): 12 x (3) of known cost and 4 x (1) of which only one has a logged cost.
    _, _ = run(
        [
            {
                "t": T0 + 20_000,
                "type": "decant",
                "doses": 40,
                "from": [{"id": STAM3 + 1, "quantity": 12}, {"id": STAM1 + 1, "quantity": 4}],
                "to": [{"id": STAM4 + 1, "quantity": 10}],
            }
        ],
        state,
    )
    # 37 known doses for 9,250 gp fill 9 whole potions; the 10th mixes in unknown doses, so it
    # stays unknown and the nine fully known units carry just their own 9,000 gp.
    assert lots(state, STAM4) == [(9, 9_000), (1, None)]
    assert lots(state, STAM3) == [(1, 750)] and lots(state, STAM1) == []


def test_decants_record_their_lot_moves_for_past_holdings():
    buy = Offer(0, "buy", STAM4, 1_000, 10)
    first = {
        "t": T0 + 10_000,
        "type": "decant",
        "doses": 40,
        "from": [{"id": STAM4 + 1, "quantity": 10}],
        "to": [{"id": STAM3 + 1, "quantity": 13}, {"id": STAM1 + 1, "quantity": 1}],
    }
    back = {
        "t": T0 + 20_000,
        "type": "decant",
        "doses": 40,
        "from": [{"id": STAM3 + 1, "quantity": 12}, {"id": STAM1 + 1, "quantity": 4}],
        "to": [{"id": STAM4 + 1, "quantity": 10}],
    }
    _, changes = run([buy.placed(0), buy.fill(1, 10, 10_000), first, back])
    moves = [
        (d["event_id"], d["seq"], d["kind"], d["item_id"], d["qty"], d["cost_gp"])
        for d in changes.decants
    ]
    assert moves == [
        (3, 0, "consumed", STAM4, 10, 10_000),
        (3, 1, "created", STAM3, 13, 9_750),
        (3, 2, "created", STAM1, 1, 250),
        # Three of the four (1)s had no lot: nothing to consume for them.
        (4, 0, "consumed", STAM3, 12, 9_000),
        (4, 1, "consumed", STAM1, 1, 250),
        (4, 2, "created", STAM4, 9, 9_000),
        (4, 3, "created", STAM4, 1, None),
    ]
    # Every move names its lot and the buy offer the cost came from.
    assert {d["buy_offer_id"] for d in changes.decants} == {1}
    assert all(d["ts"] == T0 // 1000 + (10 if d["event_id"] == 3 else 20) for d in changes.decants)


def decant(t, doses, inputs, outputs):
    return {
        "t": T0 + t * 1000,
        "type": "decant",
        "doses": doses,
        "from": [{"id": i + 1, "quantity": q} for i, q in inputs],
        "to": [{"id": i + 1, "quantity": q} for i, q in outputs],
    }


def test_a_decant_conserves_known_cost_exactly_whatever_mixes_with_unknown_doses():
    def run_case(bought, unknown, outputs):
        """`bought` (item, units) bought at 1,999 gp each (an odd total, for rounding), plus
        `unknown` (item, units) of unknown cost (sold in from outside the log), decanted together
        into `outputs`."""
        item, units = bought
        buy = Offer(0, "buy", item, 2_000, units)
        per = {STAM4: 4, STAM3: 3, STAM1: 1}
        doses = per[item] * units + per[unknown[0]] * unknown[1]
        state, changes = run(
            [
                buy.placed(0),
                buy.fill(1, units, 1_999 * units),
                decant(10, doses, [bought] + [unknown] * bool(unknown[1]), outputs),
            ]
        )
        moves = changes.decants
        cost_in = sum(m["cost_gp"] for m in moves if m["kind"] == "consumed" and m["cost_gp"])
        cost_out = sum(m["cost_gp"] for m in moves if m["kind"] == "created" and m["cost_gp"])
        held = sum(c for i in (STAM4, STAM3, STAM1) for _, c in lots(state, i) if c is not None)
        partial = sum(lot.get("partial_cost", 0) for item in state.lots.values() for lot in item)
        assert cost_out == held
        assert cost_in == held + partial == 1_999 * units
        assert all(isinstance(m["cost_gp"], int) for m in moves if m["cost_gp"] is not None)
        return state

    run_case((STAM4, 10), (STAM1, 0), [(STAM3, 13), (STAM1, 1)])  # all known
    # 3 known (4)s and 2 unknown (1)s into (3)s and (1)s: 4 whole known (3)s, the known doses
    # use up, and the (1)s stay unknown.
    state = run_case((STAM4, 3), (STAM1, 2), [(STAM3, 4), (STAM1, 2)])
    assert lots(state, STAM3) == [(4, 5_997)] and lots(state, STAM1) == [(2, None)]
    # One known (4) and 2 unknown (1)s into two (3)s: one whole known (3); the known dose left
    # stays in a mixed (3) and does not change the known unit's cost.
    state = run_case((STAM4, 1), (STAM1, 2), [(STAM3, 2)])
    assert lots(state, STAM3) == [(1, 1_499), (1, None)]
    # Two known (1)s and 6 unknown into (4)s: the known doses fill no whole (4), so the first
    # unit carries their partial basis without claiming its total cost is known.
    state = run_case((STAM1, 2), (STAM1, 6), [(STAM4, 2)])
    assert lots(state, STAM4) == [(1, None), (1, None)]


def test_selling_a_mixed_decant_claims_no_profit_but_redecanting_recovers_its_known_doses():
    buy = Offer(0, "buy", STAM1, 100, 1)
    state, _ = run(
        [
            buy.placed(0),
            buy.fill(1, 1, 100),
            decant(10, 4, [(STAM1, 4)], [(STAM4, 1)]),
        ]
    )
    sell = Offer(1, "sell", STAM4, 1_000, 1)
    _, sale = run(
        [sell.placed(11), sell.fill(12, 1, 1_000)],
        State.from_dict(json.loads(json.dumps(state.to_dict()))),
    )
    assert sale.trips[0]["gross_gp"] == 1_000
    assert sale.trips[0]["cost_gp"] is None and sale.trips[0]["profit_gp"] is None

    # The 100 gp survives serialization and can price one dose after splitting back into (1)s.
    state, _ = run([decant(11, 4, [(STAM4, 1)], [(STAM1, 4)])], state)
    assert lots(state, STAM1) == [(1, 100), (3, None)]


def test_a_decant_that_does_not_add_up_changes_nothing():
    buy = Offer(0, "buy", STAM4, 1_000, 10)
    bad = {
        "t": T0 + 10_000,
        "type": "decant",
        "doses": 41,
        "from": [{"id": STAM4 + 1, "quantity": 10}],
        "to": [{"id": STAM3 + 1, "quantity": 13}, {"id": STAM1 + 1, "quantity": 1}],
    }
    state, _ = run([buy.placed(0), buy.fill(1, 10, 10_000), bad])
    assert lots(state, STAM4) == [(10, 10_000)] and state.notes == {"decant_unreadable": 1}
    assert (
        event_ledger.ge_item(STAM4 + 1, NAMES) == STAM4 and event_ledger.ge_item(1, NAMES) is None
    )


def forget(t_s, qty, item=ITEM):
    return (None, {"type": "forget", "t": T0 + int(t_s * 1000), "itemId": item, "qty": qty})


def test_forgetting_drops_units_after_what_an_open_sell_lists_with_no_profit_or_loss():
    first, second = Offer(0, "buy", ITEM, 1_000, 10), Offer(2, "buy", ITEM, 1_020, 5)
    sell = Offer(1, "sell", ITEM, 1_100, 4)
    state, _ = run(
        [
            first.placed(0),
            first.fill(1, 10, 10_000),
            first.completed(1),
            first.cleared(2),
            second.placed(3),
            second.fill(4, 5, 5_100),
            second.completed(4),
            second.cleared(5),
            sell.placed(6),
        ]
    )
    last_event_id = state.last_event_id
    changes = fold(state, [forget(7, 8)], CTX)
    # The 4 listed units stay (the oldest), then 6 of the first lot and 2 of the second go.
    assert lots(state, ITEM) == [(4, 4_000), (3, 3_060)]
    assert [(f["qty"], f["cost"]) for f in state.forgotten] == [(6, 6_000), (2, 2_040)]
    assert changes.trips == [] and changes.fills == []
    assert state.last_event_id == last_event_id  # a forget is not a log event
    restored = State.from_dict(json.loads(json.dumps(state.to_dict())))
    assert restored.to_dict() == state.to_dict()
    # The open sell still sells the units it listed, at their cost.
    _, changes = run([sell.fill(8, 4, 4_400)], restored)
    assert [(t["qty"], t["cost_gp"]) for t in changes.trips] == [(4, 4_000)]


def test_a_later_sale_never_pairs_with_forgotten_units():
    buy, sell = Offer(0, "buy", ITEM, 1_000, 10), Offer(1, "sell", ITEM, 1_100, 10)
    state, _ = run([buy.placed(0), buy.fill(1, 10, 10_000), buy.completed(1), buy.cleared(2)])
    fold(state, [forget(3, 12)], CTX)  # two more than the log bought
    assert lots(state, ITEM) == [] and state.notes == {"forget_beyond_lots": 1}
    _, changes = run([sell.placed(4), sell.fill(5, 10, 11_000)], state)
    assert [(t["lot_id"], t["cost_gp"]) for t in changes.trips] == [(None, None)]


def test_folding_in_batches_matches_one_fold_and_state_survives_json():
    events = flip() + flip(buy_gp=9_990, sell_gp=11_100)
    whole, _ = run(events)
    state = State()
    for start in range(0, len(events), 3):
        restored = State.from_dict(json.loads(json.dumps(state.to_dict())))
        fold(restored, ((i + 1, e) for i, e in enumerate(events) if start <= i < start + 3), CTX)
        state = restored
    assert state.to_dict() == whole.to_dict()


# --- linking a buy to the recommendation on screen -------------------------------------------


def shown(shown_s, bid=1_000, rec_id=1, item=ITEM, **extra):
    return {
        "rec_id": rec_id,
        "mode": "flip_now",
        "shown_ts": T0 // 1000 + shown_s,
        "item_id": item,
        "rec_buy_price": bid,
        "rec_sell_price": 1_100,
        "rec_qty": 50,
        "expected_sold_qty": 12.5,
        "liquidity_tier": 2,
        "bid_arm": None,
        "bid_ref": None,
    } | extra


def link(price, rows, *, covered_from=T0 // 1000 - 3_600, placed_s=0):
    return event_ledger.link_buy(ITEM, price, T0 // 1000 + placed_s, rows, covered_from)


def test_a_buy_at_the_shown_bid_links_to_the_recommendation_and_keeps_its_quote():
    got = link(1_005, [shown(-600)])  # 5 gp over a 1,000 bid: within 0.5%
    assert got == {
        "status": "app",
        "rec_id": 1,
        "mode": "flip_now",
        "shown_ts": T0 // 1000 - 600,
        "rec_bid": 1_000,
        "rec_ask": 1_100,
        "rec_qty": 50,
        "expected_sold_qty": 12.5,
        "liquidity_tier": 2,
        "bid_arm": None,
        "bid_ref": None,
        "bid_test": None,
    }
    # 2 gp is always close enough, however cheap the item.
    assert link(12, [shown(-60, bid=10)])["status"] == "app"
    assert link(8, [shown(-60, bid=10)])["status"] == "app"
    # The real case that the old max(1 gp, 0.2%) missed: 3 gp over a 1,272 bid.
    assert link(1_275, [shown(-60, bid=1_272)])["status"] == "app"


def test_a_buy_priced_too_far_from_the_shown_bid_is_an_own_pick():
    assert link(1_006, [shown(-600)]) == {"status": "none"}  # 0.6% above
    assert link(994, [shown(-600)]) == {"status": "none"}  # 0.6% below
    assert link(995, [shown(-600)])["status"] == "app"  # exactly 0.5% below
    assert link(13, [shown(-60, bid=10)]) == {"status": "none"}  # 3 gp above a 10 gp bid
    # 0.5% of 401 is 2.005: 3 gp off is too far, 2 gp is within.
    assert link(404, [shown(-60, bid=401)]) == {"status": "none"}
    assert link(403, [shown(-60, bid=401)])["status"] == "app"


def test_a_recommendation_shown_too_long_before_or_after_placing_does_not_count():
    lookback = event_ledger.LINK_LOOKBACK_S
    assert link(1_000, [shown(-lookback)])["status"] == "app"
    assert link(1_000, [shown(-lookback - 1)]) == {"status": "none"}
    assert link(1_000, [shown(1)]) == {"status": "none"}  # shown after the buy was placed
    assert link(1_000, [shown(-60, item=OTHER)]) == {"status": "none"}


def test_a_buy_never_shown_is_unknown_until_exposures_cover_its_window():
    lookback = event_ledger.LINK_LOOKBACK_S
    start = T0 // 1000 - lookback
    assert link(1_000, [], covered_from=start) == {"status": "none"}
    assert link(1_000, [], covered_from=start + 1) == {"status": "unknown"}
    # A match is a match even before the record is known complete.
    assert link(1_000, [shown(-60)], covered_from=start + 1)["status"] == "app"


def test_the_latest_matching_exposure_wins_then_the_nearer_bid():
    rows = [shown(-900, rec_id=1), shown(-300, bid=1_001, rec_id=2), shown(-300, rec_id=3)]
    assert link(1_000, rows)["rec_id"] == 3


def test_a_buy_at_an_earlier_rows_exact_bid_links_to_that_row_and_its_test_arm():
    # 10:59 a join row bid 1,000; at 11:00 the hour turned and a +1 gp row bid 1,001 showed.
    rows = [
        shown(-120, rec_id=1, bid_arm="join", bid_ref=1_000.2),
        shown(-30, bid=1_001, rec_id=2, bid_arm="plus1", bid_ref=1_000.2),
    ]
    got = link(1_000, rows)
    assert (got["rec_id"], got["rec_bid"]) == (1, 1_000)
    assert (got["bid_arm"], got["bid_ref"], got["bid_test"]) == ("join", 1_000.2, 1)
    # At 1,001 it is the +1 gp row's buy.
    assert (link(1_001, rows)["rec_id"], link(1_001, rows)["bid_arm"]) == (2, "plus1")
    # Typed 1,002: an app pick, not a test buy.
    assert (link(1_002, rows)["status"], link(1_002, rows)["bid_test"]) == ("app", 0)


def test_two_arms_showing_the_same_price_leave_a_buy_out_of_the_test():
    # join at P 1,000.2 and, after the hour turned and P fell, +1 gp at P 999.4: both bid 1,000.
    rows = [
        shown(-120, rec_id=1, bid_arm="join", bid_ref=1_000.2),
        shown(-30, rec_id=2, bid_arm="plus1", bid_ref=999.4),
    ]
    got = link(1_000, rows)
    assert (got["status"], got["rec_id"], got["bid_test"]) == ("app", 2, 0)
    # A copy of the row outside the test (an idea at the same bid) does not make it ambiguous.
    rows = [shown(-30, rec_id=1), shown(-30, rec_id=2, bid_arm="plus1", bid_ref=999.4)]
    got = link(1_000, rows)
    assert (got["rec_id"], got["bid_arm"], got["bid_test"]) == (1, "plus1", 1)


def two_pcs():
    """A buy of 100: forty units seen by PC A, the other sixty by PC B, then A logs in again."""
    order = Offer(0, "buy", ITEM, 100, 100)
    away = {"offline": True, "since": T0 + 500_000}
    a = [order.placed(1_000), order.fill(2_000, 40, 4_000)]
    b = [
        {**order.event("placed", 9_000), **away},
        {**order.event("fill", 9_000, qty=40, gp=4_000), **away},
        order.fill(9_500, 60, 6_000),
        order.completed(9_500),
        order.cleared(9_600),
    ]
    stale = {**b[0], "type": "cleared", "t": T0 + 20_000_000, "unobserved": True}
    return a + b + [stale]


def test_an_order_seen_by_two_pcs_is_bought_once():
    state, changes = run(two_pcs())
    assert len(changes.offers) == 1
    assert sum(fill["qty"] for fill in changes.fills) == 100
    assert lots(state, ITEM) == [(40, 4_000), (60, 6_000)]


def test_what_another_pc_reports_does_not_move_a_known_end():
    order = Offer(0, "buy", ITEM, 100, 100)
    a = [order.placed(1_000), order.fill(2_000, 100, 10_000), order.completed(2_000)]
    away = {"offline": True, "since": T0 + 500_000}
    b = [{**order.event(kind, 30_000), **away} for kind in ("placed", "completed")]
    _, changes = run(a + b)
    assert changes.offers[1]["ended_ts"] == (T0 + 2_000_000) // 1000


def test_a_merged_sighting_does_not_leave_a_finished_buy_waiting():
    conn = db.connect(":memory:")
    db.migrate(conn)
    conn.execute("INSERT INTO items(item_id,name,members,updated_at) VALUES (?,'x',1,0)", (ITEM,))
    order = Offer(0, "buy", ITEM, 100, 100)
    events = [order.placed(0)]
    events.append({**order.event("placed", 9_000), "offline": True, "since": T0})
    events += [order.fill(9_100, 100, 10_000), order.completed(9_100), order.cleared(9_110)]
    for e in events:
        conn.execute(
            "INSERT INTO ge_bridge_events(t_ms,type,slot,body,received_at) VALUES (?,?,0,?,?)",
            (e["t"], e["type"], json.dumps(e), e["t"] // 1000),
        )
    now = T0 // 1000
    conn.executemany(
        "INSERT INTO ge_bridge_buy_slots(slot,episode,state,item_id,price,qty,filled,spent,"
        "source_at,detected_at) VALUES (?,1,'EMPTY',0,0,0,0,0,?,?)",
        [(slot, now + 8_000, now + 8_000) for slot in range(8)],
    )
    conn.commit()
    ge_events.rebuild(conn)
    snapshot = {
        "saved_at": now + 9_500,
        "inventory_loaded": True,
        "logged_in": True,
        "ge_loaded": False,
        "slots": [],
    }
    waiting = ge_events.unconfirmed_buys(conn, snapshot, now + 9_600)
    assert waiting.items == set()
    assert 0 in waiting.changed


def test_a_state_keeps_its_new_fields_and_one_without_them_still_loads():
    state, _ = run(two_pcs()[:2])
    stored = json.loads(json.dumps(state.to_dict()))
    assert State.from_dict(stored) == state
    del stored["rules"], stored["stale"], stored["slots"]["0"]["seen_t"]
    old = State.from_dict(stored)
    assert (old.rules, old.stale) == (0, {})
