"""Buy now with every GE slot taken (next-up picks), and which flags earn a chip on a row."""

from dataclasses import replace

import trade_fixture as t

from ge_advisor import ge_bridge
from ge_advisor.engine.max_order import top_offers

UPDATE = "weekly update window"
UNSTABLE = "spread not persistent (8/12 buckets)"


def full_slots(conn, slots, cash):
    """A fresh GE Bridge snapshot with all 8 slots taken and `cash` coins carried."""
    payload = t.bridge_snapshot(t.NOW - 30, dict(enumerate(slots)))
    payload["inventory_cash"] = cash
    ge_bridge.save(conn, payload, t.NOW - 30)


def buy_section(page):
    return page.split('id="buy"', 1)[1].split("</section>", 1)[0]


def exposures(conn, panel=None):
    """Exposures of rows recorded as before DECISIONS 189, or of record-only rows of `panel`."""
    return conn.execute(
        "SELECT count(*) FROM recommendation_exposures JOIN screener_recommendations "
        "USING (rec_id) WHERE record_only IS ? AND (? IS NULL OR shown_json ->> 'panel' = ?)",
        (None if panel is None else 1, panel, panel),
    ).fetchone()[0]


# 7 x 100,000 gp of bonds and one 40,040 gp offer; 30,000 gp carried.
BONDS = [("BUYING", t.BOND, 10, 10_000, 0, 0)] * 7


def slot(state, price, qty, index=0):
    return dict(
        slot=index, state=state, item_id=1, price=price, qty=qty, filled=0, spent=0, seen=True
    )


def snapshot(*slots, fresh=True):
    return {"fresh": fresh, "ge_loaded": True, "slots": list(slots)}


def pick(item_id, rank_ep=10, **fields):
    return replace(t.cand(item_id=item_id), numbers={"rank_ep": rank_ep}, **fields)


def test_top_offers_take_passed_sized_positive_picks_one_per_family():
    picks = [
        pick(1, 30),
        pick(2, 50, buy_limit_group=9),
        pick(3, 40, buy_limit_group=9),  # same family as 2
        pick(4, 60, qty=0),
        pick(5, 70, passed=False, reasons=("buy already active for this item",)),
        pick(6, 0),
    ]
    assert [p.item_id for p in top_offers(picks, 3)] == [2, 1]
    assert [p.item_id for p in top_offers(picks, 1)] == [2]


def rows(*flag_sets):
    return [{"flags": flags} for flags in flag_sets]


SELLERS = "sellers dominated the last hour (60% of units traded were instant-sells)"
EDGE = "margin under one 15-minute price move (0.8% margin, 1.3% typical move)"


DEATH = 560
