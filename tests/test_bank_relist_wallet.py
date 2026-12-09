import sqlite3

import pytest

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import bank_relist_wallet as bank  # noqa: E402
from ml import potion_wallet as base  # noqa: E402
from ml.selloff_execution import Bar, Side  # noqa: E402

TS = base.START + 30
ITEM = 2434
SIBLING = 139
KEY = ("group", 139)


def receipts():
    return {u: u + 315 for u in range(base.START - 86400, base.START + 86400, 300)}


def place(w, bars, seen):
    t = base.Ticket(TS, ITEM, 100, 150, 6)
    events = base.legs(t, bars, seen, exempt=False, patient=False, bank_at_short=True)
    w.place(t, KEY, 6, True, events)


def test_bank_release_opens_slot_without_providing_sale_cash_or_filling_during_cooldown():
    w = bank.BankWallet(capital=800, slots=1)
    seen = receipts()
    b = base.START
    bars = {
        (ITEM, b + 300): Bar(low=Side(95, 12)),
        (ITEM, b + 7500): Bar(low=Side(75, 12), high=Side(150, 12)),
    }
    place(w, bars, seen)
    assert w.state(TS + 7199)[:4] == (200, 0, 600, 0)
    state = w.state(TS + 7200)
    assert state[:4] == (200, 0, 600, 1)
    assert SIBLING in state[4] and state[5][0][3] == 6
    assert w.orders[0]["released"] == TS + 7200
    assert not w.eligible(TS + 8999)
    with pytest.raises(ValueError, match="cooled"):
        w.relist(TS + 8999, w.parked[ITEM], None, bars, seen, set())
    # The attractive public trade happened during the mandatory unlisted period.
    lot = w.eligible(TS + 9000)[0]
    w.relist(TS + 9000, lot, None, bars, seen, set())
    assert w.state(TS + 10800)[:4] == (200, 0, 600, 1)
    assert len(w.debits) == 1
    assert w.eligible(TS + 10800) == []
    with sqlite3.connect(":memory:") as conn:
        conn.execute("CREATE TABLE bucket_5m(item_id,ts,avg_low,low_vol,avg_high,high_vol)")
        result = base.value(w, conn, seen, set(), final=TS + 10800)
    assert result["all"]["orders"] == 2 and result["all"]["filled"] == 1


def test_partial_relist_returns_original_basis_and_waits_for_receipt_before_new_attempt():
    w = bank.BankWallet(capital=800, slots=1)
    b = base.START
    bars = {
        (ITEM, b + 300): Bar(low=Side(100, 12)),
        (ITEM, b + 9300): Bar(high=Side(149, 100)),
        (ITEM, b + 9600): Bar(high=Side(150, 4)),
        (ITEM, b + 12600): Bar(high=Side(160, 20)),
        (ITEM, b + 12900): Bar(high=Side(160, 8)),
    }
    seen = receipts()
    # The last complete interval has a delayed proof; ownership cannot be transferred early.
    seen[b + 10500] = TS + 10800 + 60
    place(w, bars, seen)
    w.advance(TS + 9000)
    lot = w.eligible(TS + 9000)[0]
    w.relist(TS + 9000, lot, None, bars, seen, set())
    assert w.state(TS + 10800)[:4] == (494, 0, 400, 0)
    assert w.state(TS + 10861)[:4] == (494, 0, 400, 1)
    assert w.stock[ITEM] == {"units": 4, "cost": 400}
    assert not w.eligible(TS + 12660)
    # First high print after that wait started before this issue clock.
    lot2 = w.eligible(TS + 12661)[0]
    w.relist(TS + 12661, lot2, None, bars, seen, set())
    assert w.state(b + 13215)[0] == 494
    assert w.state(b + 13216)[:4] == (1082, 0, 0, 1)
    assert not w.stock and not w.parked and len(w.banked_lots) == 1
    assert sum(o["proceeds"] - o["sold"] * o["bid"] for o in w.orders) == 282
    assert len(w.debits) == 1


def test_repriced_residual_keeps_original_ask_and_basis_for_its_next_decision():
    from ml.bank_reprice_grade import grade_wallet

    w = bank.BankWallet(capital=800, slots=1)
    seen = receipts()
    b = base.START
    bars = {
        (ITEM, b + 300): Bar(low=Side(100, 12)),
        (ITEM, b + 9300): Bar(high=Side(145, 4)),
        (ITEM, b + 12900): Bar(high=Side(180, 8)),
    }
    place(w, bars, seen)
    w.advance(TS + 9000)
    lot = w.eligible(TS + 9000)[0]
    w.relist(TS + 9000, lot, 1, bars, seen, set(), chosen_ask=140)
    assert w.state(b + 9615)[:4] == (200, 0, 600, 0)
    assert w.state(b + 9616)[:4] == (476, 0, 400, 0)
    w.advance(TS + 12600)
    again = w.eligible(TS + 12600)[0]
    assert again[1:5] == (TS, ITEM, 100, 150)
    assert w.stock[ITEM] == {"units": 4, "cost": 400}
    w.relist(TS + 12600, again, 1, bars, seen, set(), chosen_ask=160)
    assert w.state(b + 13216)[:4] == (1104, 0, 0, 1)
    assert [(o["original_ask"], o["ask"], o["sold"]) for o in w.orders[1:]] == [
        (150, 140, 2),
        (150, 160, 4),
    ]
    assert len(w.debits) == 1
    summary = dict(
        arm="learned_price",
        capital_gp=800,
        result=dict(cash_gp=1104, ending_marked_gp=1104, marked_gain_gp=304, relist_attempts=2),
    )
    trace = dict(orders=w.orders, stock={})
    gain, directions, potion = grade_wallet(summary, trace)
    assert gain == {ITEM: 304} and directions == {"raised": 1, "same": 0, "lowered": 1}
    assert potion == dict(
        new_bids=1, new_bids_filled=1, relist_attempts=2, repriced_attempts=2, marked_gp=304
    )
    w.orders[-1]["original_ask"] = 140
    with pytest.raises(ValueError, match="reference price"):
        grade_wallet(summary, trace)


def test_bank_uses_real_empty_slot_and_never_charges_a_second_buy_limit():
    w = bank.BankWallet(capital=800, slots=1)
    b = base.START
    seen = receipts()
    bars = {(ITEM, b + 300): Bar(low=Side(100, 12))}
    place(w, bars, seen)
    w.advance(TS + 7200)
    with pytest.raises(ValueError, match="conflicting"):
        w.place(base.Ticket(TS + 7200, SIBLING, 1, 2, 1), KEY, 30, True, [])
    replacement = base.Ticket(TS + 7200, 556, 10, 20, 20)
    w.place(
        replacement,
        ("item", 556),
        40,
        False,
        [
            base.Leg(TS + 10800, TS + 10800, "refund", 0, 200),
            base.Leg(TS + 10800, TS + 10800, "release", 0, 0),
        ],
    )
    assert w.state(TS + 9000)[:4] == (0, 200, 600, 0)
    assert w.choose(TS + 9000, "bank_fifo", None, {}, seen, set()) == (None, None)
    with pytest.raises(ValueError, match="available slot"):
        w.relist(TS + 9000, w.parked[ITEM], None, bars, seen, set())


def test_equity_marks_only_available_public_prints_and_accounts_for_pending_units():
    with sqlite3.connect(":memory:") as conn:
        tape = bank.MarketTape(conn, base.START, base.START + 86400, receipts())
        now = TS + 1800
        old = base.START + 900
        latest = base.START + 1500
        tape.receipts[latest] = now
        tape.records[(ITEM, old)] = Bar(low=Side(80, 10))
        tape.records[(ITEM, latest)] = Bar(low=Side(155, 15))
        w = bank.BankWallet(capital=800, slots=1)
        place(w, {(ITEM, base.START + 300): Bar(low=Side(90, 12))}, receipts())
        w.advance(now)
        assert bank.equity(w, tape, now, set())["equity_gp"] == 200 + 6 * 79
        assert (ITEM, latest) not in tape.prior([ITEM], now)
        # Later strong prices cap at purchase cost.
        assert bank.equity(w, tape, now + 1, set())["equity_gp"] == 800


def test_scores_prioritize_positive_supported_lots_with_fifo_ties_and_abstention():
    from ml.bank_relist_model import FEATURES, SCHEMA

    w = bank.BankWallet()
    seen = receipts()
    ts = TS + 10800
    for i, qty in [(1, 10), (2, 5), (3, 10)]:
        w._bank(
            dict(
                ts=TS - i, item_id=i, bid=100, ask=150, units=qty, family=("item", i), potion=False
            ),
            ts - 3600,
        )
    # Equal GP forecasts choose the FIFO tuple's earlier original placement.
    model = dict(
        schema=SCHEMA,
        features=list(FEATURES),
        cutoff=base.START - 3600,
        center=[0] * len(FEATURES),
        scale=[1] * len(FEATURES),
        coef=[0] * len(FEATURES),
        intercept=0.5,
    )
    u = base.START + 10200
    records = {(i, u): Bar(low=Side(95, 4), high=Side(160, 6)) for i in [1, 2]}
    lot, score = w.choose(ts, "bank_model", model, records, seen, set())
    assert lot[2] == 1 and score > 0
    records[3, u] = records[1, u]
    assert w.choose(ts, "bank_model", model, records, seen, set())[0][2] == 3
    assert w.choose(ts, "bank_model", model | {"intercept": 0}, records, seen, set()) == (
        None,
        None,
    )
    assert w.choose(ts, "recent_flow", None, {}, seen, set()) == (None, None)
    assert w.choose(ts, "recent_flow", None, records, seen, set())[0][2] == 3
    for arm in bank.PRICE_ARMS:
        assert w.choose(ts, arm, None, records, seen, set()) == w.choose(
            ts, "recent_flow", None, records, seen, set()
        )


def test_catalogue_includes_only_metadata_known_before_its_use():
    with sqlite3.connect(":memory:") as conn:
        conn.execute("create table items(item_id,name,updated_at)")
        for dose in range(1, 5):
            conn.execute(
                "insert into items values(?,?,?)", (dose, f"Prayer potion({dose})", TS - 1)
            )
        assert bank.active_potions(conn, TS) == {1, 2, 3, 4}
        conn.execute("insert into items values(?,?,?)", (9, "unpublished", TS))
        with pytest.raises(ValueError, match="predecision"):
            bank.active_potions(conn, TS)
