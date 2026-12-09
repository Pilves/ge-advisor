import sqlite3
from contextlib import closing

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ge_advisor import db  # noqa: E402
from ge_advisor.config import Config  # noqa: E402
from ml import potion_patience_labels as labels  # noqa: E402
from ml.selloff_execution import Bar, Side  # noqa: E402

BASE = 1794441600
T = BASE + 30
ITEM = 999901
END = T + labels.HORIZON


def ticket(**values):
    return pd.DataFrame([dict(ts=T, item_id=ITEM, rank=1, bid=100, ask=130, qty=8) | values])


def receipts():
    return {start: start + 315 for start in range(BASE, END, 300)}


def settle(bars, *, fetches=None, cutoff=END + 1000, backfill=False, exempt=False):
    return labels._settle_clock(
        ticket(),
        {(ITEM, BASE + offset): bar for offset, bar in bars.items()},
        receipts() if fetches is None else fetches,
        cutoff,
        backfill,
        {ITEM} if exempt else set(),
    )[0]


def test_half_volume_same_buy_no_same_bar_sale_and_common_mark():
    bars = {
        0: Bar(Side(20, 120), Side(200, 120)),  # issue is 30s into this bar
        300: Bar(Side(99, 9), Side(200, 32)),
        600: Bar(Side(100, 7)),
        1500: Bar(Side(100, 3)),
        1800: Bar(high=Side(200, 32)),  # purchase finished at 1800, ask ready at 1830
        2100: Bar(high=Side(135, 4)),
        7200: Bar(low=Side(10, 40)),  # straddles the cancellation at 7230
        7500: Bar(low=Side(72.8, 5)),  # two units crossed at 72, net 71 each
        9300: Bar(high=Side(150, 4)),
        28500: Bar(low=Side(81.9, 4)),  # common after-tax mark of 80 per held unit
    }
    out = settle(bars)
    assert out["ok"] and out["bought"] == 8 and out["bid_released_at"] == BASE + 1800
    assert (out["ask_sold_short"], out["liquidated_short"], out["held_short"]) == (2, 2, 4)
    assert (out["ask_sold_patient"], out["liquidated_patient"], out["held_patient"]) == (4, 0, 4)
    assert (out["marked_gp_short"], out["marked_gp_patient"]) == (-82, 32)
    assert (out["realized_gp_short"], out["cash_gp_short"]) == (-2, -402)
    assert out["occupied_hours_short"] == 2.5 and out["occupied_hours_patient"] == 8
    assert out["mark_bar_ts"] == BASE + 28500 and out["mark_unit_gp"] == 80
    untaxed = settle(bars, exempt=True)
    assert untaxed["mark_unit_gp"] == 81 and untaxed["realized_gp_short"] == 4


def test_partial_bid_sells_only_after_timeout_and_early_sales_release_slot():
    bars = {
        300: Bar(Side(100, 5)),  # two units acquired, partial bid waits to 1830
        900: Bar(high=Side(130, 100)),
        1800: Bar(high=Side(130, 100)),
        2100: Bar(high=Side(130, 4)),
        28500: Bar(low=Side(150, 9)),  # profitable mark capped at cost
    }
    out = settle(bars)
    assert out["bought"] == 2 and out["bid_released_at"] == T + 1800
    assert out["occupied_hours_short"] == out["occupied_hours_patient"] == (2400 - 30) / 3600
    assert out["realized_gp_short"] == out["marked_gp_patient"] == 56
    assert out["mark_unit_gp"] == 100
    nofill = settle({28500: bars[28500]})
    assert nofill["ok"] and nofill["bought"] == nofill["marked_gp_patient"] == 0
    assert nofill["occupied_hours_short"] == nofill["occupied_hours_patient"] == 0.5
    assert settle({})["censor_reason"] == "missing_terminal_mark"


def test_reconstructed_marks_require_real_receipts_for_training_and_live_marks_at_terminal():
    bars = {28500: Bar(low=Side(90, 50))}
    actual = receipts()
    actual[BASE + 28500] = END
    assert settle(bars, fetches=actual)["censor_reason"] == "missing_terminal_mark"
    actual[BASE + 28500] = END + 48
    old = settle(bars, fetches=actual, backfill=True)
    assert old["mark_known_at"] < END < old["mark_receipt_at"] == old["known_at"]
    assert old["receipt_mode"] == "r59_backfill_then_recorded"
    del actual[BASE + 600]
    gap = settle(bars, fetches=actual, backfill=True)
    assert not gap["ok"] and gap["missing_buckets"] == 1
    assert gap["censor_reason"] == "missing_or_suspect_receipt"
    assert settle(bars, cutoff=END)["censor_reason"] == "horizon_at_or_after_cutoff"


def test_recorded_coverage_rejects_bad_partial_revised_early_and_late_receipts(tmp_path):
    market = tmp_path / "market.db"
    db.initialize_storage(Config(db_path=market))
    with closing(sqlite3.connect(market)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        rows = [("5m", t, r, 200, 100, 0) for t, r in receipts().items()]
        conn.executemany("INSERT INTO fetch_log VALUES (?,?,?,?,?,?)", rows)
        conn.execute("UPDATE fetch_log SET http_status=503 WHERE ts=?", (BASE + 300,))
        conn.execute("UPDATE fetch_log SET revised=1 WHERE ts=?", (BASE + 600,))
        conn.execute("UPDATE fetch_log SET fetched_at=ts+1 WHERE ts=?", (BASE + 900,))
        conn.execute("UPDATE fetch_log SET fetched_at=? WHERE ts=?", (END + 1000, BASE + 1200))
        conn.execute("UPDATE fetch_log SET n_items=1 WHERE ts=?", (BASE + 6000,))
        conn.commit()
    data = ticket(f5=1.2, f7=0.1, f8=0.01, is_potion=True).rename(
        columns={"rank": "rank_v1", "qty": "qty_S1"}
    )
    out = labels.build(data, market, END + 1000)
    assert out.loc[0, "missing_buckets"] == 5
    assert out.loc[0, "censor_reason"] == "missing_or_suspect_receipt"
    assert pd.isna(out.loc[0, "occupied_hours_short"])
    assert out.loc[0, "qty"] == 8 and out.loc[0, "rank"] == 1 and out.loc[0, "f5"] == 1.2
    with pytest.raises(ValueError, match="Duplicate"):
        labels.build(pd.concat([data, data]), market, END + 1000)
