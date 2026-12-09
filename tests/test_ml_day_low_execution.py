import sqlite3
from contextlib import closing

import pytest

from ge_advisor.config import Config
from ge_advisor.reference_data import load_tax_exempt
from ml import day_low_execution as execution

ISSUE = Config().model_epoch + 72 * execution.HOUR
EXIT = ISSUE + 4 * execution.HOUR
END = EXIT + 6 * execution.BUCKET_5M
ORDINARY = 987654


@pytest.fixture
def market():
    with closing(sqlite3.connect(":memory:")) as con:
        con.execute("CREATE TABLE bucket_5m(ts,item_id,avg_low,low_vol,avg_high,high_vol)")
        con.execute("CREATE INDEX buckets ON bucket_5m(ts,item_id)")
        con.execute("CREATE TABLE fetch_log(endpoint,ts,n_items,fetched_at,http_status,revised)")
        for start in (ISSUE - 1800, ISSUE, EXIT):
            for i in range(6):
                t = start + 300 * i
                con.execute("INSERT INTO fetch_log VALUES ('5m',?,100,?,200,0)", (t, t + 302))
        yield con


def side(con, t, price, volume, item=ORDINARY):
    con.execute("INSERT INTO bucket_5m VALUES (?,?,?,?,999999,9999999)", (t, item, price, volume))


def tape(con):
    return execution.SwingTape(con, END + 60)


def test_windows_integer_limit_and_conservative_trade_side_are_frozen(market):
    side(market, ISSUE, 100.1, 100000)  # Even when this would floor to the bid, it didn't cross.
    side(market, ISSUE + 300, 97.8, 39)
    side(market, ISSUE + 600, 100, 65)
    side(market, EXIT - 300, 500, 100000)
    side(market, EXIT, 110.75, 39)
    side(market, EXIT + 600, 90.2, 51)
    side(market, END, 999, 100000)
    result = tape(market).settle(ISSUE, ORDINARY, 100.75, 7)
    assert (result["bid"], result["qty"], result["bought"], result["sold"]) == (100, 7, 7, 7)
    assert result["entry_fills"] == [(ISSUE + 600, 3), (ISSUE + 900, 4)]
    assert result["status"] == "scored"
    assert result["sale_proceeds_gp"] == 680 and result["tax_gp"] == 10
    assert result["realized_matched_gp"] == result["net_cash_flow_gp"] == -20
    assert (result["inventory_at_cost_gp"], result["reserved_gp"], result["unspent_gp"]) == (
        0,
        700,
        0,
    )
    assert (
        result["buy_minutes"],
        result["exit_minutes"],
        result["offer_minutes"],
        result["reserved_minutes"],
    ) == (15, 15, 30, 255)
    assert result["available_at"] == END + 15


def test_partial_entry_exit_keep_unsold_stock_at_cost_without_realizing_it(market):
    side(market, ISSUE, 98, 29)
    side(market, EXIT + 300, 100, 10)
    side(market, EXIT + 600, 1000, 9)
    r = tape(market).settle(ISSUE, ORDINARY, 100, 10)
    assert r["bought"] == 2 and r["sold"] == 1 and r["inventory"] == 1
    assert (r["inventory_at_cost_gp"], r["unspent_gp"], r["reserved_gp"]) == (100, 800, 1000)
    assert r["net_cash_flow_gp"] == -102 and r["realized_matched_gp"] == -2
    assert r["reserved_minutes"] == 270 and r["offer_minutes"] == 60
    assert r["net_cash_flow_gp"] + r["inventory_at_cost_gp"] == r["realized_matched_gp"]


def test_complete_public_market_with_no_matching_item_releases_unfilled_bid(market):
    side(market, ISSUE, 10, 100000, item=2)
    side(market, EXIT, 100, 100000, item=2)
    r = tape(market).settle(ISSUE, ORDINARY, 100, 2_000_000)
    assert (r["qty"], r["bought"], r["sold"], r["reserved_gp"], r["unspent_gp"]) == (
        25_000,
        0,
        0,
        2_500_000,
        2_500_000,
    )
    assert r["reserved_minutes"] == r["offer_minutes"] == 30
    assert r["net_cash_flow_gp"] == r["realized_matched_gp"] == r["exit_minutes"] == 0
    assert tape(market).exit_target(ISSUE, ORDINARY, 100) is None
    for limit in (None, 0, -1):
        assert tape(market).settle(ISSUE, ORDINARY, 100, limit)["status"] == "unfunded"
    assert tape(market).settle(ISSUE, ORDINARY, 2_500_001, 5)["status"] == "unfunded"


@pytest.mark.parametrize(
    "update",
    [
        "UPDATE fetch_log SET http_status=500 WHERE ts=?",
        "UPDATE fetch_log SET revised=1 WHERE ts=?",
        "UPDATE fetch_log SET n_items=0 WHERE ts=?",
        "UPDATE fetch_log SET n_items=25 WHERE ts=?",
        "UPDATE fetch_log SET fetched_at=ts+299 WHERE ts=?",
        "DELETE FROM fetch_log WHERE ts=?",
    ],
)
def test_missing_global_coverage_is_unknown_even_when_an_order_would_finish_early(market, update):
    side(market, ISSUE, 100, 100)
    side(market, EXIT, 100, 100)
    market.execute(update, (EXIT + 1500,))
    t = tape(market)
    r = t.settle(ISSUE, ORDINARY, 100, 1)
    assert r["status"] == "unknown_coverage" and r["available_at"] is None
    assert (r["missing_entry_bars"], r["missing_exit_bars"]) == (0, 1)
    assert "realized_matched_gp" not in r
    assert t.exit_target(ISSUE, ORDINARY, 100) is None


def test_missing_entry_clocks_do_not_discard_an_observable_future_exit_target(market):
    market.execute("DELETE FROM fetch_log WHERE ts=?", (ISSUE + 300,))
    side(market, EXIT, 110.9, 11)
    side(market, EXIT + 300, 99.8, 5)
    side(market, EXIT + 600, 999, 0)
    t = tape(market)
    assert t.settle(ISSUE, ORDINARY, 100, 200)["missing_entry_bars"] == 1
    risk, ready = t.exit_target(ISSUE, ORDINARY, 100)
    assert risk == pytest.approx(100 * ((108 * 11 + 98 * 5) / (16 * 100) - 1))
    assert ready == END + 15


def test_tax_exemption_applies_per_unit_to_both_economic_and_training_returns(market):
    exempt = next(iter(load_tax_exempt()))
    for item in (ORDINARY, exempt):
        side(market, ISSUE, 100, 40, item)
        side(market, EXIT, 100, 40, item)
    t = tape(market)
    for item, tax in ((ORDINARY, 2), (exempt, 0)):
        r = t.settle(ISSUE, item, 100, 3)
        assert (r["realized_matched_gp"], r["tax_gp"]) == (-tax * 3, tax * 3)
        assert t.exit_target(ISSUE, item, 100)[0] == pytest.approx(-tax)


def test_target_strictly_respects_both_receipt_and_nominal_publication_maturity(market):
    side(market, EXIT, 100, 5)
    t = tape(market)
    assert t.exit_target(ISSUE, ORDINARY, 100, eligible_before=END + 15) is None
    assert t.exit_target(ISSUE, ORDINARY, 100, eligible_before=END + 16)[1] == END + 15
    market.execute("UPDATE fetch_log SET fetched_at=? WHERE ts=?", (END + 38, EXIT))
    t = tape(market)
    assert t.exit_target(ISSUE, ORDINARY, 100, eligible_before=END + 38) is None
    assert t.exit_target(ISSUE, ORDINARY, 100, eligible_before=END + 39)[1] == END + 38
    assert (
        execution.SwingTape(market, END + 38).exit_target(
            ISSUE, ORDINARY, 100, eligible_before=END + 500
        )
        is None
    )


def test_recompute_suspect_flags_from_only_counts_available_at_historical_fit(market):
    market.execute("UPDATE fetch_log SET fetched_at=? WHERE ts<?", (END + 35, EXIT))
    market.execute("UPDATE fetch_log SET n_items=25 WHERE ts>=?", (EXIT,))
    side(market, EXIT, 100, 100)
    t = tape(market)
    # An earlier fit legitimately saw only six consistently sparse market responses.
    assert t.exit_target(ISSUE, ORDINARY, 100, eligible_before=END + 20) is not None
    assert t.exit_target(ISSUE, ORDINARY, 100) is None


def test_unknown_or_impossible_terms_cannot_be_replayed(market):
    for ref in (0, float("inf"), float("nan"), None, True):
        assert execution.terms(ref, 100) == (None, None)
    for limit in (None, -1, 1.2, True):
        assert execution.terms(200.9, limit) == (200, None)
    assert execution.terms(2.2, 123) == (2, 123)
    with pytest.raises(ValueError, match="whole-hour"):
        tape(market).settle(ISSUE + 1, ORDINARY, 10, 100)
