import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")
from ml.price_range_execution import compare_order, quotes, summarize  # noqa: E402
from ml.selloff_execution import Bar, Side  # noqa: E402


def test_ask_is_floored_with_no_unrequested_minimum_or_repeated_keys(tmp_path):
    f = tmp_path / "asks.parquet"
    frame = pd.DataFrame(
        [(3600, 4, 2, 37.9), (3600, 4, 6, -2.7), (7200, 4, 2, None)],
        columns=["ts", "item_id", "exit_h", "q25_high"],
    )
    frame.to_parquet(f)
    assert quotes(f) == {(3600, 4, 2): 37, (3600, 4, 6): 1}
    pd.concat([frame, frame.head(1)]).to_parquet(f, index=False)
    with pytest.raises(ValueError, match="at most one"):
        quotes(f)


def test_fallback_is_identical_and_a_reprice_can_tie_up_the_already_bought_lot():
    order = dict(status="order", item_id=42, bid=1900, ask=2000, qty=20)
    past = [Bar(Side(1900, 10000), Side(2000, 10000))] * 12
    tape = [Bar(Side(1900, 10000), Side(2005, 10000))] * 23 + [None]
    same = compare_order(order, None, False, past, tape, 0.5)
    later = compare_order(order, 2200, False, past, tape, 0.5)
    assert not same["forecast_available"] and same["original"] == same["overlay"]
    assert later["original"]["bought"] == 20 == later["overlay"]["bought"]
    assert later["original"]["occupied_minutes"] == 20
    assert later["overlay"]["occupied_minutes"] == 120
    assert later["original"]["inventory"] == 0 and later["overlay"]["inventory"] == 20
    stats = summarize([same, later], 2, frozenset())
    assert (stats["forecast_available"], stats["fallback"], stats["repriced_up"]) == (1, 1, 1)
    assert stats["paired"]["identical"] == 1 and stats["overlay"]["unsold_at_cost_gp"] == 38000
