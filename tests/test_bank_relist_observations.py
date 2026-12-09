import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml.bank_relist_observations import summarize  # noqa: E402


def offer(key, item, start, clear, *, side="sell", ended="completed", done=0, total=3, slot=1):
    return dict(
        offer_id=key,
        item_id=item,
        first_ts=start,
        placed_ts=start,
        ended_ts=clear,
        ended=ended,
        cleared_ts=clear,
        placed_observed=True,
        unobserved=False,
        slot=slot,
        total=total,
        done=done,
        side=side,
        price=100,
    )


def test_same_slot_other_item_and_exact_residual_units():
    out = summarize(
        [
            offer(1, 10, 1, 10, ended="cancelled", done=1),
            offer(2, 20, 10, 11, side="buy"),  # cannot order placements within one second
            offer(3, 42, 18, 19, side="buy"),
            offer(4, 28, 20, 21, side="buy", slot=0),
            offer(5, 10, 1900, 2000, total=2, slot=2),
            offer(6, 27, 8, 11, ended="cancelled"),
            offer(7, 27, 20, 21, side="buy", slot=5),  # breaks the chain
            offer(8, 27, 2000, 2020),
            offer(9, 88, 8, 2500, slot=2),  # another open same-item listing
            offer(10, 88, 9, 20, ended="cancelled", slot=3),
            offer(11, 88, 2501, 3000),
        ],
        pd.DataFrame(
            dict(order_id=[2, 3, 4], label72_valid=[True, True, True], label72_gp=[2, 7, 22])
        ),
    )
    assert out["compatible_pairs"] == 1
    group = out["groups"]["at_least_30_minutes"]
    assert group["same_ask"] == group["distinct_replacement_bids"] == 1
    assert group["replacement_signed_gp_in_72h"] == 7
    assert group["median_unlisted_seconds"] == 1890
