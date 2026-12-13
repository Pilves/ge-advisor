"""Small deterministic paths for the offline, funded entry model. No user observations."""

from itertools import combinations
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ge_advisor.engine.tax import net_proceeds  # noqa: E402
from ml.roundtrip import features, fit, grade, liquidity, model, outcomes, selection  # noqa: E402
from ml.roundtrip.market import BAR, DAY, EPOCH, HOUR, STEP, Grid, _receipts  # noqa: E402
from ml.roundtrip.quotes import FIELDS  # noqa: E402
from ml.roundtrip.selection import Offer  # noqa: E402
from ml.roundtrip.wallet import Wallet  # noqa: E402
from ml.selloff_execution import Bar, Side, _queue, _take  # noqa: E402

CLOCK = EPOCH + 12 * HOUR + 30
ITEM = 4151


@pytest.fixture
def market():
    five = Grid.__new__(Grid)
    five.start = EPOCH
    five.step = STEP
    five.seen = np.arange(EPOCH + STEP + 15, EPOCH + 2 * DAY, STEP)
    five.bars = np.zeros((len(five.seen), 2), dtype=BAR)
    return SimpleNamespace(five=five, index={ITEM: 0, ITEM + 1: 1})


def terms(ts=CLOCK):
    numbers = {k: 1.0 for k in FIELDS}
    numbers.update(
        ts=ts,
        item_id=ITEM,
        family=ITEM,
        buy_limit=100,
        bid=100,
        ask=110,
        unit_profit=8,
        E_buy=50,
        E_sell=50,
        sigma=0.1,
        base_mid=105,
    )
    return pd.DataFrame([numbers])


def test_late_missing_and_incomplete_market_buckets_are_not_evidence(market):
    frame = terms()
    g = market.five
    i = g.index(CLOCK)
    g.seen[i - 1] = CLOCK
    g.seen[i - 3] = 0
    g.bars[i - 2, 0] = (99.5, 50, 110, 30)
    before = features.evidence(market, frame)
    assert before.buy_age.iat[0] == 1
    assert before.coverage.iat[0] == 70
    # Change every future observation, the current bucket and both unusable past bars.
    g.bars[i - 1 :] = (1, 200000, 900, 20000)
    g.bars[i - 3] = (1, 200000, 900, 20000)
    pd.testing.assert_frame_equal(features.evidence(market, frame), before)
    assert list(g.known(CLOCK, HOUR))[-1] == i - 2
    assert g.known(EPOCH - 5, HOUR).size == 0
    assert tuple(features.design(frame, before, [10]).columns) == features.FIELDS


def test_reconstruction_is_explicit_and_does_not_move_a_later_receipt():
    late = EPOCH + DAY
    log = {EPOCH + i * STEP: (late + i, 100 if i != 12 else 1, 0) for i in range(14)}
    assert _receipts(log, STEP, 0)[EPOCH] == late
    known = _receipts(log, STEP, EPOCH + STEP * 13)
    assert known[EPOCH] == EPOCH + STEP + 15
    assert EPOCH + 12 * STEP not in known
    assert known[EPOCH + 13 * STEP] == late + 13


@pytest.mark.parametrize("price", [49, 50, 99, 100, 250_000_000, 4_000_000_001])
def test_vector_tax_has_integer_floor_exemption_and_cap(price):
    result = outcomes.net(np.array([price, price]), np.array([False, True]))
    assert result.tolist() == [net_proceeds(price), price]


def test_crossing_requires_inventory_and_sequential_fill_volume():
    path = np.zeros((4, 23), dtype=BAR)
    path[:, 0] = (100, 5, 111, 2000)
    path[:, 1] = (100, 5, 111, 2000)
    path[0, 2] = (0, 0, 111, 2000)  # reaction
    path[1, 3] = (0, 0, 111, 10)  # one sale
    path[2, 0:2] = (101, 1000, 111, 2000)  # expensive, no acquisition
    path[3, 3] = (0, 0, 111, 10)  # partial bid, still reacting
    path[3, 4] = (0, 0, 111, 10)
    bought, sold, seconds = outcomes.scenario(
        path, np.full(4, 100), np.full(4, 110), np.array([1, 1, 1, 2]), 10
    )
    assert bought.tolist() == [1, 1, 0, 1]
    assert sold.tolist() == [0, 1, 0, 1]
    assert seconds.tolist() == [7200, 5 * STEP, 4 * STEP, 6 * STEP]


@pytest.mark.parametrize("execution", ["cross", "queue"])
def test_missing_or_unpublished_outcome_censors_the_entire_label(market, execution):
    g = market.five
    i = g.index(CLOCK)
    cutoff = CLOCK + 3 * HOUR
    g.bars[i + 1, 0] = (100, 100, 0, 0)
    g.bars[i + 23, 0] = (90.9, 5, 0, 0)

    def label(t=cutoff):
        return outcomes.label(market, terms(), [5], t, execution=execution)

    row = label().iloc[0]
    assert row.sold == 0 and row.held == 1 and row.hours == 2
    assert row.loss == pytest.approx((100 - net_proceeds(90)) / 100)
    assert label(CLOCK + 2 * HOUR).empty
    g.seen[i + 21] = cutoff
    assert label().empty
    g.seen[i + 21] = 0
    assert label().empty


def test_placement_bucket_is_ignored_in_conservative_execution(market):
    g = market.five
    i = g.index(CLOCK)
    g.bars[i, 0] = (100, 1000, 0, 0)
    g.bars[i + 2, 0] = (0, 0, 110, 1000)
    y = outcomes.label(market, terms(), [5], CLOCK + 3 * HOUR).iloc[0]
    assert y.sold == y.held == y.loss == 0
    assert y.hours == pytest.approx(1 / 3)
    y = outcomes.label(market, terms(), [5], CLOCK + 3 * HOUR, execution="queue").iloc[0]
    assert y.sold == 1 and y.held == 0
    assert y.hours == pytest.approx(1 / 4)


def test_partial_bids_can_wait_two_more_buckets_but_empty_bids_cannot():
    past = np.zeros((2, 12), dtype=BAR)
    future = np.zeros((2, 24), dtype=BAR)
    future[1, 0] = (100, 4, 0, 0)  # three prints after placement, one acquired
    future[:, 2] = (100, 20, 0, 0)
    future[:, 3] = (0, 0, 110, 100)
    future[:, 4] = (0, 0, 110, 100)
    bought, sold, duration = outcomes.queued(
        past, future, np.full(2, 100), np.full(2, 110), np.full(2, 5), np.full(2, 30), 1.0
    )
    assert bought.tolist() == sold.tolist() == [0, 5]
    assert duration.tolist() == [600, 1500]


@pytest.mark.parametrize("buy", [True, False])
@pytest.mark.parametrize("scale", [0.5, 1.0])
def test_batched_depth_and_queue_match_the_independent_tick_simulator(buy, scale):
    rng = np.random.default_rng(42)
    limits = np.array([49, 50, 123, 350, 999, 1000, 10000, 127453])
    bars = np.zeros((len(limits), 30), dtype=BAR)
    p, v = ("low", "lv") if buy else ("high", "hv")
    bars[p] = limits[:, None] + rng.integers(-10, 11, bars.shape) / 4
    bars[v] = rng.integers(0, 200, bars.shape)
    bars[p][:, :12] = limits[:, None] + 0.25
    bars[v][:2, 10] = 0
    bars[v][0, 11] = 0
    past, future = bars[:, :12], bars[:, 12:]
    path = outcomes._arrival(
        past,
        future,
        limits,
        buy,
        np.zeros(len(limits)),
        scale,
        np.zeros(len(limits), dtype=np.int64),
    )
    for j, q in enumerate(limits):

        def side(row):
            return Side(float(row[p]), int(row[v])) if row[v] else None

        hist = [Bar(side(row), side(row)) for row in past[j]]
        ahead = _queue(q, hist, buy)[0] if q < 1000 else 0
        take = []
        for row in future[j]:
            n, ahead = _take(q, side(row), buy, q < 1000, scale, ahead)
            take.append(n)
        np.testing.assert_array_equal(path[j], np.cumsum(take))


def test_sparse_prices_do_not_imply_a_queue():
    zeros = np.zeros((2, 12))
    assert not liquidity.queue(zeros, zeros, np.array([25, 100]), False, zeros).any()


def test_marked_wallet_reserves_unfilled_cash_then_returns_only_the_remainder(market):
    g = market.five
    i = g.index(CLOCK)
    g.bars[i, 0] = (100, 500, 110, 500)  # bucket already in progress
    g.bars[i + 1, 0] = (100, 23, 110, 500)
    g.bars[i + 4, 0] = (90, 10, 110, 500)
    g.bars[i + 5, 0] = (90, 10, 110, 10)
    g.bars[i + 6, 0] = (90, 10, 110, 500)
    w = Wallet(1000, 1, 10)
    w.place(CLOCK, [Offer(ITEM, -1, 100, 110, 10, 10)])
    assert w.cash == 0 and w.free == 0 and w.equity(market, CLOCK)["gp"] == 0
    for step in range(1, 6):
        w.advance(market, CLOCK + step * STEP)
    assert w.cash == 800 and w.occupied == 5 * STEP and w.used[-1] == 2
    w.advance(market, CLOCK + 6 * STEP)
    assert w.cash == 800 + net_proceeds(110)
    mid = w.equity(market, CLOCK + 6 * STEP)
    assert mid["basis"] == 100 and mid["marked"] == net_proceeds(90)
    w.advance(market, CLOCK + 7 * STEP)
    assert w.free == 1 and w.cash == 1016 and w.used[-1] == 2
    assert w.equity(market, CLOCK + 7 * STEP)["gp"] == 16
    for step in range(8, 50):
        w.advance(market, CLOCK + step * STEP)
    assert w.used[-1] == 2
    w.advance(market, CLOCK + 50 * STEP)
    assert w.used[-1] == 0


def test_unwind_requires_traded_volume_and_missing_receipts_cannot_free_inventory(market):
    w = Wallet(500, 1, 50)
    w.place(CLOCK, [Offer(ITEM, ITEM, 100, 110, 5, 5)])
    g = market.five
    i = g.index(CLOCK)
    g.bars[i + 1, 0] = (100, 20, 0, 0)
    g.bars[i + 23, 0] = (90, 20, 110, 100)
    g.seen[i + 23] = CLOCK + 24 * STEP
    g.bars[i + 24, 0] = (90, 20, 110, 100)
    for step in range(1, 26):
        w.advance(market, CLOCK + step * STEP)
    assert w.count["liquidated_basis_gp"] == 200
    assert w.cash == 2 * net_proceeds(90) and w.free == 0
    assert w.equity(market, CLOCK + 25 * STEP)["basis"] == 300


def test_portfolio_respects_cash_slots_and_shared_limits_atomically():
    w = Wallet(500, 2, 10)
    first = Offer(ITEM, -1, 100, 110, 4, 4)
    for second in (
        Offer(ITEM + 1, -1, 50, 60, 2, 2),
        Offer(ITEM + 1, 2, 60, 70, 2, 2),
        Offer(ITEM + 1, 2, 50, 60, 2, 1),
    ):
        with pytest.raises(ValueError, match="Infeasible"):
            w.place(CLOCK, [first, second])
        assert w.free == 2 and w.cash == 500
    w.place(CLOCK, [first])
    with pytest.raises(ValueError):
        w.place(CLOCK, [Offer(ITEM + 1, -1, 50, 60, 2, 2)])
    assert w.free == 1 and w.cash == 100


def test_exact_portfolio_matches_exhaustive_search_under_conflicting_choices():
    rng = np.random.default_rng(27)
    for _ in range(80):
        size = int(rng.integers(3, 12))
        family = rng.integers(-1, 4, size)
        cost = rng.integers(1, 51, size)
        score = rng.integers(-10, 31, size)
        slots = int(rng.integers(1, 5))
        cash = int(rng.integers(1, 80))
        picks = selection.optimize(family, cost, score, cash, slots)
        assert len(picks) <= slots and sum(cost[i] for i in picks) <= cash
        assert len({family[i] for i in picks}) == len(picks)
        assert all(score[i] > 0 for i in picks)
        best = max(
            sum(score[i] for i in group)
            for k in range(slots + 1)
            for group in combinations(range(size), k)
            if sum(cost[i] for i in group) <= cash and len({family[i] for i in group}) == k
        )
        assert sum(score[i] for i in picks) == best


def test_cheaper_sibling_orders_cannot_displace_a_second_family():
    # Three attractive sizes of one family still fill only one slot. A cheaper
    # size of an initially unaffordable family must also be reconsidered.
    families = np.array([-1, -1, -1, 2, 3, 3, 4])
    costs = np.array([7, 5, 4, 6, 9, 3, 8])
    rates = np.array([10, 9, 8, 7, 6, 4, 2])
    assert selection.optimize(families, costs, rates, 10, 2) == (2, 3)
    assert selection.optimize(families, costs, rates, 8, 2) == (1, 5)


def test_sizing_honors_the_most_constrained_family():
    f = terms().assign(qty=8, cost=800, rate=9)
    sibling = f.assign(item_id=ITEM + 1, qty=5, cost=500, rate=7)
    choices = pd.concat([f, sibling], ignore_index=True)
    assert selection.choose(choices, 1000, 2, set(), {ITEM: 95}) == [
        Offer(ITEM + 1, ITEM, 100, 110, 5, 5)
    ]
    assert selection.choose(choices, 1000, 2, {ITEM}, {}) == []
    assert selection.choose(choices, 1000, 2, set(), {ITEM: 96}) == []
    assert selection.choose(choices, 1000, 2, set(), {}) == [Offer(ITEM, ITEM, 100, 110, 8, 100)]


def test_best_item_and_best_day_are_incremental_profit():
    result = {"daily_gp": [10, 7, 17], "by_item": {1: 31, 2: 3}}
    native = {"daily_gp": [8, 12, -4], "by_item": {1: 30, 2: -14}, "available_hours": 72}
    delta = grade.contrast(result, native)
    assert delta["gp"] == 18 and delta["wins"] == 2
    assert delta["without_best_item_gp"] == 1
    assert delta["without_best_day_gp"] == -3
    assert delta["per_available"] == 0.25


def test_training_rejects_future_receipts_duplicate_offers_and_extra_targets(market):
    g = market.five
    i = g.index(CLOCK)
    g.bars[i + 1, 0] = (100, 100, 0, 0)
    g.bars[i + 5, 0] = (100, 1, 110, 3)
    cutoff = CLOCK + 3 * HOUR
    data = fit.examples(market, terms(), cutoff)
    for bad in (
        data.assign(available=cutoff),
        pd.concat([data, data]),
        data.assign(future_price=42),
    ):
        with pytest.raises(ValueError):
            fit.train(bad, cutoff, iterations=1)
    assert fit.examples(market, terms(), CLOCK + 2 * HOUR) is None


def test_exported_predictions_conserve_units_and_charge_losing_inventory(market):
    f = terms()
    prior = features.evidence(market, f)
    asset = {
        "schema": model.SCHEMA,
        "features": list(features.FIELDS),
        "fit": {"cutoff": CLOCK, "execution": "cross"},
        "heads": {name: {"base": 0, "trees": []} for name in model.HEADS},
    }
    pred = model.predict(asset, f, prior, [10])
    assert pred.sold[0] == pred.held[0] == 0.5
    assert pred.hours[0] == 2  # Any purchase ends with stock in this synthetic model.
    assert model.value(f, np.array([10]), pred)[0] == -460
    with pytest.raises(ValueError, match="cutoff"):
        model.predict(asset, terms(CLOCK - 1), prior, [10])
    with pytest.raises(ValueError, match="schema"):
        model.predict(asset, f, prior.assign(outcome=30), [10])


def test_training_paths_match_independent_wallet_custody_and_time(market):
    g = market.five
    first = g.index(CLOCK)
    rng = np.random.default_rng(815)
    for _ in range(32):
        future = g.bars[first : first + 24, 0]
        qty = int(rng.integers(2, 80))
        future["lv"] = rng.integers(0, 200, 24)
        future["hv"] = rng.integers(0, 100, 24)
        future["low"] = np.where(future["lv"], rng.integers(95, 107, 24), 0)
        future["high"] = np.where(future["hv"], rng.integers(105, 115, 24), 0)
        # Compare two implementations. The label computes cumulative depths in
        # parallel. The paper wallet takes one print at a time and charges escrow.
        record = outcomes.label(market, terms(), [qty], CLOCK + 4 * HOUR).iloc[0]
        observed = []
        for scale in outcomes.CAPTURES:
            account = Wallet(qty * 100, 1, scale)
            account.place(CLOCK, [Offer(ITEM, ITEM, 100, 110, qty, qty)])
            for t in range(CLOCK + STEP, CLOCK + 25 * STEP, STEP):
                account.advance(market, t)
            end = account.equity(market, CLOCK + 24 * STEP)
            held = end["basis"] // 100
            sold = account.count["bought_gp"] // 100 - held
            assert end["realized"] == sold * (net_proceeds(110) - 100)
            assert end["escrow"] == 0
            observed.append(
                [
                    sold / qty,
                    held / qty,
                    (end["basis"] - end["marked"]) / (qty * 100),
                    account.occupied / HOUR,
                ]
            )
        np.testing.assert_allclose(
            np.mean(observed, axis=0), [record.sold, record.held, record.loss, record.hours]
        )


def test_post_window_sale_is_volume_limited_and_does_not_change_the_primary_mark(market):
    account = Wallet(1000, 1, 50)
    account.place(CLOCK, [Offer(ITEM, ITEM, 100, 110, 10, 10)])
    g = market.five
    i = g.index(CLOCK)
    g.bars[i + 1, 0] = (100, 20, 0, 0)
    for t in range(CLOCK + STEP, CLOCK + 25 * STEP, STEP):
        account.advance(market, t)
    terminal = CLOCK - 30 + 24 * STEP
    market.stop = terminal + HOUR
    g.bars[i + 24, 0] = (89, 20, 0, 0)
    g.bars[i + 25, 0] = (90, 100, 0, 0)
    g.seen[i + 25] = terminal + 2 * STEP + 30
    before = account.equity(market, terminal + 30)
    end = grade.closing_sale(market, account, terminal)
    # At most 10% of the 18 units pro-rated after the terminal decision.
    assert end["cash_change"] == net_proceeds(89) - 1000
    assert end["extra_occupied_s"] == 6 * STEP
    assert end["units_left"] == 9 and end["marked"] == 9 * net_proceeds(90)
    assert account.equity(market, terminal + 30) == before


@pytest.mark.parametrize("rate", [np.nan, np.inf, -np.inf])
def test_optimizer_refuses_unknown_utility(rate):
    with pytest.raises(ValueError):
        selection.optimize(np.array([1]), np.array([10]), np.array([rate]), 50, 1)


@pytest.mark.parametrize("execution", ["cross", "queue"])
def test_event_labels_separate_empty_partial_and_complete_paths(market, execution):
    g = market.five
    first = g.index(CLOCK)
    f = terms()

    def row():
        return outcomes.label(market, f, [5], CLOCK + 3 * HOUR, execution=execution).iloc[0]

    empty = row()
    assert (empty.arrive, empty.pending, empty.sales) == (0, 0, 0)
    g.bars[first + 1, 0] = (98, 100, 0, 0)
    unsold = row()
    assert (unsold.arrive, unsold.pending, unsold.sales) == (1, 1, 0)
    g.bars[first + 6, 0] = (0, 0, 114, 4)
    partial = row()
    assert partial.arrive == partial.pending == 1
    assert 0 < partial.sales <= 1 and 0 < partial.sold < 1
    g.bars[first + 8, 0] = (0, 0, 114, 200)
    sold = row()
    assert (sold.arrive, sold.pending, sold.sales) == (1, 0, 1)
    assert sold.sold == 1
