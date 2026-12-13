"""Public-data only. Check sale decisions and reconstructed wallet rules."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ge_advisor.engine import checkins, visit_rank  # noqa: E402
from ml.checkin_exit import book, execution, funding, paired, pricing, replay  # noqa: E402
from ml.checkin_study.tape import Tape  # noqa: E402
from ml.checkin_study.wallet import Account, Bid, Stock  # noqa: E402
from ml.exported_trees import raw_score  # noqa: E402
from ml.roundtrip.market import BAR, DAY, HOUR, STEP, Grid  # noqa: E402

ITEM = 4151
TIME = 20 * DAY


def archive():
    def grid(step):
        n = TIME // step + 2 * DAY // step
        seen = (np.arange(n) + 1) * step + 10
        rows = np.zeros((n, 1), dtype=BAR)
        rows[:, 0] = (96, 123, 108, 500)
        return Grid(0, step, rows, seen)

    return Tape(SimpleNamespace(index={ITEM: 0}, five=grid(STEP), hour=grid(HOUR)))


def model():
    branch = [[book.FEATURES.index("price"), 107.5, 1, 2], [0.002], [0.0005]]
    return dict(
        schema="checkin-sale-v1",
        fit=dict(last_input=1, last_target=2, cutoff=3, directions=list(book.DIRECTION)),
        features=list(book.FEATURES),
        heads=dict(
            sold=dict(base=0.1, trees=[branch] * 160),
            loss=dict(base=0.01, trees=[[[0.0]]] * 160),
        ),
    )


def current():
    tape = archive()
    rows, _ = book.readings(tape.market, TIME, ITEM, TIME + 120)
    return book.make(rows, base=108, middle=108, hours=12, hour=0, bid=96, qty=33, exempt=False)


def test_ladder_integer_and_tax():
    choices, ladder = book.ladder(113, 109, 100, 95, 98, False)
    assert choices["recent"] == 99 and choices["recent_floor"] == 99
    assert {99, 101, 109, 113} <= set(ladder)
    assert ladder == tuple(sorted(set(ladder)))
    assert book.ladder(110, 108, 100, 95, 98, True)[0]["recent"] == 100
    assert book.ladder(2, 1, 1, 1, 1, False)[1] == (1, 2)


def test_receipt_time_and_history_endpoint():
    tape = archive()
    grid = tape.market.five
    idx = grid.index(TIME) - 1
    grid.seen[idx] = TIME + 120
    grid.bars[idx, 0] = (3, 10**8, 9999, 10**9)
    rows, last = book.readings(tape.market, TIME, ITEM, TIME + 120)
    assert last == TIME - STEP + 10
    assert not rows[-1]["hv"]
    with pytest.raises(ValueError):
        pricing.prior_windows(tape, TIME, 24, ITEM, (100,))


def test_muting_all_future_and_late_receipts_leaves_quotes_unchanged():
    tape = archive()
    fit = model()
    pricing.validate(fit)
    for grid in (tape.market.five, tape.market.hour):
        grid.seen[grid.index(TIME) - 2] = TIME + 120
    before = pricing.Listings(tape, fit, TIME, 12).quote(ITEM, 96, 55)
    for grid in (tape.market.five, tape.market.hour):
        grid.bars[grid.seen >= TIME + 120, 0] = (1, 1, 1, 1)
    after = pricing.Listings(Tape(tape.market), fit, TIME, 12).quote(ITEM, 96, 55)
    assert not before.fallback and before == after
    assert before.quotes[book.BASE] == 108
    assert before.quotes["history"] == 108
    assert set(before.quotes) == set(book.PROFILES)


def test_no_market_keeps_previous_ask_or_waits():
    tape = archive()
    grid = tape.market.five
    grid.seen[grid.index(TIME) - 96 :] = 0
    lookup = pricing.Listings(tape, model(), TIME, 12)
    assert set(lookup.quote(ITEM, 96, 55).quotes.values()) == {108}
    tape.market.hour.seen[:] = 0
    lookup = pricing.Listings(Tape(tape.market), model(), TIME, 12)
    assert set(lookup.quote(ITEM, 96, 55).quotes.values()) == {0}
    assert set(lookup.quote(ITEM, 96, 55, 115).quotes.values()) == {115}


def test_scalar_and_matrix_agree():
    panel = current()
    fit = model()
    outputs = pricing.scores(fit, panel)
    for name, result in zip(("sold", "loss"), outputs, strict=True):
        assert np.array_equal(result, raw_score(fit["heads"][name], panel.features))
    chosen = book.pick(panel, *outputs, 96)
    assert chosen["learned"] == 107
    assert chosen["safe"] >= panel.floor and chosen["above_step"] == chosen["learned"]
    assert book.pick(panel, *outputs, 1)["above_step"] == 108
    with pytest.raises(ValueError):
        book.pick(panel, *[v[::-1] for v in outputs], 96)
    with pytest.raises(ValueError):
        pricing.Listings(archive(), fit, 0, 12)


def test_history_discount_and_ties():
    p = current()
    n = len(p.prices)
    vol = np.zeros((2, 14, n), dtype=np.int64)
    marks = np.full((14, 1), 96)
    # No completed sales and the same markdown at every quote.
    assert pricing.history(p, 33, 96, vol, marks) == 108
    vol[0, :, : p.prices.index(107) + 1] = 330
    assert pricing.history(p, 33, 96, vol, marks) == 107


def test_negligible_learned_gain_keeps_prior_and_above_cost_diagnostic():
    p = current()
    zero = np.zeros(len(p.prices))
    chosen = book.pick(p, zero, zero, 96)
    assert chosen["learned"] == 108 and chosen["unrestricted"] == min(p.prices)
    with pytest.raises(ValueError):
        book.pick(p, zero, [float("nan")] * len(p.prices), 96)


def test_participation_and_reset_skip_early_trim_overflow():
    w = execution.BLOCK
    path = [(0, 500, True), (1, 500, True), (w, 500, True), (w + 1, 60, False)]
    assert execution.supply(path, 5, execution.CROWDED) == 10
    assert execution.supply(path, 5, execution.STRICT) == 5
    assert execution.supply([(0, 9, False), (1, 2, False)], 10, execution.MAIN) == 1
    with pytest.raises(ValueError):
        execution.Share(10, 20)


def test_sale_interest_and_monotonic_targets():
    a = np.array([(50, 600, 101.5, 91), (1, 300, 103, 10), (5, 30, 110, 1000)], dtype=BAR)
    volumes = execution.interest(a, np.array([True, True, False]), [100, 102, 103, 104])
    assert volumes[0].tolist() == [101, 10, 0, 0]
    assert volumes[1].tolist() == [0, 0, 10, 0]
    assert execution.absorb(volumes, 13, execution.CROWDED).tolist() == [10, 1, 0, 0]
    sold, loss = execution.targets(volumes, 13, 100, 80)
    assert np.all(np.diff(sold) <= 0) and np.all(np.diff(loss) >= 0)
    assert np.allclose(loss, 0.2 * (1 - sold))


def test_isolated_window_accounting_and_no_recycling():
    price = paired.score_position(10, 90, ITEM, 110, 4, 70)
    assert price == dict(ask=110, sold=4, realized=72, markdown=120, gp=-48)
    assert paired.score_position(10, 90, ITEM, 0, 100, 101)["gp"] == 0
    bank = Account(28000000, 10, False)
    order = Bid(ITEM, ITEM, 90, 110, 10, "quartile")
    bank.hold[ITEM] = Stock(order, 10)
    bank.cash -= 900
    assert replay.capital_at(bank, False) == 28000000
    bank.cash += 1
    with pytest.raises(ValueError):
        replay.capital_at(bank, False)


def test_visit_only_collects_after_the_decision():
    bank = Account(28000000, 10, False)
    order = Bid(ITEM, ITEM, 96, 108, 10, "quartile")
    tape = archive()
    trades = execution.Trades(tape, {ITEM: 60})

    def visit(t):
        return replay.Visit(
            trades, execution.MAIN, "quartile", bank, pricing.Listings(tape, model(), t, 12)
        )

    step = 12 * HOUR
    bank.step(visit(TIME), TIME, TIME + step, lambda *_: [order], {ITEM: 60})
    assert bank.cash == bank.capital - 960 and bank.hold[ITEM].units == 10
    state = visit(TIME + step)
    sales = list(
        paired.observe(
            bank.hold, state.priced, trades, TIME + step, TIME + 2 * step, execution.MAIN
        )
    )

    def no_bid(cash, free, blocked):
        assert cash == bank.capital - 960 and free == 7 and ITEM in blocked
        return []

    bank.step(state, TIME + step, TIME + 2 * step, no_bid, {ITEM: 60})
    assert not bank.hold
    assert bank.cash - bank.capital == 100 == paired.summary(sales)["quartile"]["realized"]


def test_board_quantity_index_matches_native():
    rows = tuple(checkins.Bar(96, 96, 1900, 108, 1800) for _ in range(checkins.HISTORY))
    offers = checkins.screen(ITEM, ITEM, 700, False, rows, 12, 12, ("quartile",))
    assert offers
    for cap in (100, 10_000, 100_000, 1_000_000, 28_000_000):
        assert list(funding.indexes(offers, cap)) == [
            (x.item_id, x.qty) for x in visit_rank.tickets(offers, cap)
        ]


def test_choose_fixed_requires_both_conditions_and_prefers_original_on_tie():
    data = dict(
        experiment=dict(
            phase="select", capital=28000000, layout="twice", static=False, higher=False
        ),
        rows=[
            dict(policy=p, rate=r.key, gp=70)
            for p in pricing.SIMPLE
            for r in (execution.MAIN, execution.CROWDED)
        ],
    )
    assert replay.fixed_winner(data)["rule"] == book.BASE
    data["rows"][-1]["gp"] = 71
    assert replay.fixed_winner(data)["rule"] == "history"
    data["rows"].pop()
    with pytest.raises(ValueError):
        replay.fixed_winner(data)
