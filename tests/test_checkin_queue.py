"""Synthetic trade counts, prior prices and wallet conditions for the queue study."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ge_advisor.engine import checkins  # noqa: E402
from ml.checkin_exit import execution  # noqa: E402
from ml.checkin_queue import features as f  # noqa: E402
from ml.checkin_queue import paths as p  # noqa: E402
from ml.checkin_queue import rank, train  # noqa: E402
from ml.checkin_study.wallet import Account  # noqa: E402
from ml.roundtrip.market import BAR, DAY, HOUR, STEP, Grid  # noqa: E402

ITEM = 4151
START = 18 * DAY


def fixture():
    def bars(step):
        length = (START + DAY) // step
        data = np.zeros((length, 1), dtype=BAR)
        data[:, 0] = (6, 100, 8, 200)
        return Grid(0, step, data, (np.arange(length) + 1) * step + 15)

    return SimpleNamespace(
        five=bars(STEP),
        hour=bars(HOUR),
        ids=[ITEM],
        index={ITEM: 0},
        catalogues={1: [[ITEM, "Example", False, 50]]},
    )


def offer(item=ITEM, family=None, bid=6):
    return checkins.Market(
        item,
        family or item,
        50,
        False,
        bid,
        8,
        "quartile",
        12,
        12,
        50,
        (checkins.Passage(bid, 8, 2000, 1300, 6),) * 14,
        (12, 12, 1, 0, 0, 0.1, 0.1, 0.1, 0, 0, 0, 7000, 3000, 0, 0.2, 0.1),
    )


def test_reset_volume_matches_scalar_ledger_at_both_queue_positions():
    gen = np.random.default_rng(42)
    span, count = 180, 90
    amounts = gen.integers(0, 400, size=(span, count))
    amounts[gen.uniform(size=amounts.shape) < 0.5] = 0
    amounts[:, 0] = 0
    same = gen.uniform(size=amounts.shape) < 0.85
    limits = gen.integers(1, 300, size=count)
    actual = p.purchases(amounts * ~same, amounts * same, limits)
    for j in range(count):
        path = [(i, int(amounts[i, j]), bool(same[i, j])) for i in range(span) if amounts[i, j]]
        for case, rate in enumerate(p.SHARES):
            assert actual[j, case] == execution.supply(path, int(limits[j]), rate)


def test_full_allowance_rejects_all_intervening_volume():
    sizes = np.zeros((50, 1), dtype=np.int64)
    sizes[[0, 47, 48], 0] = 5000
    assert p.purchases(sizes, sizes * 0, np.array([3])).tolist() == [[3, 3]]
    sizes[49, 0] = 10
    assert p.purchases(sizes, sizes * 0, np.array([3])).tolist() == [[4, 4]]


def test_stale_data_never_adds_a_trade_or_a_price_and_equal_is_separate():
    tape = fixture()
    tape.hour.seen[-5:] += DAY
    q, latest = p.quotes(tape.hour, tape.ids, START + DAY)
    assert not q.any() and not latest
    tape.five.bars[1, 0] = (5.9, 6, 8.1, 9)
    tape.five.seen[2] = 3 * STEP + 30
    cheap, same, _ = p.volumes(tape.five, 0, 4 * HOUR, np.array([6]), buy=True)
    assert cheap.sum() == 6 and same.sum() == 45 * 100
    high, equal, _ = p.volumes(tape.five, 0, 4 * HOUR, np.array([8]), buy=False)
    assert high.sum() == 9 and equal.sum() == 45 * 200
    assert not p.volumes(tape.five, 0, 4 * HOUR, np.array([0]), buy=False)[0].any()


def test_decision_is_invariant_to_future_bars_and_delayed_earlier_receipts():
    tape = fixture()
    tape.five.seen[START // STEP - 1] = START + 120
    before = p.Archive(tape).history(START, 12, 12, 1, [offer()])
    tape.five.bars[START // STEP - 1 :] = (1, 1, 1, 1)
    tape.hour.bars[START // HOUR :] = (1, 1, 1, 1)
    after = p.Archive(tape).history(START, 12, 12, 1, [offer()])
    assert before.latest == after.latest < START + 120
    assert np.array_equal(before.data, after.data)
    assert before.data.shape == (1, 14, p.FIELDS)
    assert before.data[0, 0, p.BID] == 6 and before.data[0, 0, p.ASK] == 8
    with pytest.raises(ValueError):
        p.Archive(tape).history(START, 14, 11, 1, [offer()])


def test_held_cost_has_no_unsold_upside_and_no_double_loss():
    v = np.zeros((2, p.FIELDS), dtype=np.int64)
    v[:, [p.BID, p.CREDIT, p.MARK, p.BUY_MAIN, p.SELL_MAIN]] = [
        [100, 115, 80, 10, 4],
        [100, 98, 250, 20, 3],
    ]
    bought, sold, left, net = f.outcome(v, np.array([9, 12]), 0)
    assert bought.tolist() == [9, 12]
    assert sold.tolist() == [4, 3]
    assert left.tolist() == [5, 9]
    assert net.tolist() == [-40, -6]


def test_exact_order_limits_and_equal_training_weight():
    m = p.Archive(fixture())
    paths = m.history(START, 12, 12, 1, [offer()])
    menu = f.Menu.create([offer()], paths)
    _, qty = menu.actions(24000)
    assert qty.tolist() == [50, 130]
    _, qty = menu.actions(900)
    assert qty.tolist() == [4, 18, 37]
    assert not menu.actions(5)[0].size
    index = np.array([1, 1, 2, 4, 4, 4])
    assert np.bincount(index, weights=train.weights(index)).tolist() == [0, 1, 1, 0, 1]


def test_minimum_score_uses_every_condition_and_budget():
    x = np.zeros((1, len(f.FEATURES)))
    x[0, :2] = 12, 12
    x[0, f.FEATURES.index("mean_main")] = 0.1
    x[0, f.FEATURES.index("mean_crowded")] = 0.05
    matrix = np.array([[0.5, 0, 0, 0.5, 0.08, 1.0]])
    out = rank.compare(x, matrix, np.array([2400]), np.array([360]))
    assert out["ordinary"][0] == 7.5
    assert out["history"][0] == 5
    assert out["both"][0] == out["model"][0] == pytest.approx(-12 / 36)


def test_one_order_per_family_and_no_unknown_exposure():
    base = p.Archive(fixture()).history(START, 12, 12, 1, [offer()])
    offers = [offer(1, -3), offer(2, -3), offer(3), offer(4)]
    menu = f.Menu.create(offers, p.Paths(base.data.repeat(4, axis=0), base.latest))
    model = dict(
        schema=train.SCHEMA,
        features=list(f.FEATURES),
        fit=dict(last_target=100, cutoff=101),
        heads={k: dict(base=1 if k.startswith("upside") else 0, trees=[]) for k in f.HEADS},
    )
    boards = rank.Boards(menu, [10000, 5000], model, START)
    wallet = Account(10000, 10, False)
    picks = boards.choose(wallet, 10000, "both", 900, 8, {3})
    assert [(o.item_id, o.qty) for o in picks] == [(1, 130)]
    picks = boards.choose(wallet, 10000, "both", 2000, 8, {3})
    assert [(o.item_id, o.qty) for o in picks] == [(1, 130), (4, 130)]
    assert not boards.choose(wallet, 10000, "both", 2000, 0, set())
    with pytest.raises(ValueError):
        rank.Boards(menu, [10000], model, 100)
