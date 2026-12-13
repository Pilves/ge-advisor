"""Small independent path, score, receipt and wallet checks."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")
pytest.importorskip("pyarrow")

from ge_advisor.engine.tax import net_proceeds, unit_profit  # noqa: E402
from ml.merchant_rules import compare  # noqa: E402
from ml.merchant_rules import formula as f  # noqa: E402
from ml.merchant_rules.replay import windows  # noqa: E402
from ml.roundtrip import selection  # noqa: E402
from ml.roundtrip.market import BAR, STEP, Grid  # noqa: E402


def slow(history, start, qty, bid, ask, share, exempt):
    supply = 0
    for end in range(start, start + 3):
        low, lv, _, _ = history[end]
        if 0 < low <= bid:
            supply += lv
        if supply // share >= qty:
            break
    bought = min(qty, supply // share)
    if not bought:
        return 0, 0, 0, 3
    units = 0
    edge = unit_profit(int(bid), int(ask), bool(exempt))
    for j in range(end + 2, start + 24):
        _, _, high, hv = history[j]
        if high >= ask:
            units += hv
        if units // share >= bought:
            return bought, bought, edge * bought, j + 1 - start
    sold = units // share
    last = next(int(low) for low, lv, _, _ in reversed(history[: start + 24]) if low > 0 and lv)
    left = max(0, bid - net_proceeds(last, bool(exempt))) * (bought - sold)
    return bought, sold, edge * sold - left, 27


def test_all_48_paths_vs_hand_settlement():
    rng = np.random.default_rng(42)
    bars = np.zeros((9, 72), dtype=BAR)
    bars["low"] = rng.integers(30, 75, bars.shape) + 0.5
    bars["high"] = rng.integers(70, 102, bars.shape) + 0.4
    for key in ("hv", "lv"):
        bars[key] = rng.integers(0, 40, bars.shape)
    bars[0] = 0
    bars[1, -30:]["hv"] = 0
    bars[2]["low"] = 40
    bars[2]["high"] = 102
    bars[3, -10:]["lv"] = 0
    bid = np.full(9, 53)
    ask = np.full(9, 90)
    exempt = np.arange(9) % 2 == 0
    index = np.repeat(np.arange(9), 4)
    qty = np.tile([1, 4, 10, 50], 9)
    edge = np.where(exempt[index], 37, 36)
    book = f.tape(bars, bid, ask, exempt)
    paths = []
    for share in (10, 4):
        path = f.replay(book, index, bid[index], qty, edge, share)
        paths.append(path)
        exact = np.array(
            [
                [slow(bars[i], t, n, 53, 90, share, exempt[i]) for t in range(1, 49)]
                for i, n in zip(index, qty, strict=True)
            ]
        )
        for k, key in enumerate(("bought", "sold", "gp", "ticks")):
            np.testing.assert_array_equal(getattr(path, key), exact[:, :, k])
    pool, stresses = f.scores(paths)
    for i in range(len(qty)):
        total = sum(p.gp[i].sum() for p in paths)
        assert pool[i] == 12 * total / sum(p.ticks[i].sum() for p in paths)
        rates = []
        for path in paths:
            for removed in range(4):
                kept = [j for j in range(48) if j // 12 != removed]
                rates.append(12 * sum(path.gp[i, kept]) / sum(path.ticks[i, kept]))
        assert stresses[i].tolist() == rates


def test_reaction_and_last_bar_are_respected():
    bars = np.zeros((1, 72), dtype=BAR)
    bars[0, 48] = (40, 40, 0, 0)
    bars[0, 49] = (0, 0, 110, 80)
    bars[0, 71] = (0, 0, 110, 20)
    book = f.tape(bars, np.array([40]), np.array([100]), np.array([False]))
    args = (book, np.array([0]), np.array([40]), np.array([4]), np.array([58]))
    path = f.replay(*args, 10)
    assert (path.bought[0, -1], path.sold[0, -1], path.gp[0, -1], path.ticks[0, -1]) == (
        4,
        2,
        116,
        27,
    )
    assert f.replay(*args, 4).ticks[0, -1] == 24
    assert path.ticks[0, 0] == 3
    assert f.flow(*args)[0] == 0


def test_tax_and_depth_after_removing_the_spike():
    bars = np.zeros((3, 72), dtype=BAR)
    bars[:, -24:] = (40, 240, 90, 240)
    bars[:, -1] = (40, 20000, 90, 20000)
    bars[1, -1] = (990_000_000, 20, 0, 0)
    bars[2, -1] = (150, 5, 0, 0)
    book = f.tape(bars, np.full(3, 60), np.full(3, 85), np.array([False, False, True]))
    assert list(book.mark[:, -1]) == [40, 985000000, 150]
    q = np.array([60, 60])
    rates = f.flow(book, np.array([0, 0]), q, np.array([23, 70]), np.array([24, 24]))
    assert rates.tolist() == [24 * 23 * 12 / 3, 24 * 69 * 12 / 7]


def sample():
    bars = np.zeros((74, 2), dtype=BAR)
    bars[:] = (89, 100, 122, 200)
    seen = np.arange(1, 75) * STEP + 3
    grid = Grid.__new__(Grid)
    grid.start, grid.step, grid.bars, grid.seen = 0, STEP, bars, seen
    market = SimpleNamespace(five=grid, index={455: 0, 457: 1})
    t = 72 * STEP + 30
    frame = pd.DataFrame(
        dict(
            ts=[t, t],
            item_id=[455, 457],
            family=[-1, -1],
            bid=90,
            ask=120,
            unit_profit=28,
            buy_limit=20,
            E_buy_rank=200,
            E_sell_rank=200,
            E_buy=200,
            E_sell=200,
            touch_rate_buy=10,
            touch_rate_sell=20,
        )
    )
    return market, frame


def test_formula_does_not_read_late_or_future_prices():
    market, frame = sample()
    market.five.seen[60] = frame.ts[0]
    a = f.ranked(market, frame, 10_000, explain=True, batch=1)
    market.five.bars[[60, 72, 73]] = (1, 1_000_000, 1, 1_000_000)
    b = f.ranked(market, frame, 10_000, explain=True)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert set(a.known_bars) == {71}
    assert (a["repeat"] > 0).all()
    assert len(selection.choices(a, 500, 8, set(), {}, "repeat")) == 1
    assert not selection.choices(a, 500, 8, {-1}, {}, "repeat")
    assert not selection.choices(a, 500, 8, set(), {-1: 19}, "repeat")
    assert not selection.choices(a, 179, 8, set(), {}, "repeat")


def test_guard_proposals_and_matched_controls():
    market, frame = sample()
    with pytest.raises(ValueError, match="after-tax"):
        f.ranked(market, frame.assign(unit_profit=30), 10_000)
    with pytest.raises(ValueError, match="limit"):
        f.evaluate(market, frame, np.array([0]), np.array([21]))
    a = f.ranked(market, frame, 10_000)
    control = a.assign(rule=a.same_sizes, public=30, repriced=50)
    assert (compare.attach(a, control).filtered == 50).all()
    with pytest.raises(AssertionError):
        compare.attach(a, control.assign(bid=91))
    with pytest.raises(ValueError, match="sizing"):
        compare.attach(a, control.assign(rule=1))
    with pytest.raises(ValueError, match="aligned"):
        windows(30, 10830)
    assert list(windows(0, 21600)) == [0, 10800]
