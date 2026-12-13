"""Small deterministic boundary cases. No market data or player logs are needed."""

import json

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")

from ge_advisor.engine.tax import unit_profit  # noqa: E402
from ml.overnight import grade, menu, model, outcomes, train  # noqa: E402
from ml.overnight.__main__ import DEFAULT, boards  # noqa: E402
from ml.roundtrip.market import BAR, DAY, HOUR, STEP, Grid, Market, midnight  # noqa: E402

TS = midnight("2026-12-03") + menu.START
ITEM = 4151


def market():
    m = Market.__new__(Market)
    m.as_of = None
    m.start = TS - 15 * DAY
    m.stop = TS + outcomes.HORIZON
    m.meta = {"reconstruct_before": 0}
    m._catalogues({TS - 1: [[ITEM, "Test item", True, 10]]})
    n = (m.stop - m.start) // STEP
    seen = m.start + (np.arange(n) + 1) * STEP + 15
    m.five = Grid(m.start, STEP, np.zeros((n, 1), dtype=BAR), seen)
    n = (m.stop - m.start) // HOUR
    bars = np.zeros((n, 1), dtype=BAR)
    bars[:] = (1000, 5000, 1100, 5000)
    for k in range(1, 15):
        before = (TS - k * DAY - m.start) // HOUR
        bars[before : before + 8, 0] = (910, 5000, 1010, 5000)
    m.hour = Grid(m.start, HOUR, bars, m.start + (np.arange(n) + 1) * HOUR + 15)
    return m


def ticket():
    return pd.DataFrame(
        [
            dict(
                item_id=ITEM,
                ts=TS,
                qty=20,
                buy_limit=10,
                ask=110,
                bid=100,
                unit_profit=unit_profit(100, 110),
                depth=5,
            )
        ]
    )


def test_native_and_other_offers_share_a_known_ask_and_respect_clock():
    m = market()
    f, evidence = menu.menu(m, TS, (100_000_000,))
    assert evidence["latest"] < TS
    assert f.depth.tolist() == [5, 1, 3, 8]
    assert f.bid.tolist() == [950, 990, 970, 920]
    assert f.native_pick.all() and f.qty.eq(20).all() and f.ask.eq(1099).all()
    assert f.reach.eq(1).all() and f.exit_support.eq(1).all()
    assert not set(("ts", "item_id", "family", "native_pick")) & set(menu.INPUTS)
    m.hour.seen[m.hour.index(TS) - 1] = TS
    m.hour.bars[m.hour.index(TS) - 1 :] = (10, 10000, 5000, 30000)
    m.five.bars[:] = (10, 3000, 5000, 3000)
    unchanged, audit = menu.menu(m, TS, (100_000_000,))
    pd.testing.assert_frame_equal(unchanged, f)
    assert audit == evidence
    with pytest.raises(ValueError):
        menu.menu(m, TS + 60)
    with pytest.raises(ValueError):
        menu.menu(m, TS, (7,))


def test_allowance_starts_on_first_fill_and_does_not_store_excess_flow():
    flow = np.zeros((outcomes.BUY, 4), dtype=np.int64)
    flow[1, :] = [100, 200, 9, 10]
    flow[2, :] = [1000, 10, 1, 2000]
    flow[49, :] = [500, 300, 300, 300]
    flow[50, :] = [10, 9, 500, 10]
    flow[51, :] = [0, 0, 20, 0]
    result = outcomes.buy_path(flow, np.array([20] * 4), np.array([10] * 4), 10)
    assert result.tolist() == [11, 10, 12, 11]
    with pytest.raises(ValueError):
        outcomes.buy_path(flow, np.full(4, 21), np.full(4, 10), 10)
    with pytest.raises(ValueError):
        outcomes.buy_path(flow, np.full(4, 10), np.full(4, 10), 101)


def test_settlement_enforces_return_reaction_and_caps_mark():
    m = market()
    frame = ticket()
    bars = m.five.bars[m.five.index(TS) :, 0]
    bars[0] = (100, 100, 200, 800)
    bars[50] = (99, 100, 200, 800)
    bars[96] = (30, 200, 120, 200)
    bars[97] = (0, 0, 109.9, 10000)
    bars[98] = (0, 0, 110, 15)
    bars[99] = (0, 0, 110, 15)
    bars[-1] = (70, 500, 0, 0)
    result, info = outcomes.settle(m, TS, frame, (10,))
    one = result[10].iloc[0]
    assert info["available"] == 120 and (one.bought, one.sold, one.held) == (20, 3, 17)
    assert one.occupied_s == outcomes.HORIZON and one.gp == 3 * 8 - 17 * 31
    assert one.marked == 17 * 69
    row = grade.summary(frame, result[10], 10000)
    assert row["cash"] == 10000 + 24 - 1700
    assert row["gp"] == row["cash"] + row["marked"] - 10000
    bars[-1] = (10000, 1, 0, 0)
    capped, _ = outcomes.settle(m, TS, frame, (10,))
    assert capped[10].iloc[0].gp == 24
    bars[97] = (0, 0, 110, 200)
    full, _ = outcomes.settle(m, TS, frame, (10,))
    assert full[10].iloc[0].occupied_s == 98 * STEP and full[10].iloc[0].gp == 160


def test_late_fills_expire_and_incomplete_training_windows_are_excluded():
    m = market()
    pos = m.five.index(TS)
    m.five.bars[pos, 0] = (99, 200, 0, 0)
    m.five.seen[pos] = TS + STEP + 30
    frame = ticket()
    path, stats = outcomes.settle(m, TS, frame, (10,))
    assert stats["available"] == 119
    assert path[10].iloc[0].bought == 0 and path[10].iloc[0].occupied_s == 8 * HOUR
    assert outcomes.labels(m, TS, frame, m.stop + 60)[0] is None
    m.five.seen[pos] -= 1
    assert outcomes.labels(m, TS, frame, m.stop + 30)[0] is None
    y, _ = outcomes.labels(m, TS, frame, m.stop + 31)
    assert y.iloc[0].purchased == y.iloc[0].leftover == 0.5
    assert y.iloc[0].damage == pytest.approx(0.01)


def test_control_boards_isolate_price_and_ranking():
    f, _ = menu.menu(market(), TS, (100_000_000,))
    f["expected_gp"] = [5.0, -1.0, 10.0, 0.0]
    second = f.assign(item_id=2, native_pick=False, expected_gp=[20.0, 30.0, 20.0, 5.0])
    third = f.assign(item_id=3, family=3, native_pick=False, expected_gp=-1.0)
    orders = pd.concat([f, second, third], ignore_index=True)
    for policy, item, depth in (
        ("native", ITEM, 5),
        ("one", ITEM, 1),
        ("three", ITEM, 3),
        ("eight", ITEM, 8),
        ("ml_rank", 2, 5),
        ("depth_only", ITEM, 3),
        ("joint", 2, 1),
    ):
        result = model.pick(orders, policy)
        assert result[["item_id", "depth"]].values.tolist() == [[item, depth]]
    assert model.pick(orders.loc[orders.depth != 3], "three").iloc[0].depth == 5
    assert model.pick(third, "joint").empty
    with pytest.raises(ValueError):
        model.pick(orders.assign(qty=21), "native")
    with pytest.raises(ValueError):
        model.pick(orders.assign(bid=1_000_000), "joint")
    with pytest.raises(ValueError):
        model.pick(orders, "bogus")


def test_exported_predictions_and_conditional_weights():
    frame, _ = menu.menu(market(), TS, (100_000_000,))
    meta = dict(
        last_issue=TS - DAY,
        last_receipt=TS - HOUR,
        last_catalogue=TS - HOUR,
        cutoff=TS,
        captures=list(outcomes.TRAIN),
    )
    fixed = dict(
        schema=model.SCHEMA,
        features=list(menu.INPUTS),
        fit=meta,
        heads={
            key: dict(base=np.log(p), trees=[])
            for key, p in zip(model.HEADS, (0.5, 0.2, 0.1), strict=True)
        },
    )
    pred = model.score(fixed, frame)
    np.testing.assert_allclose(
        pred.expected_gp, frame.qty * 0.5 * (0.8 * frame.unit_profit - 0.02 * frame.bid)
    )
    with pytest.raises(ValueError):
        model.score(fixed, frame.assign(ts=TS - 1))
    with pytest.raises(ValueError):
        model.validate({**fixed, "fit": {**meta, "last_receipt": TS}})
    invalid = frame.copy()
    invalid.loc[0, "margin"] = np.inf
    with pytest.raises(ValueError):
        model.score(fixed, invalid)
    y = pd.DataFrame(dict(purchased=[0.5, 0, 0.4], leftover=[0.1, 0, 0], damage=[0.02, 0, 0]))
    values = list(train.targets(y))
    np.testing.assert_allclose(values[1][2], [0.2, 0])
    np.testing.assert_allclose(values[1][3], [0.5, 0.4])
    np.testing.assert_allclose(values[2][2], [0.2])
    np.testing.assert_allclose(values[2][3], [0.1])
    y.loc[1, "damage"] = 0.01
    with pytest.raises(ValueError):
        list(train.targets(y))


def test_insufficient_data_and_empty_market():
    m = market()
    m.hour.bars[:] = np.zeros((), dtype=BAR)
    frame, _ = menu.menu(m, TS)
    assert frame.empty
    model.validate(json.loads(DEFAULT.read_bytes()))
    ready = boards(m, TS, 100_000_000, json.loads(DEFAULT.read_bytes()))
    assert not any(ready["picks"].values())
    m.five.seen[-1] = 0
    with pytest.raises(ValueError):
        grade.evaluate(m, json.loads(DEFAULT.read_bytes()), TS - menu.START, TS - menu.START + DAY)


def test_single_night_has_no_bootstrap_interval():
    m = market()
    fitted = json.loads(DEFAULT.read_bytes())
    result = grade.evaluate(m, fitted, TS - menu.START, TS - menu.START + DAY, (100_000_000,))
    assert len(result["wallets"]) == len(model.ARMS) * len(outcomes.TEST)
    assert all(w["total"]["vs_native"]["two_day_block_95"] is None for w in result["wallets"])
    assert all(w["total"]["gp"] == 0 for w in result["wallets"])
