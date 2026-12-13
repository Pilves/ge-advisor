"""Reproduce the two original training failures and the morning information boundary."""

import copy
from dataclasses import replace
from io import StringIO

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")
pytest.importorskip("pyarrow")

from ge_advisor.engine import tax  # noqa: E402
from ml.morning_exit import dataset, features, ladder, pricing, recipe, sale  # noqa: E402
from ml.morning_exit.__main__ import counts, listings  # noqa: E402
from ml.morning_exit.clock import BARS, BUY, DAY, DECIDE, START, STEP, visible  # noqa: E402
from ml.morning_exit.tape import Night  # noqa: E402
from ml.overnight.menu import INPUTS  # noqa: E402
from ml.roundtrip.wallet import EXEMPT  # noqa: E402

AT = 100 * DAY + START
ITEMS = (51_001, 51_002)


def example():
    assert not set(ITEMS) & EXEMPT
    starts = AT + np.arange(BARS) * STEP
    prices = np.full((BARS, 2), 110)
    lows = np.full_like(prices, 99)
    lows[:, 1] = 101
    volume = np.full_like(prices, 20)
    bars = Night(
        at=AT,
        items=np.array(ITEMS),
        starts=starts,
        receipts=starts + STEP + 10,
        high=prices,
        hv=volume.copy(),
        low=lows,
        lv=volume.copy(),
        marks=np.array([80, 90]),
    )
    plan = {k: 1.0 for k in INPUTS}
    plan.update(
        ts=AT,
        capital=100_000_000,
        native_pick=True,
        depth=5,
        qty=20,
        bid=100,
        ask=108,
        buy_limit=100,
        unit_profit=6,
        margin=0.06,
    )
    frame = pd.DataFrame([dict(plan, item_id=i, family=i) for i in ITEMS], index=[30, 66])
    return bars, frame


def weights():
    return dict(
        schema=pricing.SCHEMA,
        ladder=pricing.LADDER,
        features=["c_margin"],
        heads={
            "sold": {"base": 0.0, "trees": [[[0, 0.075, 1, 2], [1.0], [0.0]]]},
            "markdown": {"base": 0.0, "trees": []},
        },
        decision=dict(default="planned", delta=0.0),
        fit=dict(
            cutoff=AT - 100,
            last_issue=AT - DAY,
            last_receipt=AT - 200,
            last_catalogue=AT - 300,
            version="v2",
        ),
    )


def test_visible_inputs_survive_poisoned_receipts_prices_and_closing_marks():
    bars, frame = example()
    bars.receipts[BUY - 2] = AT + DECIDE  # late 03:50 print
    bars.receipts[BUY - 1] = AT + DECIDE  # even exactly on time is too late here
    ok = visible(bars.starts, bars.receipts, AT)
    assert np.flatnonzero(ok).tolist() == list(range(BUY - 2))
    clean = replace(
        bars,
        **{k: getattr(bars, k)[ok] for k in ("starts", "receipts", "high", "hv", "low", "lv")},
        marks=None,
    )
    for values in (bars.low, bars.lv, bars.high, bars.hv):
        values[~ok] = 900_000_000
    bars.marks[:] = 1
    units = [20, 0]
    a, b = [features.build(frame, units, n, frame, EXEMPT) for n in (bars, clean)]
    for key in ("x", "asks", "valid", "distinct", "margin"):
        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    results = [pricing.quote(weights(), frame, units, n, frame, EXEMPT) for n in (bars, clean)]
    pd.testing.assert_frame_equal(*results, check_exact=True)
    assert not set(a.names) & {"item_id", "bought", "sold", "gp", "capture", "marked", "loss"}
    assert results[0].listed.tolist() == [True, False]
    orders = listings(frame, results[0], {i: str(i) for i in ITEMS})
    assert orders[0]["ask"] == 109 and orders[0]["if_all_sold"] == 140
    assert orders[1]["ask"] is None and not orders[1]["listed"]
    with pytest.raises(ValueError, match="settlement"):
        sale.control(clean, frame, 10)


def test_separate_candidate_and_evening_margins_and_validate_exported_rows():
    bars, frame = example()
    raw = dataset.table(bars, frame, (10,))
    assert len(raw) == len(ladder.LEVELS) and raw.item_id.unique().tolist() == [ITEMS[0]]
    assert raw.margin.nunique() == 1 and raw.ask_margin.nunique() > 4
    np.testing.assert_array_equal(raw.margin, np.full(len(raw), 0.06, np.float32))
    np.testing.assert_array_equal(
        raw.ask_margin, [tax.unit_profit(100, int(ask)) / 100 for ask in raw.ask]
    )
    g = recipe.Grid(raw, features.PRIMARY)
    fresh = features.build(frame.iloc[:1], [20], bars, frame, EXEMPT)
    np.testing.assert_array_equal(g.table.x, fresh.columns(features.PRIMARY))
    np.testing.assert_array_equal(g.table.margin, fresh.margin)
    result = pricing.predict(weights(), g.table)
    assert g.policy_gp(result["value"], "planned", 0.0) == (140, 1)
    assert g.policy_gp(result["value"], "planned", None) == (120, 0)
    bad = raw.assign(ask_margin=raw.margin)
    with pytest.raises(ValueError, match="margin"):
        dataset.check(bad, raw.margin, dataset.exempt_mask(raw.item_id))


def test_constraints_act_in_the_right_direction_on_every_input():
    bars, frame = example()
    table = features.build(frame, [20, 0], bars, frame, EXEMPT)
    assert not set(features.RISING) & set(features.FALLING)
    order = table.asks[0].argsort()
    for name in table.names:
        x = table.x[0, order, table.names.index(name)]
        if name in features.RISING:
            assert (np.diff(x) >= 0).all()
        elif name in features.FALLING:
            assert (np.diff(x) <= 0).all()
        else:
            assert (x == x[0]).all(), name
    names = ("c_margin", "c_cross_1h", "f_fill")
    assert recipe.constraints(names, -1) == [-1, 1, 0]  # sale share
    assert recipe.constraints(names, 1) == [1, -1, 0]  # markdown
    assert set(features.ASK) == (set(features.RISING) | set(features.FALLING)) & set(
        features.PRIMARY
    )
    result = pricing.predict(weights(), table)
    assert (np.diff(result["sold"][0, order]) <= 0).all() and np.ptp(result["sold"]) > 0


def test_last_fill_is_known_but_first_sale_waits_one_interval():
    bars, frame = example()
    bars.lv[:] = 0
    bars.lv[BUY - 1, 0] = 80
    bars.hv[:] = 0
    bars.hv[BUY, 0] = 9999
    bars.hv[BUY + 1, 0] = 30
    bars.hv[BUY + 2, 0] = 50
    bars.receipts[BUY + 2] += 20  # exactly +30 is past the settlement deadline
    result = sale.control(bars, frame, 10)
    assert result.bought.tolist() == [8, 0] and result.sold.tolist() == [3, 0]
    assert result.gp.tolist() == [3 * 6 - 5 * 20, 0]
    assert result.occupied_s.tolist() == [BARS * STEP, BUY * STEP]
    out = sale.morning(
        bars,
        np.array(ITEMS),
        frame.bid,
        [8, 0],
        np.array([[108, 90], [108, 90]]),
        [False, False],
        10,
    )
    assert out["realized"][0].tolist() == [18, -33]
    assert out["gp"][0].tolist() == [-82, -133]
    assert (out["gp"][1] == 0).all()
    bars.receipts[BUY + 2] -= 1
    after = sale.control(bars, frame, 10)
    assert after.sold.iloc[0] == 8 and after.occupied_s.iloc[0] == (BUY + 3) * STEP


def test_tax_rounding_floor_missing_prints_and_duplicate_asks():
    costs = np.array([1, 49, 50, 98, 99, 245_000_000, 245_000_001, 500_000_000])
    for exempt in (True, False):
        ask = ladder.break_even(costs, exempt)
        for p, c in zip(ask, costs, strict=True):
            assert tax.net_proceeds(int(p), exempt) >= c
            assert tax.net_proceeds(int(p) - 1, exempt) < c
    ref = np.full((BUY, 3), np.nan)
    ref[BUY - 4 : BUY - 1, 0] = [100, 110, 120]
    ref[0, 1] = 100
    med, hours = ladder.reference(ref)
    assert med[:2].tolist() == [110, 100] and np.isnan(med[-1])
    assert hours.tolist() == [1, 8, 0]
    asks, valid, distinct = ladder.ladder(
        np.array([np.nan]), np.array([np.nan]), [49], [48], [False]
    )
    low = ladder.LEVELS.index("low")
    assert not valid[0, low] and not distinct[0, low]
    assert distinct[0, 0] and (asks[0, distinct[0]] == 49).sum() == 1
    assert ladder.rule_asks(asks, valid)[0, low] == 49


def test_price_ties_and_threshold_ties_prefer_fewer_changes():
    bars, frame = example()
    t = features.build(frame, [20, 0], bars, frame, EXEMPT)
    value = np.zeros_like(t.margin)
    chosen, _ = pricing.decide(t, value, "planned", 0.0)
    assert not chosen.any()
    value[:, 0] = -0.003
    chosen, _ = pricing.decide(t, value, "planned", 0.0025)
    assert (t.asks[np.arange(2), chosen] == t.asks.max(axis=1)).all()
    chosen, _ = pricing.decide(t, value, "planned", 0.005)
    assert not chosen.any()
    assert recipe.pick_delta([])[0] is None
    with pytest.raises(ValueError, match="threshold"):
        pricing.decide(t, value, "planned", -1)
    with pytest.raises(ValueError, match="finite"):
        pricing.decide(t, np.full_like(value, np.nan), "planned", 0.0)


@pytest.mark.parametrize("bad", ([True, 0], [-1, 0], [21, 0], [1], [2.5, 0], [0, 0, 0]))
def test_reject_invalid_own_fills(bad):
    bars, frame = example()
    with pytest.raises(ValueError, match="integer"):
        pricing.quote(weights(), frame, bad, bars, frame, EXEMPT)


def test_reject_unmatched_offers_and_contaminated_fits():
    bars, frame = example()
    rows = "item_id,bid,qty,bought\n51002,100,20,0\n51001,100,20,8\n"
    assert counts(StringIO(rows), frame) == [8, 0]
    for wrong in (
        "",
        rows.replace("20,8", "20,21"),
        rows.replace("100", "110"),
        rows.replace("51001", "51002"),
        rows.replace(",8", ",8.0"),
    ):
        with pytest.raises(ValueError):
            counts(StringIO(wrong), frame)
    for change in (
        dict(fold="oof1"),
        dict(last_catalogue=AT),
        dict(last_receipt=AT),
        dict(cutoff=AT + 1),
    ):
        w = copy.deepcopy(weights())
        w["fit"].update(change)
        with pytest.raises(ValueError, match="completed fit"):
            pricing.quote(w, frame, [1, 0], bars, frame, EXEMPT)
    with pytest.raises(ValueError, match="distinct offers"):
        pricing.quote(weights(), frame.assign(bid=101), [1, 0], bars, frame, EXEMPT)
    with pytest.raises(ValueError, match="different indices"):
        pricing.quote(weights(), frame, pd.Series([1, 0]), bars, frame, EXEMPT)


def test_repricing_changes_unit_profit_and_shorter_sale_assumptions_reuse_fills():
    from types import SimpleNamespace

    from ml.morning_exit import replay
    from ml.roundtrip.market import BAR, Grid

    bars, frame = example()
    values = np.empty((BARS, 2), dtype=BAR)
    for k in ("low", "high", "lv", "hv"):
        values[k] = getattr(bars, k)
    values["hv"][BUY + 1 :] = 0
    values["hv"][BUY + 1] = 50
    market = SimpleNamespace(
        five=Grid(AT, STEP, values, bars.receipts), index={i: j for j, i in enumerate(ITEMS)}
    )
    units = replay.purchases(market, AT, frame, 10)
    assert units.tolist() == [20, 0]
    table = features.build(frame, units, bars, frame, EXEMPT)
    paths, _ = replay.settle(market, AT, frame, table, 10, units)
    assert set(paths) == {2, 10, 20, 50}
    for path in paths.values():
        np.testing.assert_array_equal(path.bought, np.repeat(units, len(ladder.LEVELS)))
    for rate, sold in ((2, 1), (10, 5), (20, 10), (50, 20)):
        record = paths[rate]
        assert record.sold.iloc[0] == sold
        assert record.realized.iloc[0] == sold * 6
        assert record.realized.iloc[ladder.LEVELS.index("refresh")] == sold * 7
        assert record.held.iloc[0] == 20 - sold
        assert (record.gp == record.realized + record.marked - record.basis).all()


def test_executable_levels_are_chosen_before_hindsight_and_never_see_sales():
    from ml.morning_exit import replay

    bars, frame = example()
    params = weights()
    params["decision"]["delta_forward"] = None
    units = np.array([20, 0])
    with pytest.raises(ValueError, match="future"):
        replay.decisions(frame, units, bars, frame, {"primary": params})
    seen = visible(bars.starts, bars.receipts, AT)
    public = replace(
        bars,
        **{k: getattr(bars, k)[seen] for k in ("starts", "receipts", "high", "hv", "low", "lv")},
        marks=None,
    )
    table, choices, _ = replay.decisions(frame, units, public, frame, {"primary": params})
    assert set(choices) == set(ladder.RULES) | set(replay.PREDICTED)
    assert all(v[1] == 0 for v in choices.values())
    assert choices["learned_fwd"].tolist() == [0, 0]
    ask = table.asks[np.arange(len(units)), choices["learned"]]
    result = pricing.quote(params, frame, units, public, frame, EXEMPT)
    np.testing.assert_array_equal(result.ask, ask)


def test_earlier_cancellation_drops_only_the_final_purchase_interval():
    from types import SimpleNamespace

    from ml.morning_exit import receipt_check, replay
    from ml.roundtrip.market import BAR, Grid

    bars, frame = example()
    tape = np.empty((BARS, 2), dtype=BAR)
    for name in tape.dtype.names:
        tape[name] = getattr(bars, name)
    tape["lv"][: BUY - 2] = 0
    market = SimpleNamespace(
        index={i: j for j, i in enumerate(ITEMS)}, five=Grid(AT, STEP, tape, bars.receipts)
    )
    short = receipt_check.earlier(market, AT)
    assert np.flatnonzero(short.five.seen != market.five.seen).tolist() == [BUY - 1]
    units = replay.purchases(short, AT, frame, 10)
    assert units.tolist() == [2, 0]
    assert replay.purchases(market, AT, frame, 10).tolist() == [4, 0]
    ask = pricing.quote(weights(), frame, units, bars, frame, EXEMPT)
    tested = receipt_check.settled(market, AT, frame, units, ask)
    assert tested["planned"]["gp"] == 12 and tested["learned"]["gp"] == 14
