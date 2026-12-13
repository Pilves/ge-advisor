"""One-GP changes, comparable orders and preservation of the unchanged forecast."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")

from ml.entry_price import fit, labels, model, replay  # noqa: E402
from ml.resale import model as resale  # noqa: E402
from ml.roundtrip import selection  # noqa: E402


def constant(number):
    return {"base": float(number), "trees": []}


def initial(bid=100, qty=4, edge=4):
    orders = pd.DataFrame(
        dict(
            ts=[30],
            item_id=[42],
            family=[42],
            buy_limit=[100],
            qty=[qty],
            bid=[bid],
            ask=[106],
            cost=[qty * bid],
            unit_profit=[edge],
        )
    )
    x = np.zeros((1, len(resale.FIELDS)))
    base = dict(
        gain=constant(np.log(0.5)),
        damage=constant(-1000),
        occupied=constant(0.5),
        pending=constant(-1000),
    )
    changes = {a: {k: constant(0) for k in labels.OUTCOMES} for a in labels.CHANGES}
    return orders, x, base, changes


def test_neighbors_keep_all_three_prices_within_the_same_price_band():
    bids = np.array([1, 2, 50, 998, 999, 1000, 1001])
    assert labels.eligible(bids, 1, -1).tolist() == [False, True, True, True, False, False, False]
    assert not labels.eligible(bids, 1, 1).any()
    assert labels.eligible(bids, 2, 1).tolist() == [False, True, True, True, False, False, False]
    with pytest.raises(ValueError):
        labels.eligible(23, 1, 0)
    assert not labels.eligible(500, 0, -1)


def test_same_stack_can_never_duplicate_a_family_or_overspend_at_another_price():
    rows = model.expand(*initial(), 500)
    assert rows.cost.tolist() == [400, 396, 404]
    assert rows.bid.tolist() == [100, 99, 101]
    assert rows.unit_profit.tolist() == [4, 5, 3]
    assert rows.gp.tolist() == [8, 10, 6]
    assert rows.score.tolist() == [16, 20, 12]
    assert rows.original.tolist() == [16, 0, 0]
    assert rows.lower.tolist() == [0, 20, 0]
    assert rows.higher.tolist() == [0, 0, 12]
    assert np.array_equal(rows.price_only, rows.joint)
    for rule in model.ARMS:
        assert len(selection.choose(rows, 500, 3, set(), {}, rule)) == 1
        assert not selection.choose(rows, 395, 3, set(), {}, rule)
        assert not selection.choose(rows, 500, 3, {42}, {}, rule)
        assert not selection.choose(rows, 500, 3, set(), {42: 97}, rule)
    assert selection.choose(rows, 396, 3, set(), {}, "joint")[0].bid == 99
    assert not selection.choose(rows, 400, 1, set(), {}, "higher")


def test_extra_fills_can_pay_for_the_higher_bid_and_make_it_the_only_best_choice():
    inputs = initial()
    inputs[-1]["higher"]["gain"] = constant(0.5)
    menu = model.expand(*inputs, 500)
    assert menu.joint.tolist() == [16, 20, 24]
    assert selection.choose(menu, 500, 1, set(), {}, "joint")[0].bid == 101
    assert selection.choose(menu, 500, 1, set(), {}, "price_only")[0].bid == 99
    assert selection.choose(menu, 500, 1, set(), {}, "original")[0].bid == 100
    inputs[-1]["higher"]["pending"] = constant(2)
    menu = model.expand(*inputs, 500)
    assert menu.hours.iloc[-1] == 2
    assert menu.pending.iloc[-1] == 1
    assert menu.joint.iloc[-1] == pytest.approx(12 / 2.25)
    assert selection.choose(menu, 500, 1, set(), {}, "joint")[0].bid == 99


def test_exact_score_tie_keeps_original_bid_despite_cheaper_price():
    inputs = initial()
    inputs[-1]["lower"]["occupied"] = constant(0.125)
    menu = model.expand(*inputs, 500)
    assert menu.score.iloc[0] == menu.score.iloc[1]
    assert menu.joint.iloc[1] == 0
    assert selection.choose(menu, 500, 1, set(), {}, "joint")[0].bid == 100
    assert selection.choose(menu, 500, 1, set(), {}, "lower")[0].bid == 99


def test_no_higher_bid_when_margin_is_thin_or_allocation_would_be_violated():
    for edge, cap in [(1, 500), (4, 400)]:
        menu = model.expand(*initial(edge=edge), cap)
        assert menu.bid.tolist() == [100, 99]
        assert selection.choose(menu, 500, 1, set(), {}, "higher")[0].bid == 100
    expensive = model.expand(*initial(bid=1000), 4000)
    assert len(expensive) == 1
    for key in model.ARMS:
        assert expensive[key].iat[0] == expensive.score.iat[0]


def test_empty_and_duplicate_menus_cannot_create_offers():
    inputs = initial()
    f, x, b, a = inputs
    menu = model.expand(*inputs, 500)
    assert list(replay.choices(f, menu)) == [30]
    with pytest.raises(ValueError):
        replay.choices(f, pd.concat([menu, menu]))
    with pytest.raises(ValueError):
        replay.prices_by_time(pd.concat([f, f]))
    with pytest.raises(ValueError):
        model.expand(f.assign(cost=401), x, b, a, 500)
    with pytest.raises(ValueError):
        model.expand(f, x[:, :-1], b, a, 500)
    with pytest.raises(ValueError):
        model.expand(f.assign(qty=4.0), x, b, a, 500)
    assert replay.choices(f, pd.DataFrame(columns=["ts"])) == {}


def test_paired_outcome_records_use_actual_tax_and_two_execution_paths(monkeypatch):
    center = dict(
        ts=30,
        item_id=42,
        bid=100,
        ask=106,
        qty=4,
        unit_profit=4,
        available=7500,
        gain=0.5,
        damage=0,
        occupied=1,
        pending=0,
        lifted=0,
        overrun=0,
        uncapped=8,
    )
    calls = []

    def record(factory, market, order, at, edge, scale):
        calls.append((order.bid, order.qty, at, edge, scale))
        return 0.5, 0, 1, 0, 0, 0, 2 * edge

    monkeypatch.setattr(labels.labels, "one", record)
    frame = pd.DataFrame([center])
    outcomes = labels.pairs(None, None, frame)
    assert len(calls) == 6 and set(scale for *_, scale in calls) == {"0.5", "1.0"}
    assert calls[-1] == (101, 4, 30, 3, "1.0")
    assert outcomes.change.tolist() == [-1, 1]
    assert outcomes.raw_gp.tolist() == [10, 6]
    with pytest.raises(ValueError, match="reproduce"):
        labels.pairs(None, None, frame.assign(uncapped=7))
    with pytest.raises(ValueError, match="tax"):
        labels.pairs(None, None, frame.assign(unit_profit=5))


def test_matched_learning_refuses_shifted_rows_and_different_quantities():
    frame = pd.DataFrame(
        [
            dict(
                ts=30,
                item_id=42,
                bid=100,
                ask=106,
                qty=4,
                unit_profit=4,
                available=7500,
                gain=0.5,
                damage=0,
                occupied=1,
                pending=0,
            )
        ]
    )
    matrix = frame[list(labels.OUTCOMES)].add_prefix("target_")
    other = frame.assign(change=-1, gain=0.25, occupied=0.5)
    active, diff = fit.match(matrix, frame, other, -1)
    assert active.tolist() == [True]
    assert diff["gain"].tolist() == [-0.25] and diff["occupied"].tolist() == [-0.5]
    for key in ("qty", "bid", "ts", "item_id", "ask", "available"):
        with pytest.raises(ValueError):
            fit.match(matrix, frame, other.assign(**{key: 0}), -1)
    with pytest.raises(ValueError):
        fit.match(matrix, frame, other.assign(damage=np.inf), -1)
    with pytest.raises(ValueError):
        fit.match(matrix.assign(target_gain=1), frame, other, -1)


def test_initial_concession_is_distinct_from_a_later_revision():
    ticket = SimpleNamespace(ts=30, item_id=42, bid=99, buy_price=105, bought=3)
    wallet = SimpleNamespace(account=SimpleNamespace(open={0: ticket}, closed=[]))
    totals = {"bids": 1, "gp": 3, "by_item": {42: 3}}
    counts = replay.shifted(wallet, totals, {(30, 42): 100}, "joint")
    assert counts == dict(lower=1, higher=0, unchanged=0, filled_lower=1, filled_higher=0)
    with pytest.raises(ValueError):
        replay.shifted(wallet, totals, {(30, 42): 100}, "original")


def test_bundled_price_changes_reuse_the_same_market_and_horizon(tmp_path):
    from ml.entry_price.__main__ import DEFAULT, plan
    from ml.merchant import registry
    from ml.roundtrip.advise import Budget
    from ml.roundtrip.market import midnight

    path = registry.ROOT / "resale.json"
    fits = model.load(DEFAULT, path, expected=model.PIN)
    estimate, reference = fits
    cutoff = midnight("2026-12-02")
    assert estimate["reference"] == registry.RESALE
    assert estimate["fit"] == reference["fit"]
    assert estimate["fit"]["cutoff"] == cutoff
    assert set(estimate["pairs"]) == set(reference["sources"]["panels"])
    assert 0 < estimate["higher"] < estimate["lower"] < estimate["fit"]["orders"]
    budget = Budget(100000000, 5000000, free=2)
    fake = SimpleNamespace(meta={"reconstruct_before": 0})
    with pytest.raises(ValueError, match="after training"):
        plan(fake, cutoff - 1, fits, budget)
    with pytest.raises(ValueError, match="rule"):
        plan(fake, cutoff, fits, budget, "missing")
    copy = tmp_path / "altered.json"
    copy.write_bytes(DEFAULT.read_bytes() + b" ")
    with pytest.raises(ValueError, match="weights"):
        model.load(copy, path, expected=model.PIN)
    with pytest.raises(ValueError, match="baseline"):
        model.load(DEFAULT, copy, expected=model.PIN)
