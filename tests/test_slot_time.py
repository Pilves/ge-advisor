"""Entry deadline arithmetic, first-release labels and training isolation."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")

from ml.resale import model as resale  # noqa: E402
from ml.roundtrip import selection  # noqa: E402
from ml.roundtrip.market import STEP  # noqa: E402
from ml.roundtrip.outcomes import HORIZON  # noqa: E402
from ml.slot_time import fit, labels, model  # noqa: E402


def estimate(values):
    return {
        "schema": model.SCHEMA,
        "features": list(resale.FIELDS),
        "step": STEP,
        "fit": dict(
            cutoff=3 * HORIZON,
            last_issue=2 * HORIZON - 100,
            last_receipt=3 * HORIZON - 10,
            scales=[0.5, 1.0],
            orders=1,
            horizon=HORIZON,
        ),
        "heads": {
            name: {"base": float(v), "trees": []}
            for name, v in zip(model.COLUMNS, values, strict=True)
        },
    }


def board():
    menu = pd.DataFrame(
        dict(
            ts=[30, 30],
            item_id=[42, 43],
            family=[42, 43],
            buy_limit=[5, 5],
            qty=[5, 5],
            bid=[100, 100],
            ask=[120, 132],
            cost=[500, 500],
            profit=[60, 100],
            hours=[1 / 12, 2],
        )
    )
    menu[list(model.COLUMNS)] = model.deterministic(menu.hours)
    return menu


def test_last_entry_ignores_turnover_then_earlier_screens_can_reverse_it():
    raw = board()
    last = model.rank(raw, 500, 1, 1)
    for name in ("profit", "mean", "release"):
        assert [o.item_id for o in selection.choose(last, 500, 1, set(), {}, name)] == [43]
        assert last[name].tolist() == [60, 100]
    earlier = model.rank(raw, 500, 1, 3)
    assert earlier["release"].tolist() == [220, 100]
    assert earlier["mean"].tolist() == [220, 100]
    assert selection.choose(earlier, 500, 1, set(), {}, "release")[0].item_id == 42
    assert "release" not in raw


def test_estimated_reuse_never_relaxes_real_cash_limit_or_exclusions():
    earlier = model.rank(board(), 500, 1, 3)
    assert not selection.choose(earlier, 499, 1, set(), {}, "release")
    assert not selection.choose(earlier, 500, 0, set(), {}, "release")
    assert not selection.choose(earlier, 500, 1, {42}, {43: 1}, "release")
    assert selection.choose(earlier, 500, 1, set(), {42: 1}, "release")[0].item_id == 43


def test_value_counts_only_first_release_and_money_earned_before_cutoff():
    cdf = np.array([[0.25, 0.75, *([1.0] * 9)]])
    result = model.continuation([10], cdf, [8], [10], 10, 1, 3)
    # 10 + p(1)*V(2) + p(2)*V(1) with V(2) = 10 + 0.25*10.
    assert result.tolist() == [18.125]
    assert model.continuation([10], cdf, [8], [10], 10, 1, 2).tolist() == [12.5]
    assert model.continuation([10], np.zeros_like(cdf), [8], [10], 10, 1, 12).tolist() == [10]


def test_empty_slots_are_worth_zero_and_same_family_is_counted_once():
    cdf = np.ones((4, 11))
    args = ([11, 9, 7, -4], cdf, [1, 1, 2, 3], [40, 20, 20, 20])
    # Full budget takes 11 + 7 across three slots. With 40 GP the best pair earns 9 + 7.
    assert model.continuation(*args, 60, 3, 2).tolist() == [17, 15, 13, -4]
    assert model.continuation(*args, 40, 2, 2).tolist() == [19, 17, 15, -4]


def test_release_chances_are_clipped_and_never_decrease():
    estimate0 = estimate([-1, 0.25, 0.2, 1.2, *([0.0] * 7)])
    a = model.probabilities(estimate0, np.zeros((2, len(resale.FIELDS))))
    assert a.tolist() == [[0, 0.25, 0.25, *([1] * 8)]] * 2
    assert model.deterministic([1 / 12, 1 / 12 + 1e-6, 11 / 12, 1, 2]).sum(axis=1).tolist() == [
        11,
        10,
        1,
        0,
        0,
    ]
    with pytest.raises(ValueError):
        model.probabilities(estimate0, np.zeros((2, len(resale.FIELDS) - 1)))
    estimate0["fit"]["cutoff"] = estimate0["fit"]["last_receipt"]
    with pytest.raises(ValueError):
        model.validate(estimate0)


def test_invalid_distributions_and_cross_time_menus_are_rejected():
    with pytest.raises(ValueError):
        model.rank(board().assign(ts=[30, 330]), 500, 1, 2)
    for n in (0, 13, 1.5):
        with pytest.raises(ValueError):
            model.rank(board(), 500, 1, n)
    for value in (1.1, -0.01, np.inf, np.nan, 0.2):
        bad = np.ones((1, 11))
        bad[0, -1] = value
        with pytest.raises(ValueError):
            model.continuation([50], bad, [1], [50], 100, 1, 3)


def test_two_execution_paths_remain_separate_at_the_deadline():
    releases = fit.indicators(np.array([[1, 24], [2, 5]]))
    assert releases.shape == (2, 2, 11)
    assert releases.mean(axis=1)[0].tolist() == [0.5] * 11
    assert releases.mean(axis=1)[1].tolist() == [0, 0.5, 0.5, 0.5, *([1.0] * 7)]
    for bad in ([[25, 3]], [[0, 3]], [[2.3, 1]], [[2]]):
        with pytest.raises(ValueError):
            fit.indicators(bad)


def test_release_must_reproduce_the_prior_order_even_if_average_time_is_equal(monkeypatch):
    example = SimpleNamespace(
        ts=30,
        item_id=42,
        bid=100,
        ask=115,
        qty=5,
        unit_profit=13,
        gain=0,
        damage=0,
        occupied=2 / 12,
        pending=0,
        lifted=0,
        overrun=0,
        uncapped=0,
    )

    def single(factory, tape, order, issue, edge, scale):
        return 0, 0, (1 if scale == "0.5" else 3) / 12, 0, 0, 0, 0

    monkeypatch.setattr(labels.labels, "one", single)
    assert labels.release(None, None, example) == (1, 3)
    example.damage = 0.1
    with pytest.raises(ValueError, match="disagree"):
        labels.release(None, None, example)


def test_all_outcomes_and_receipts_must_precede_training():
    observed = np.arange(1, 25) * STEP + 15
    market = SimpleNamespace(five=SimpleNamespace(index=lambda ts: ts // STEP, seen=observed))
    f = pd.DataFrame({"ts": [30], "item_id": [42], "available": [observed[-1]]})
    labels.validate_panel(market, f, 2 * HORIZON)
    with pytest.raises(ValueError):
        labels.validate_panel(market, f, HORIZON + 30)
    with pytest.raises(ValueError):
        labels.validate_panel(market, pd.concat([f, f]), 2 * HORIZON)
    with pytest.raises(ValueError):
        labels.validate_panel(market, f.assign(available=2 * HORIZON), 2 * HORIZON)
    observed[1] = 0
    with pytest.raises(ValueError):
        labels.validate_panel(market, f, 2 * HORIZON)


def test_available_time_counts_the_current_opportunity_and_not_missing_menus():
    from ml.slot_time import replay

    opening = board()
    last = opening.assign(ts=30 + 11 * STEP)
    actions = pd.concat([opening, last], ignore_index=True)
    visible = actions[["ts", "item_id"]].copy()
    _, regular = replay.menus_for_start(visible, actions, 0, 500, False)
    assert set(regular) == {30, 30 + 11 * STEP}
    # Only one 100 GP offer fits in this eight-slot wallet, so V = 100 / 8.
    assert regular[30]["release"].tolist() == [72.5, 100]
    broad = pd.concat(
        [opening.assign(item_id=[100 + 2 * j, 101 + 2 * j], family=100 + j) for j in range(8)],
        ignore_index=True,
    )
    _, all_slots = replay.menus_for_start(broad, broad, 0, 4000, False)
    # Eleven possible replacements at 60 GP and one final 100 GP order.
    assert all_slots[30]["release"].tolist() == [760, 100] * 8
    assert regular[30 + 11 * STEP]["release"].tolist() == [60, 100]
    _, first = replay.menus_for_start(visible, actions, 0, 500, True)
    assert set(first) == {30}
    assert first[30]["release"].tolist() == [60, 100]
    _, skipped = replay.menus_for_start(last, last, 0, 500, True)
    assert not skipped


def test_empty_menus_stay_idle_in_all_strategies():
    from ml.slot_time import replay

    no_menu = pd.DataFrame(columns=["ts"])
    assert replay.score(None, no_menu, (None,) * 4, 500).empty
    assert replay.menus_for_start(no_menu, no_menu, 0, 500, False) == ({}, {})
    assert replay.menus_for_start(no_menu, no_menu, 0, 500, True) == ({}, {})


def test_different_order_size_or_release_window_cannot_train():
    outcomes = pd.DataFrame(
        dict(ts=[30], item_id=[42], qty=[4], bid=[100], unit_profit=[11], available=[HORIZON + 50])
    )
    times = outcomes.assign(ask=113, half_steps=4, full_steps=3)
    metadata = dict(
        orders=1,
        menus=1,
        items=1,
        first_issue=30,
        last_issue=30,
        last_receipt=HORIZON + 50,
        cutoff=2 * HORIZON,
    )
    base = {"fit": metadata}
    rows, steps = fit.targets(outcomes, times, base)
    assert rows.equals(outcomes)
    assert steps.tolist() == [[4, 3]]
    with pytest.raises(ValueError):
        fit.targets(outcomes, times.assign(qty=2), base)
    with pytest.raises(ValueError):
        fit.targets(outcomes, times.assign(available=HORIZON + 60), base)
    metadata["cutoff"] = metadata["last_receipt"]
    with pytest.raises(ValueError):
        fit.targets(outcomes, times, base)


def test_paper_planner_rejects_stale_data_and_wrong_decision_times():
    from ml.roundtrip.advise import Budget
    from ml.slot_time.__main__ import plan

    estimator = estimate([0] * len(model.COLUMNS))
    cutoff = estimator["fit"]["cutoff"]
    five = SimpleNamespace(known=lambda at, since: np.array([0]), start=0)
    market = SimpleNamespace(meta={"reconstruct_before": 0}, five=five)
    args = (estimator, {}), Budget(1000, 1000)
    with pytest.raises(ValueError, match="training"):
        plan(market, cutoff - 1, *args, 60)
    with pytest.raises(ValueError, match="checkpoint"):
        plan(market, cutoff, *args, 60)
    for minutes in (0, 6, 65, 5.0):
        with pytest.raises(ValueError, match="minutes"):
            plan(market, cutoff, *args, minutes)
    with pytest.raises(ValueError, match="policy"):
        plan(market, cutoff, *args, 5, "invalid")


def test_paper_planner_keeps_tied_final_orders_and_enforces_account_limits(monkeypatch):
    from ge_advisor.engine.tax import unit_profit
    from ml.roundtrip.advise import Budget
    from ml.slot_time import __main__ as cli

    estimator = estimate([0] * len(model.COLUMNS))
    at = estimator["fit"]["cutoff"]
    five = SimpleNamespace(known=lambda ts, since: np.array([0]), start=at - STEP, seen=[at - 1])
    market = SimpleNamespace(
        meta={"reconstruct_before": 0},
        five=five,
        catalogue=lambda ts: (ts - 1, [(42, "first", False, 5), (43, "second", True, 5)]),
    )
    actions = board().assign(ts=at, hourly=[200, 50], p_pending=[0.0, 1.0])
    actions["unit_profit"] = [unit_profit(100, ask, False) for ask in actions.ask]
    monkeypatch.setattr(cli, "Screen", lambda _: SimpleNamespace(rows=lambda ts: []))
    monkeypatch.setattr(cli.model, "proposals", lambda *args: actions)
    args = market, at, (estimator, {}), Budget(500, 500, slots=1)
    final = [cli.plan(*args, 5, k) for k in ("release", "mean", "profit")]
    assert final[0]["picks"] == final[1]["picks"] == final[2]["picks"]
    pick = final[0]["picks"][0]
    assert pick["item_id"] == 43
    assert pick["p_free_for_new_bid"] == 0
    assert pick["expected_marked_gp"] == pick["release_score_gp"] == 100
    assert cli.plan(*args, 60)["picks"][0]["item_id"] == 42
    reduced = cli.plan(*args[:3], Budget(500, 499, slots=1), 60)
    assert reduced["picks"] == [] and reduced["committed"] == 0
    blocked = cli.plan(*args[:3], Budget(500, 500, slots=1, blocked={42}), 60)
    assert blocked["picks"][0]["item_id"] == 43
    assert not cli.plan(*args[:3], Budget(500, 500, free=0), 60)["picks"]


def test_artifact_loader_rejects_a_mismatched_training_reference(tmp_path):
    import json

    value = estimate([0] * len(model.COLUMNS))
    value["reference"] = "0" * 64
    a = tmp_path / "weights.json"
    b = tmp_path / "reference.json"
    a.write_text(json.dumps(value))
    b.write_text("{}")
    with pytest.raises(ValueError, match="release weights"):
        model.load(a, b, expected="wrong")
    with pytest.raises(ValueError, match="repriced weights"):
        model.load(a, b)


def test_bundled_cdf_has_the_same_training_clock_as_the_repriced_predictor():
    from ml.merchant import registry
    from ml.roundtrip.advise import ASSETS
    from ml.roundtrip.market import midnight

    fit0, reference = model.load(
        ASSETS / "slot-time-20261202.json", registry.ROOT / "resale.json", expected=model.PIN
    )
    assert fit0["reference"] == registry.RESALE
    assert fit0["fit"] == reference["fit"]
    assert fit0["fit"]["cutoff"] == midnight("2026-12-02")
    assert fit0["fit"]["orders"] == 233350
    assert set(fit0["sources"]) == set(reference["sources"]["panels"])
    assert np.all(np.diff(fit0["rates"]) >= 0)
    assert len(fit0["rates"]) == len(model.COLUMNS)
    chances = model.probabilities(fit0, np.zeros((1, len(resale.FIELDS))))
    assert chances.shape == (1, 11)
    assert np.isfinite(chances).all() and (np.diff(chances) >= 0).all()
