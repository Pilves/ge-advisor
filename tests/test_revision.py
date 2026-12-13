"""Small fixed examples of a revised bid, information clocks, and action values."""

import json
from collections import Counter
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")

from ge_advisor.settings import load_params  # noqa: E402
from ml import bid_replay  # noqa: E402
from ml.revision import decision, model, pairs, replay  # noqa: E402
from ml.roundtrip import managed  # noqa: E402
from ml.roundtrip.market import BAR, STEP, Grid  # noqa: E402

TS = 20 * STEP + 30
ITEM = 4151


def proposal():
    old = SimpleNamespace(
        ts=TS,
        item_id=ITEM,
        bid=1000,
        ask=1200,
        buy_price=1000,
        buy_at=TS,
        buy_qty=100,
        buy_filled=20,
        qty=100,
        spent=20000,
        bought=20,
        raises=0,
        exempt=False,
    )
    new = SimpleNamespace(buy_price=1050, buy_qty=70, buy_filled=0)
    return old, new


def tape():
    bars = np.zeros((32, 1), dtype=BAR)
    seen = (np.arange(32) + 1) * STEP + 15
    bars[:] = (1040, 20, 1150, 30)
    return SimpleNamespace(five=Grid(0, STEP, bars, seen), index={ITEM: 0})


def test_price_support_and_observations_are_known_at_the_decision():
    market = tape()
    old, new = proposal()
    params = load_params("session")
    at = TS + 3 * STEP
    market.five.seen[22] = at
    original = decision.evidence(market, old, new, at, params)
    x = dict(zip(decision.FIELDS, original, strict=True))
    assert x["new_stake"] == 93500 and x["remaining"] == 70 and x["retained_size"] == 0.875
    assert x["age"] == 3 and x["entry_supported"] == 1 and x["bought_share"] == 0.2
    assert x["entry_known"] == 11 and x["now_known"] == 10 and x["during_known"] == 2
    assert x["during_repeat_demand"] == pytest.approx(30 / 70)
    market.five.bars[22:] = (9000, 500, 11000, 5000)
    assert decision.evidence(market, old, new, at, params) == original
    market.five.seen[22] = at - 1
    assert decision.evidence(market, old, new, at, params) != original
    new.buy_price = 1000
    with pytest.raises(ValueError):
        decision.evidence(market, old, new, at, params)


def test_known_price_jump_can_wipe_out_the_planned_profit():
    old, new = proposal()
    new.buy_price = 1195
    x = dict(
        zip(
            decision.FIELDS,
            decision.evidence(tape(), old, new, TS + STEP, load_params("session")),
            strict=True,
        )
    )
    assert x["remaining_margin"] < 0 and x["entry_supported"] == 0
    assert x["entry_profitable"] == x["entry_repeat_demand"] == 0
    assert "item_id" not in x and "scale" not in x and "available" not in x


def test_scalar_and_matrix_scores_agree_and_time_can_reverse_a_raise():
    old, new = proposal()
    x = decision.evidence(tape(), old, new, TS + STEP, load_params("session"))
    heads = {
        k: dict(base=v, trees=[[[model.STAKE, 500, 1, 2], [1.0], [0.0]]])
        for k, v in zip(model.HEADS, (np.log(0.02), np.log(0.01), 0.1), strict=True)
    }
    gp, h = model.values(heads, x)
    assert gp == pytest.approx(935) and h == pytest.approx(0.1)
    np.testing.assert_allclose(np.array(model.batch(heads, np.array([x]))).ravel(), [gp, h])
    assert model.decide(heads, x, "unpriced")
    assert not model.decide(heads, x, "learned")
    with pytest.raises(ValueError):
        model.values(heads, x[:-1])
    fit = json.loads(replay.DEFAULT.read_bytes())
    model.validate(fit)
    np.testing.assert_allclose(
        np.array(model.batch(fit["heads"], np.array([x]))).ravel(), model.values(fit["heads"], x)
    )
    with pytest.raises(ValueError):
        replay.extra(fit, None, fit["fit"]["cutoff"] - 1, fit["fit"]["cutoff"] + 86400)


def test_decline_reaches_the_same_state_before_it_is_allowed(monkeypatch):
    old, new = proposal()
    market = tape()
    monkeypatch.setattr(decision, "factory", lambda *a: None)
    experiment = pairs.Choices(market, TS + 24 * STEP)
    experiment.position = experiment.reject = 0
    args = old, new, TS + STEP, load_params("session")
    assert experiment.judge(*args)
    experiment.position = 0
    experiment.reject = 1
    assert not experiment.judge(*args)
    experiment.position = 0
    new.buy_price += 1
    with pytest.raises(ValueError):
        experiment.judge(*args)


def test_reporting_a_running_wallet_does_not_count_a_bid_twice():
    ticket = SimpleNamespace(bought=0, sold=0, qty=1, spent=0, raises=0, raised_bought=0)
    account = SimpleNamespace(
        closed=[ticket], open={}, holdings=lambda: {}, refused=0, partial_refused=0
    )
    w = managed.Managed.__new__(managed.Managed)
    w.count = Counter()
    w.account = account
    w.slots = 1
    w.occupied = STEP
    w.drawdown = 0
    w.equity = lambda m, t: {"gp": 0, "by_item": {}}
    books = {("standard", "priority"): w}
    first = bid_replay.snapshot(books, None, TS, TS + STEP)
    later = bid_replay.snapshot(books, None, TS, TS + 2 * STEP)
    for result in (first, later):
        assert result["results"]["priority"]["standard"]["outcome"]["bids"] == 1
    assert not w.count
