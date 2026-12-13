"""A repeatable paper decision. Pricing and accounting use separate data."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml.checkin_exit import book, execution, forward, settlement  # noqa: E402
from ml.checkin_study.tape import Tape  # noqa: E402
from ml.roundtrip.market import BAR, DAY, HOUR, STEP, Grid  # noqa: E402

ITEM = 4151
TIME = 20 * DAY


def issue():
    def grid(step):
        n = TIME // step
        seen = (np.arange(n) + 1) * step + 10
        rows = np.zeros((n, 1), dtype=BAR)
        rows[:, 0] = (96, 123, 108, 500)
        return Grid(0, step, rows, seen)

    stock = dict(item=ITEM, family=ITEM, price=96, qty=300, limit=150, exempt=False, cost=28800)
    tape = Tape(SimpleNamespace(index={ITEM: 0}, five=grid(STEP), hour=grid(HOUR)))
    fit = dict(
        schema="checkin-sale-v1",
        fit=dict(last_input=1, last_target=2, cutoff=3, directions=list(book.DIRECTION)),
        features=list(book.FEATURES),
        heads={k: dict(base=0.1, trees=[[[0.0]]] * 160) for k in ("sold", "loss")},
    )
    return tape, stock, fit


def decide():
    tape, order, fit = issue()
    return forward.prices(tape, fit, [order], start=TIME - 9 * HOUR + STEP, t=TIME, hours=12)


def market():
    return SimpleNamespace(
        begin=TIME + STEP,
        end=TIME + 12 * HOUR,
        mark=lambda i: 80,
        sell=lambda i, p, n, r: min(n, 10) if p else 0,
    )


def test_seven_exact_paper_settings():
    data = decide()
    assert data["valid"] == data["expected"] == 107
    assert len(data["positions"]) == 7
    a = {row["rate"]: row for row in data["positions"]}
    assert a["100-100"]["bought"] == 300 and a["100-100"]["choices"]["quartile"] == 108
    assert not a["100-0"]["bought"] and not any(a["100-0"]["choices"].values())
    assert a["100-10"]["bought"] == 131


def test_strict_receipt_deadline():
    tape, order, fit = issue()
    tape.market.five.seen[-1] = TIME + 30
    data = forward.prices(tape, fit, [order], start=TIME - STEP, t=TIME, hours=12)
    assert data["valid"] == 0 and data["expected"] == 1
    assert all(not x["bought"] for x in data["positions"])


def test_exact_order_fields():
    tape, order, fit = issue()
    for orders in ([], [order, order], [dict(order, exempt=True)], [dict(order, cost=1)]):
        with pytest.raises(ValueError):
            forward.prices(tape, fit, orders, start=TIME - STEP, t=TIME, hours=12)


def test_sale_window_and_no_hidden_uplift():
    data = decide()
    venue = market()
    result = settlement.grade(data, venue, execution.MAIN, "quartile")
    assert result["realized"] == 100
    assert result["cash"] == 28000000 - 300 * 96 + 1060
    assert result["gp"] == 100 - 290 * 16
    assert result["stock"] == 290 * 96
    assert result["gp"] == result["cash"] + result["marked"] - 28000000
    venue.mark = lambda i: 10000
    positive = settlement.grade(data, venue, execution.MAIN, "quartile")
    assert positive["gp"] == positive["realized"] == 100
    strict = settlement.grade(data, venue, execution.STRICT, "learned")
    assert strict["cash"] == 28000000 and not strict["stock"]
    venue.begin = TIME
    with pytest.raises(ValueError):
        settlement.grade(data, venue, execution.MAIN, "learned")


def test_outcome_guardrails():
    data = decide()
    venue = market()
    with pytest.raises(ValueError):
        settlement.grade(data, venue, execution.MAIN, "oracle")
    with pytest.raises(ValueError):
        settlement.grade(data, venue, execution.MAIN, "learned", initial=1)
    data["positions"].append(data["positions"][0])
    with pytest.raises(ValueError):
        settlement.grade(data, venue, execution.MAIN, "learned")
