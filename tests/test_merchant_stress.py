"""The delay moves entry only. Stock marks cannot create gains."""

from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")

from ml import merchant_stress as stress  # noqa: E402
from ml.roundtrip import managed  # noqa: E402


@pytest.mark.parametrize("offset", [30, 153, 221])
def test_delay_shifts_only_new_buy_arrival(monkeypatch, offset):
    def initialize(self, *args, **kwargs):
        self.account = SimpleNamespace(open={1: SimpleNamespace(buy_at=330)}, cash=2000)

    def place(self, ts, orders):
        for slot, cost in orders:
            self.account.open[slot] = SimpleNamespace(
                ts=ts, buy_at=ts, bar0=600, buy_from=600, next_bar=600
            )
            self.account.cash -= cost

    monkeypatch.setattr(managed.Managed, "__init__", initialize)
    monkeypatch.setattr(managed.Managed, "place", place)
    subject = stress.Delayed(2000, 8, "g0b", delay=offset)
    subject.place(630, [(2, 300), (4, 500)])
    assert subject.account.cash == 1200
    assert subject.account.open[1].buy_at == 330
    for i in [2, 4]:
        bid = subject.account.open[i]
        assert bid.buy_at == 600 + offset
        assert bid.ts == 630 and bid.bar0 == bid.next_bar == bid.buy_from == 600
    with pytest.raises(ValueError):
        subject.place(637, [])
    with pytest.raises(ValueError):
        stress.Delayed(2000, 8, "g0b", delay=300)


@pytest.mark.parametrize(("price", "value", "gp"), [(0, 0, -475), (70, 350, -125), (1000, 500, 25)])
def test_exposure_marks_the_remainder_after_a_partial_sale(monkeypatch, price, value, gp):
    monkeypatch.setattr(stress.wallet, "mark_price", lambda *a: price)
    order = SimpleNamespace(
        ts=30,
        item_id=4151,
        bid=95,
        ask=110,
        qty=10,
        bought=10,
        sold=5,
        raises=1,
        buy_price=100,
        raised_bought=10,
        proceeds=525,
        spent=1000,
        held=5,
        held_cost=500,
        done_at=None,
        relists=[],
    )
    account = SimpleNamespace(closed=[], open={1: order})
    (row,) = stress.exposure(account, None, 3630)
    assert row["gp"] == gp and row["marked"] == value
    assert row["minutes"] == 60 and row["raised_units"] == 10
