"""Small fixed examples of a bid revision and reservation rollback."""

from functools import partial
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

from ge_advisor.settings import load_params  # noqa: E402
from ml import bid_support as guard  # noqa: E402
from ml.roundtrip.market import BAR, STEP, Grid  # noqa: E402

AT = 14 * STEP + 30
ITEM = 4151


def tape():
    bars = np.zeros((16, 1), dtype=BAR)
    seen = np.arange(1, 17) * STEP + 15
    grid = Grid(0, STEP, bars, seen)
    for i, price in ((1, 1), (3, 122), (5, 112.9), (9, 155), (10, 111), (13, 1000), (14, 999)):
        bars[i, 0] = (0, 0, price, 3)
    seen[13] = AT
    return SimpleNamespace(five=grid, index={ITEM: 0})


def test_lower_median_uses_only_completed_prior_publications():
    market = tape()
    assert guard.support(market, AT, ITEM, 150) == 112
    assert guard.support(market, AT, ITEM, 110) == 110
    market.five.bars[5, 0]["hv"] = 0
    assert guard.support(market, AT, ITEM, 200) == 122
    market.five.seen[3] = 0
    assert guard.support(market, AT, ITEM, 200) is None


def test_keep_respects_tax_and_engine_margin_on_a_raise():
    params = load_params("session")
    market = tape()
    t = SimpleNamespace(ts=AT, item_id=ITEM, buy_price=90, ask=140, exempt=False)
    assert guard.keep(market, t, 107, params, "supported")
    assert not guard.keep(market, t, 108, params, "supported")
    t.exempt = True
    assert guard.keep(market, t, 108, params, "supported")
    t.ask = 110
    assert not guard.keep(market, t, 108, params, "supported")
    for mode in guard.POLICIES:
        assert guard.keep(None, t, 90, params, mode)
        assert guard.keep(None, t, 88, params, mode)
    assert guard.keep(None, t, 190, params, "standard")
    assert not guard.keep(None, t, 95, params, "decline")
    with pytest.raises(ValueError):
        guard.keep(None, t, 95, params, "unknown")


class Account:
    def _manage_buy(self, slot, t, d, recent, history, stale, params):
        self.cash += t.unspent
        t.buy_price = 108
        t.unspent = (10 - t.bought) * 108
        self.cash -= t.unspent

    def cancel_buy(self, slot, d):
        t = self.open[slot]
        assert not t.buy_done
        t.buy_done = True
        self.cash += t.unspent
        t.unspent = 0
        if not t.held:
            del self.open[slot]


@pytest.mark.parametrize("filled", [0, 3])
@pytest.mark.parametrize("policy", guard.POLICIES)
def test_refund_only_unfilled_balance(monkeypatch, filled, policy):
    def make(market, stop):
        return partial(guard.managed.Managed, live=SimpleNamespace(Account=Account))

    monkeypatch.setattr(guard.managed, "wrapper", make)
    maker = guard.factory(tape(), AT + 600, policy)
    account = maker.keywords["live"].Account()
    account.cash = 150
    order = SimpleNamespace(
        ts=AT,
        item_id=ITEM,
        buy_price=90,
        ask=140,
        exempt=False,
        unspent=(10 - filled) * 90,
        spent=filled * 90,
        bought=filled,
        held=filled,
        buy_done=False,
    )
    account.open = {0: order}
    account._manage_buy(0, order, AT + 300, None, None, False, load_params("session"))
    if policy == "standard":
        assert account.cash + account.open[0].unspent == 150 + (10 - filled) * 90
        assert account.refused == 0 and account.open[0].buy_price == 108
        return
    assert account.cash == 150 + (10 - filled) * 90
    assert account.refused == 1 and account.partial_refused == int(filled > 0)
    if not filled:
        assert not account.open
    else:
        t = account.open[0]
        assert t.buy_done and t.held == filled and t.spent == 90 * filled and t.unspent == 0
        assert t.buy_price == 90
