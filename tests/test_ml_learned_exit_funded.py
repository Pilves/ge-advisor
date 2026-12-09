import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from ml import learned_exit_funded as funded  # noqa: E402


def test_price_selection_uses_each_wallet_native_size_and_preserves_controls(monkeypatch):
    sizes = {(0.5, "learned_exit"): 3, (1, "learned_exit"): 9, (0.5, "engine"): 4, (1, "engine"): 8}
    calls = []

    def selected(accounts, *_):
        return {k: [dict(bid=100, ask=110, qty=size)] for k, size in accounts.items()}

    def price(order):
        calls.append(order["qty"])
        return dict(order, ask=111)

    monkeypatch.setattr(funded.bank, "select_all", selected)
    orders = funded.funded_orders(sizes, None, None, None, price)
    assert calls == [3, 9]
    assert orders[(0.5, "engine")] == [dict(bid=100, ask=110, qty=4)]
    assert orders[(1, "engine")] == [dict(bid=100, ask=110, qty=8)]
    assert orders[(0.5, "learned_exit")] == [dict(bid=100, ask=111, qty=3)]
    assert orders[(1, "learned_exit")] == [dict(bid=100, ask=111, qty=9)]
