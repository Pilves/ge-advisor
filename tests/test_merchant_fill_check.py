"""Verification fixtures for changing a single simulated purchase assumption."""

from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")

from ml import merchant_fill_check as check  # noqa: E402


def test_purchase_stress_is_local_and_preserves_every_other_setting():
    settings = dict(bands=[1000, 100000, None], scales=[[1.0], [1.5], [2.0]], tails=[0.5, 65, 0])
    sale = object()

    def factory(capital, slots, name):
        assert (capital, slots, name) == (100_000_000, 8, "g0b")
        return SimpleNamespace(account=SimpleNamespace(buy_scale=settings, sell_scale=sale))

    original = check.wallet(factory, "fitted")
    assert original.account.buy_scale is settings
    for name, length in (("short", 0.25), ("none", 0.0)):
        result = check.wallet(factory, name)
        assert result.account.sell_scale is sale
        assert result.account.buy_scale == {**settings, "tails": [length, 65, 0]}
        assert settings["tails"] == [0.5, 65, 0]
    with pytest.raises(ValueError, match="Unknown"):
        check.wallet(factory, "other")
    settings["tails"][0] = 0.75
    with pytest.raises(ValueError, match="Unexpected"):
        check.wallet(factory, "fitted")


def test_only_exact_original_terms_can_receive_the_existing_scores():
    rows = pd.DataFrame([{k: i for k in check.compare.KEYS} for i in [3, 5]])
    rows["repriced"] = [5.0, 8.0]
    for i, name in enumerate(check.CONTROLS):
        rows[name] = [10.0 + i, 20.0 + i]
    proposals = rows[list(check.compare.KEYS)].copy()
    proposals["change"] = 0
    proposals["original"] = rows.repriced
    changed = proposals.copy()
    changed["change"] = -1
    changed["bid"] -= 1
    changed["original"] = 0
    offers = pd.concat([changed, proposals], ignore_index=True)
    data = check.align(offers, rows)
    for k in check.CONTROLS:
        assert data[k].tolist() == [0, 0, *rows[k].tolist()]
    assert "priority" not in offers
    with pytest.raises(AssertionError):
        check.align(offers, rows.iloc[::-1])
    with pytest.raises(AssertionError):
        check.align(offers, rows.assign(repriced=[5, 9]))
