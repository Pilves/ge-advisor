import json

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")
pytest.importorskip("sklearn")

from ml.merchant_accounts import (  # noqa: E402
    REFERENCE,
    SCALES,
    TERMS,
    original_accounts,
    verify_actions,
)


def test_identical_prices_quantities_and_ranker_scores():
    order = dict(zip(TERMS, (30, 11, 11, 100, 4, 8, 4, 2, 8), strict=True))
    actions = pd.DataFrame([{**order, REFERENCE: 4.25}])
    original = pd.DataFrame([dict(order, repriced=4.25)])
    assert verify_actions(actions, original) == 0
    with pytest.raises(AssertionError):
        verify_actions(actions, original.assign(qty=3))
    with pytest.raises(ValueError, match="scores"):
        verify_actions(actions, original.assign(repriced=4.26))


def test_identical_controls_include_both_schedules_and_closing_sales(tmp_path):
    models = dict(reference="fitted")
    meta = dict(capital=100_000_000, start=0, stop=86400, market="archive", slots=8)
    proof = dict(meta, models=models)
    checks = {"day": {"inputs": {"reference": "recorded"}}}
    files = []
    trials = {}
    for label in ("sessions", "continuous"):
        detail = dict(gp=20, daily_gp=[20])
        if label == "continuous":
            detail["closing_sale"] = {"units_left": 9}
        results = {m: {"repriced": dict(detail, vs_public={"gp": 4})} for m in SCALES}
        source = dict(
            meta,
            sessions=label == "sessions",
            scores={"day": "recorded"},
            models={"resale": "fitted"},
            results=results,
        )
        path = tmp_path / f"{label}.json"
        path.write_text(json.dumps(source))
        files.append(path)
        trials[label] = {m: {REFERENCE: dict(detail)} for m in SCALES}
    assert original_accounts(trials, files, proof, checks) == 6
    with pytest.raises(ValueError, match="Incomplete"):
        original_accounts(trials, files[:1], proof, checks)
    trials["continuous"]["g0b"][REFERENCE]["closing_sale"] = {"units_left": 11}
    with pytest.raises(ValueError, match="changed"):
        original_accounts(trials, files, proof, checks)


def test_finalize_short_bids_only_at_end_of_account(monkeypatch):
    from collections import Counter
    from types import SimpleNamespace

    from ml import merchant_accounts
    from ml.roundtrip import managed

    book = object.__new__(managed.Managed)
    book.account = SimpleNamespace(
        closed=[SimpleNamespace(bought=2, raises=1, spent=120)],
        open={5: SimpleNamespace(bought=0, raises=0, spent=0)},
    )
    book.slots = 8
    book.count = Counter()
    book.drawdown = 3
    book.occupied = 1500
    state = dict(gp=7, by_item={1: 7}, occupied_s=1500)
    monkeypatch.setattr(book, "equity", lambda *args: state)
    monkeypatch.setattr(merchant_accounts.grade, "_run", lambda *args: None)
    collected = {"a": []}

    def record(short):
        merchant_accounts.roll({"a": book}, collected, None, None, None, 0, 10800, 10800, short)
        return collected["a"][-1]

    assert "bids" not in record(False) and not book.count
    result = record(True)
    assert (result["bids"], result["filled_bids"], result["raised"], result["bought_gp"]) == (
        2,
        1,
        1,
        120,
    )
