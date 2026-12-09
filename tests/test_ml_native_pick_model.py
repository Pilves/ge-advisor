from datetime import UTC, datetime

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")

from ml import native_pick_model as model  # noqa: E402

FIT = int(datetime(2026, 11, 19, tzinfo=UTC).timestamp())
H = 3600


def menu(ts, count=2):
    return [
        dict(
            ts=ts,
            rank=j + 1,
            item_id=100 + j,
            bid=100,
            ask=120,
            qty=10,
            rank_ep=10 + 10 * j,
            unit_profit=17,
            realized_matched_gp=20 + j * 140,
            occupied_minutes=10 + j * 20,
            label_available_at=ts + 2 * H + 25,
        )
        for j in range(count)
    ]


def prior(n=12):
    return [row for i in range(n) for row in menu(FIT - (30 + i) * H)]


def test_gain_target_and_ridge_scale_solved_by_hand():
    # g=20/10; each otherwise identical alternative earned 140 GP extra for 20 extra minutes.
    fitted = model.fit(prior(), FIT)
    delta = np.log1p(20) - np.log1p(10)
    assert fitted.enabled and fitted.gp_per_minute == 2
    np.testing.assert_allclose(fitted.scale, [1, 1, 1, delta, 1])
    np.testing.assert_allclose(fitted.coef, [0, 0, 0, 12 * (140 - 2 * 20) / (12 + 10), 0])
    pick = model.select(fitted, menu(FIT))
    assert pick["item_id"] == 101 and pick["rank"] == 2 and not pick["fallback"]
    assert pick["delta_gp"] == pytest.approx(1200 / 22)
    assert pick["deltas"] == pytest.approx([0, 1200 / 22])


def test_clock_weight_is_one_even_when_one_clock_repeats_a_ticket_profile():
    rows = prior()
    rows[-1].update(bid=109, qty=16, unit_profit=8, rank_ep=-3)
    fit = model.fit(rows, FIT)
    duplicates = [dict(rows[-1], rank=i, item_id=i) for i in (3, 4, 5)]
    changed = model.fit(pd.DataFrame(rows + duplicates).sample(frac=1, random_state=0), FIT)
    assert changed.diagnostics["training_alternatives"] == 15
    np.testing.assert_allclose(fit.scale, changed.scale)
    np.testing.assert_allclose(fit.coef, changed.coef)
    zero = np.zeros(5)
    zero[3] = np.log1p(20) - np.log1p(10)
    varied = np.log1p([109, 109 * 16, 8 * 16, 0, 16]) - np.log1p([100, 1000, 17 * 10, 10, 10])
    np.testing.assert_allclose(changed.scale, np.sqrt((11 * zero**2 + varied**2) / 12))


def test_receipt_boundary_and_missing_or_immature_alt_exclude_the_whole_menu():
    rows = prior(11)
    surviving = menu(FIT - 16 * H, 3)
    rejected = []
    for i, updates in enumerate(
        [
            {"label_available_at": FIT - 300},
            {"label_available_at": None},
            {"label_available_at": FIT + 500},
            {"realized_matched_gp": np.nan},
            {"occupied_minutes": -1},
            {"label_available_at": FIT - 120 * H},
            {"qty": 0},
        ]
    ):
        bad = menu(FIT - (18 + i) * H, 3)
        bad[2].update(updates)
        rejected.extend(bad)
    # The next two issues are maturable from the clock but cannot meet the strict nominal embargo.
    rejected.extend(menu(FIT - 2 * H))
    rejected.extend(menu(FIT))
    rejected.extend(menu(FIT + H))
    surviving[-1]["label_available_at"] = FIT - 301
    fitted = model.fit(rows + rejected + surviving, FIT)
    assert fitted.enabled and fitted.diagnostics["complete_menus"] == 12
    assert fitted.diagnostics["native_matched_gp"] == 240 and fitted.gp_per_minute == 2
    np.testing.assert_allclose(fitted.coef, model.fit(rows + surviving, FIT).coef)


def test_exact_nominal_embargo_is_strict(monkeypatch):
    # Put nominal publication exactly at the cutoff for the final required five-minute bar.
    monkeypatch.setattr(model, "FIVE_KNOWN_S", H)
    rows = prior(11)
    boundary = menu(FIT - 3 * H)
    assert not model.fit(rows + boundary, FIT).enabled
    monkeypatch.setattr(model, "FIVE_KNOWN_S", H - 1)
    assert model.fit(rows + boundary, FIT).enabled


def test_support_fallback_and_missing_rank_cannot_silently_replace_native():
    rows = prior(11)
    uninformative = menu(FIT - 16 * H)
    uninformative[-1]["rank_ep"] = 10
    sparse = model.fit(rows + uninformative, FIT)
    assert sparse.diagnostics["complete_menus"] == 12
    assert sparse.diagnostics["informative_menus"] == 11 and not sparse.enabled
    assert model.select(sparse, menu(FIT))["deltas"] == [0, None]
    trained = model.fit(prior(), FIT)
    missing_middle = menu(FIT, 3)[::2]
    assert model.select(trained, missing_middle)["reason"] == "invalid_menu"
    assert model.select(trained, missing_middle)["item_id"] == 100
    assert not model.fit(rows + menu(FIT - 10 * H, 3)[::2], FIT).enabled
    assert model.select(trained, menu(FIT)[:1])["reason"] == "native_only"
    unknown_score = menu(FIT)
    unknown_score[0]["rank_ep"] = np.nan
    fallback = model.select(trained, unknown_score)
    assert fallback["rank"] == 1 and fallback["reason"] == "invalid_menu"
    unknown_score[0]["qty"] = 30_000
    with pytest.raises(ValueError, match="executable"):
        model.select(trained, unknown_score)
    with pytest.raises(ValueError, match="native rank 1"):
        model.select(trained, menu(FIT)[1:])


def test_no_fills_are_valid_and_exact_ties_follow_native_order():
    rows = prior()
    for ticket in rows:
        ticket["realized_matched_gp"] = 0
    tie = model.fit(rows, FIT)
    assert tie.enabled and tie.gp_per_minute == 0
    assert model.select(tie, menu(FIT)[::-1])["rank"] == 1
    positive = model.fit(prior(), FIT)
    eligible = menu(FIT, 3)
    eligible[-1]["rank_ep"] = eligible[1]["rank_ep"]
    assert model.select(positive, eligible[::-1])["rank"] == 2
    # Selection has no reason to read any future payoff or receipt.
    for item in eligible:
        for field in model.OUTCOME:
            item.pop(field)
    assert model.select(positive, eligible)["rank"] == 2


def test_empty_history_zero_slot_time_and_wrong_fit_date():
    assert model.select(model.fit([], FIT), menu(FIT))["fallback"]
    rows = prior()
    for ticket in rows:
        ticket["occupied_minutes"] = 0
    zero = model.fit(rows, FIT)
    assert zero.gp_per_minute is None and not zero.enabled
    with pytest.raises(ValueError, match="midnight"):
        model.fit(prior(), FIT + 1)
    for ts in (FIT - H, FIT + 24 * H):
        with pytest.raises(ValueError, match="UTC date"):
            model.select(zero, menu(ts))
