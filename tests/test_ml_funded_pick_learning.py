import math

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from ml import funded_pick_learning as study  # noqa: E402


def item(ts, i, *, signal=False):
    return dict(
        ts=ts,
        item_id=i,
        supported=True,
        receipts_before=ts,
        feature_mode="issue_receipts",
        signal=signal,
        reference_low=10,
        distance_to_low=0.01,
        headroom=0.03,
        turning=True,
        spread_fraction=0.04,
        seller_units=100,
        buyer_units=200,
    )


def test_duration_weighted_leaf_estimates_the_ratio_of_gp_to_time(monkeypatch):
    fit = study.FITS[0]
    cutoff = fit - study.swing.GAP
    stamps = [fit - k * 86400 for k in (2, 3, 4)]
    catalogue = {i: {"limit": 1} for i in range(1, 41)}

    class Outcome:
        def __init__(self, conn, before):
            assert before == cutoff

        def coverage(self, ts):
            return {"available_at": ts + study.swing.GAP + 15 if ts in stamps else None}

        def settle(self, ts, i, bid, qty):
            assert qty == 1
            short = ts == stamps[0]
            return {
                "available_at": ts + study.swing.GAP + 15,
                "realized_matched_gp": 100 if short else -10,
                "reserved_minutes": 30 if short else 270,
            }

    def historical(tape, ts, *, training_cutoff):
        assert training_cutoff == cutoff
        return [
            dict(item(ts, i), receipts_before=cutoff, feature_mode="training_backfill")
            for i in catalogue
        ]

    monkeypatch.setattr(study, "SwingTape", Outcome)
    monkeypatch.setattr(study, "candidates", historical)
    trained = study.train(None, None, catalogue, fit)
    assert trained.audit["rows"] == 120 and trained.audit["latest_required_receipt"] < cutoff
    assert trained.pooled == pytest.approx(1 / 3)
    _, scores, _ = study.choices([item(fit, 2)], catalogue, trained, fit)
    assert scores["learned"] == pytest.approx(60 * (100 - 10 - 10) / (30 + 270 + 270))
    assert not math.isclose(scores["learned"], (200 - 2 * 60 * 10 / 270) / 3)


def test_all_market_and_rebound_search_use_separate_pools_and_can_abstain():
    class Quotes:
        def predict(self, rows):
            return [7.0, 7.0, -0.5]

    t = study.FITS[0]
    rows = [item(t, 3, signal=True), item(t, 2, signal=True), item(t, 1)]
    limits = {i: {"limit": 10} for i in (1, 2, 3)}
    trained = study.Fitted(t, Quotes(), {3: 0.7}, 0.1, {})
    choices, _, n = study.choices(rows, limits, trained, t)
    assert n == 3 and {k: v[0] for k, v in choices.items()} == {
        "learned": 1,
        "learned_rebound": 2,
        "frequency": 3,
    }
    trained.model = None
    picks, _, _ = study.choices(rows, limits, trained, t)
    assert set(picks) == {"frequency"}
    with pytest.raises(ValueError, match="issue-time"):
        study.choices([dict(rows[0], feature_mode="training_backfill")], limits, trained, t)


def test_negative_score_does_not_become_a_buy_and_latest_fold_cannot_score_earlier():
    class Negative:
        def predict(self, rows):
            return [-1.0] * len(rows)

    t = study.FITS[1]
    fit = study.Fitted(t, Negative(), {}, 0.1, {})
    quotes, _, _ = study.choices([item(t, 2, signal=True)], {2: {"limit": 40}}, fit, t)
    assert set(quotes) == {"frequency"}
    with pytest.raises(ValueError, match="fit date"):
        study.choices([], {}, fit, t - 3600)
