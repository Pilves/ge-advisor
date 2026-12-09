import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import owner_winner_evaluation as evaluation  # noqa: E402
from ml import owner_winner_model as model  # noqa: E402


def examples(start, n=40):
    i = np.arange(n)
    ts = start + i
    return pd.DataFrame(
        dict(
            order_id=i,
            item_id=i % 3,
            ts=ts,
            bid=10 + i,
            qty=4 + i,
            label72_valid=True,
            label72_gp=i * 25,
            label72_horizon_ts=ts + model.HORIZON,
            label72_known_ts=ts + model.HORIZON + 10,
            entry_known_ts=ts,
            placed_observed=True,
            features_ok=True,
            latest_receipt_ts=ts - 1,
            net_margin_fraction=i / 100,
            bid_discount_fraction=i / 1000,
            buyer_flow_per_order=i,
            seller_flow_per_order=i + 10,
            seller_move_30m=i / 100,
            spread_fraction=i / 200,
        )
    )


def test_physical_training_gate_and_score_without_sale_data():
    rows = examples(model.FIT_AT - model.HORIZON - 1000)
    expected = model.fit(rows, [1])
    excluded = rows.iloc[:4].copy()
    excluded.label72_gp = 10**10
    excluded.iloc[0, excluded.columns.get_loc("label72_known_ts")] = model.FIT_AT
    excluded.iloc[1, excluded.columns.get_loc("latest_receipt_ts")] = int(excluded.iloc[1].ts)
    excluded.iloc[2, excluded.columns.get_loc("label72_valid")] = False
    excluded.iloc[3, excluded.columns.get_loc("label72_horizon_ts")] -= 1
    assert model.fit(pd.concat([rows, excluded], ignore_index=True), [1]) == expected
    features = rows.drop(columns=[c for c in model.LABEL_COLUMNS if c not in model.KEY])
    scores = model.score(expected, features)
    assert scores.iloc[-1] > scores.iloc[0]
    assert model.score(expected, features.iloc[:1]).iloc[0] == pytest.approx(scores.iloc[0])
    features.loc[0, "latest_receipt_ts"] = features.loc[0, "ts"]
    assert pd.isna(model.score(expected, features).iloc[0])


def test_chance_draws_preserve_stratum_counts_and_include_ties():
    # One deterministic winning ticket plus one draw from two strictly equivalent outcomes.
    frame = pd.DataFrame(
        dict(
            day=[1, 2, 2, 2],
            stake_bin=[1, 2, 2, 9],
            selected=[True, True, False, False],
            large=[1, 0, 0, 1],
            label72_gp=[4, -2, -2, 10**8],
        )
    )
    result = evaluation.random_comparison(frame, draws=15)
    assert result["selected_with_alternatives"] == 1
    assert result["large_count"]["random_95pct"] == [1, 1]
    assert result["marked_gp"]["random_95pct"] == [2, 2]
    assert result["marked_gp"]["upper_tail_p"] == 1


def test_holdout_uses_frozen_single_order_threshold_and_excludes_immature():
    trained = model.fit(examples(model.FIT_AT - model.HORIZON - 1000), [1])
    future = examples(model.TEST_START)
    future.loc[0, "label72_known_ts"] = evaluation.GRADE_THROUGH + 1
    future.loc[1, "ts"] = model.TEST_START - 1
    scores = model.score(trained, future)
    result = evaluation.grade(trained, future)
    take = scores >= trained["detector"]["accept_at"]
    assert result["issued"] == 39
    assert result["all"]["bids"] == 38
    assert result["selected"]["bids"] == take.iloc[2:].sum()
    assert (
        result["selected"]["marked_gp"]
        == future.loc[take & (future.index >= 2), "label72_gp"].sum()
    )


def test_refit_requires_a_new_evaluation_period_and_respects_the_last_issue():
    rows = examples(model.TEST_START)
    fit_at = model.TEST_START + model.HORIZON + 100
    refit = model.fit(rows, [], fit_at=fit_at)
    with pytest.raises(ValueError, match="later test window"):
        evaluation.grade(refit, rows)
    later = examples(fit_at + 1)
    grade = evaluation.grade(
        refit, later, start=fit_at + 1, through=fit_at + model.HORIZON + 200, issue_stop=fit_at + 4
    )
    assert grade["issued"] == grade["all"]["bids"] == 3


def test_empty_forward_window_reports_coverage_without_a_chance_result():
    rows = examples(model.FIT_AT - model.HORIZON - 1000)
    trained = model.fit(rows, [1])
    assert evaluation.grade(trained, rows)["issued"] == 0
    later = examples(model.TEST_START)
    later["label72_valid"] = False
    result = evaluation.grade(trained, later)
    assert result["issued"] == result["issuable_scores"] == 40
    assert result["supported_bids"] == 0
    assert "matched_chance" not in result
