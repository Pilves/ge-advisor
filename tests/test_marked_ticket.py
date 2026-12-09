import json

import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import marked_ticket as study  # noqa: E402

DAY = study.DAY
CUTOFF = study.midnight("2026-11-18")


def menu(ts, gains, hours):
    return [
        {
            "ts": ts,
            "rank": rank,
            "item_id": rank,
            "menu_n": len(gains),
            "ok_half": True,
            "g_half": gain,
            "t_half": duration,
            **dict.fromkeys(study.FEATURES, 0.0),
        }
        for rank, (gain, duration) in enumerate(zip(gains, hours, strict=True), 1)
    ]


def test_frozen_two_part_rate_keeps_losses_and_charges_empty_offers_for_their_time():
    ts = CUTOFF - 2 * DAY + 30
    valid = menu(ts, [0, -30], [1, 2]) + menu(ts + 1800, [120, 0], [4, 5])
    unsupported = menu(ts + 3600, [900_000, 900_000], [1, 1])
    unsupported[-1]["ok_half"] = False
    future = menu(CUTOFF - DAY + 30, [900_000], [1]) + menu(CUTOFF + 30, [900_000], [1])
    model = study.fit(pd.DataFrame(valid + unsupported + future), CUTOFF)
    assert model["fit"]["tickets"] == 4
    assert model["fit"]["negative"] == 1
    assert model["fit"]["last_issue"] == ts + 1800
    # Equal-sized menus and identical features force both rate estimates to sum(G)/sum(T).
    issued = pd.DataFrame(menu(CUTOFF + 30, [0], [1])).drop(columns=["g_half", "t_half", "ok_half"])
    issued["item_id"] = 999
    scored = study.score(json.loads(json.dumps(model, allow_nan=False)), issued)
    assert scored["hurdle"][0] == pytest.approx(90 / 12)
    assert scored["direct"][0] == pytest.approx(90 / 12)
    assert scored["frequency"][0] == 0.25
    with pytest.raises(ValueError, match="before the historical fit"):
        study.score(model, issued.assign(ts=CUTOFF - 1))
    with pytest.raises(ValueError, match="integer item IDs"):
        study.score(model, issued.assign(item_id=0.5))


def test_skewed_menu_sizes_weight_each_clock_once_and_keep_zero_outcomes():
    ts = CUTOFF - 2 * DAY + 30
    rows = menu(ts, [12], [1]) + menu(ts + 1800, [0, -6, 0], [1, 1, 1])
    model = study.fit(pd.DataFrame(rows), CUTOFF)
    sample = pd.DataFrame(rows[:1]).assign(ts=CUTOFF)
    result = study.score(model, sample)
    assert result.hurdle.iloc[0] == pytest.approx((12 - 6 / 3) / 2)


def test_closed_feature_allowlist_and_validated_tree_walk():
    head = {"base": 3.0, "trees": [[[1, 2.0, 1, 2], [-4], [6]], [[1]]]}
    x = np.array([[0, 1], [1, 2], [1, 3]])
    assert study.raw_score(head, x).tolist() == [0, 0, 10]
    with pytest.raises(ValueError, match="Invalid exported split"):
        study.raw_score({"base": 0, "trees": [[[1, 0, 0, 1], [0]]]}, x)
    invalid = pd.DataFrame(menu(CUTOFF, [1], [1])).assign(f9=np.inf)
    with pytest.raises(ValueError, match="finite issue-time"):
        study.feature_matrix(invalid)


def test_missing_training_day_does_not_silently_change_the_fit(tmp_path):
    pytest.importorskip("pyarrow")
    history = tmp_path / "archive.parquet"
    pd.DataFrame(menu(CUTOFF - DAY + 30, [0], [1])).to_parquet(history)
    with pytest.raises(FileNotFoundError, match="2026-11-18.parquet"):
        study.training_inputs(history, CUTOFF, tmp_path, CUTOFF + DAY, CUTOFF + 2 * DAY)
