import pytest

np = pytest.importorskip("numpy")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import hourly_regime as hr  # noqa: E402
from ml import technical_item_effects as identity  # noqa: E402
from ml import technical_signals as ta  # noqa: E402


def batch(time, n):
    i = np.arange(n)
    data = {
        "ts": time + i * ta.HOUR,
        "item_id": 100 + i % 4,
        "reference_gp": 200,
        "label": (i % 4 == 0).astype(float),
    }
    for j, col in enumerate(hr.BASE + ta.TREND + ta.FLOW):
        data[col] = np.sin((i + j) / 2)
    return pd.DataFrame(data)


def test_technical_forecasts_ignore_late_training_and_all_held_labels():
    fit = hr.FOLDS[0]
    past = batch(fit - 130 * ta.HOUR, 120)
    late = batch(fit - 7 * ta.HOUR, 7)
    test = batch(fit, 12)
    test["ts"] = fit
    for scorer, policies in ((ta.forecast, ta.POLICIES), (identity.forecast, identity.POLICIES)):
        output, _ = scorer(past, test, fit)
        altered, _ = scorer(pd.concat([past, late]), test.assign(label=1 - test.label), fit)
        pd.testing.assert_frame_equal(output, altered)
        for name in policies:
            assert output[name + "_watch"].sum() == 1


def test_item_effects_generalize_to_unseen_items_and_retain_distinct_rates():
    rows = batch(hr.FOLDS[0], 100)
    rows["constant"] = 0.0
    m = identity.fit_model(rows, ["constant"])
    new = pd.DataFrame({"item_id": [100, 101, 9001, 9002], "constant": 0.0})
    common, rare, unseen, another = m.predict_proba(new)[:, 1]
    assert common > unseen > rare
    assert unseen == pytest.approx(another)


def test_registered_forward_period_has_seven_utc_days_and_refuses_unelapsed_exits(
    tmp_path, monkeypatch
):
    dates = identity.FORWARD_FITS
    assert dates == tuple(range(1795132800, 1795737600, hr.DAY))
    last_exit = dates[-1] + hr.DAY + 5 * hr.HOUR

    def short_tape(*args, **kwargs):
        assert kwargs["post_end"] == last_exit + hr.HOUR
        return (), {"last": last_exit - hr.HOUR, "last_fetched": last_exit - 1}

    monkeypatch.setattr(hr, "read_tape", short_tape)
    with pytest.raises(ValueError, match="exit has not elapsed"):
        ta.run(
            None, tmp_path, scorer=identity.forecast, policies=identity.POLICIES, forward_fits=dates
        )
    assert not list(tmp_path.iterdir())


def test_blind_and_outcome_prices_can_change_labels_without_changing_indicators():
    n, i = 38, 14
    ids = np.arange(n)
    low, sell, high, buy = [np.full((20, n), x) for x in (200.0, 100.0, 205.0, 120.0)]
    valid = np.ones(20, dtype=bool)
    tape = ids, low, sell, high, buy, valid
    meta = {"first": hr.EPOCH}
    prior = ta.decision(tape, meta, i, valid, valid)
    low[i + 1] = 160.0
    later = ta.decision(tape, meta, i, valid, valid)
    assert (prior.label == 0).all() and (later.label == 1).all()
    pd.testing.assert_frame_equal(
        prior[hr.BASE + ta.TREND + ta.FLOW], later[hr.BASE + ta.TREND + ta.FLOW]
    )
    mask = valid.copy()
    mask[i + 1] = False
    unknown = ta.decision(tape, meta, i, valid, mask)
    assert unknown.label.isna().all() and (unknown.hit_upper == 1).all()


def test_missing_later_targets_and_zero_coverage_cannot_manufacture_a_profit_or_score(tmp_path):
    d = pd.DataFrame(
        {
            "ts": [hr.FOLDS[0]],
            "item_id": [42],
            "reference_gp": [200],
            "base": [0.2],
            "item": [0.3],
            "base_watch": [True],
            "item_watch": [True],
            "label": [np.nan],
            "hit_lower": [0],
            "hit_upper": [1],
        }
    )
    metrics = hr.metrics(d, ("base", "item"))
    assert metrics["complete"] == 0
    assert metrics["arms"]["base"]["brier"] is None
    assert metrics["arms"]["base"]["top_hit_bounds"] == [0, 1]
    ta.save(tmp_path, "daily", {}, [d], hr.FOLDS[0], ("base", "item"))
    assert len(pd.read_csv(tmp_path / "daily-picks.csv")) == 1
    summary = ta.save(tmp_path, "daily", {}, [], hr.FOLDS[0], ("base", "item"))
    assert summary["clocks"] == 0
    assert pd.read_csv(tmp_path / "daily-picks.csv").empty


def test_one_class_forward_training_records_an_unsupported_day(tmp_path, monkeypatch):
    fits = identity.FORWARD_FITS
    origin = hr.EPOCH
    last = fits[-1] + hr.DAY + 5 * ta.HOUR
    meta = {"first": origin, "last": last, "last_fetched": last + ta.HOUR}
    ts = np.arange(origin, last + ta.HOUR, ta.HOUR)
    monkeypatch.setattr(hr, "read_tape", lambda *a, **kw: ((), meta))
    monkeypatch.setattr(ta, "read_clock", lambda *a: (ts, ts + ta.HOUR, np.full(len(ts), 3000)))

    def sparse(tape, meta, clock, start, stop, **kwargs):
        df = batch(start, 2)
        df["label"] = 0
        return df

    monkeypatch.setattr(ta, "sample", sparse)
    report = ta.run(
        None, tmp_path, scorer=identity.forecast, policies=identity.POLICIES, forward_fits=fits
    )
    assert report["forward_picks_sha256"] == hr.digest(tmp_path / "daily-picks.csv")
    assert report["daily"]["clocks"] == 0
    assert len(report["daily"]["folds"]) == 7
    assert all(x["unsupported_test_clocks"] == 2 for x in report["daily"]["folds"].values())
