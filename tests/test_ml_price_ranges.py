import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import price_ranges as p  # noqa: E402


def test_publication_and_receipt_are_both_required_before_issue():
    ts = np.arange(16) * p.HOUR
    observed = ts + p.HOUR + 20
    observed[-3] = 16 * p.HOUR  # Future backfill for the reference interval.
    good = p.availability(ts, observed, np.ones_like(ts), 16 * p.HOUR)
    assert not good[-3] and good[-2]
    observed[-2] = 16 * p.HOUR
    assert not p.availability(ts, observed, np.ones_like(ts), 16 * p.HOUR)[-2]
    # An implausible fetch before close cannot create point-in-time evidence.
    observed[-2] = ts[-2] + 10
    assert not p.availability(ts, observed, np.ones_like(ts), 16 * p.HOUR)[-2]


def test_universe_ignores_large_later_item_and_missing_side():
    ts = np.arange(200) * p.HOUR
    ids = np.arange(200) + 1
    units = np.ones((200, 200))
    units[:, 128:] = 0
    units[175:, 128:] = 1_000_000
    prices = np.full_like(units, 150)
    tape = (prices, units, prices, units)
    chosen = p.universe(ids, tape, ts, np.ones(200, dtype=bool), 174 * p.HOUR)
    assert chosen == list(range(128))
    valid = ts < 175 * p.HOUR
    assert p.universe(ids, tape, ts, valid, 193 * p.HOUR) == list(range(128))


def test_embargo_counts_last_label_publication_and_does_not_train_at_cutoff():
    t = 10 * p.HOUR
    boundary = t + 5 * p.HOUR + p.HOUR_KNOWN_S + 6 * p.HOUR
    assert not p.fit_eligible(t, 6, boundary)
    assert p.fit_eligible(t, 6, boundary + 1)


def test_future_extreme_requires_every_funded_side_and_market_interval():
    x = np.array([[32.0, 60.0], [31.0, np.nan], [33.0, 58.0], [24.0, 54.0]])
    usable = np.ones(4, dtype=bool)
    np.testing.assert_allclose(p.targets(x, usable, 0, 2, "low"), [31, np.nan], equal_nan=True)
    np.testing.assert_allclose(p.targets(x, usable, 0, 2, "high"), [32, np.nan], equal_nan=True)
    assert np.isnan(p.targets(x, usable, 1, 6, "high")).all()
    usable[1] = False
    assert np.isnan(p.targets(x, usable, 0, 2, "low")).all()


def test_calendar_history_with_missing_reference_or_last_three_is_ineligible():
    ids = np.array([1, 2, 3, 4])
    prices = np.ones((12, 4)) * 250
    volumes = np.ones((12, 4)) * 100
    prices[-1, 1] = np.nan
    prices[0:5, 2] = np.nan
    prices[-3, 3] = np.nan
    got, _ = p.at_hour((prices, volumes, prices, volumes), np.ones(12, bool), ids, 20 * p.HOUR)
    assert got.item_id.tolist() == [1]


def test_log_ratio_rescales_per_item_and_crossing_is_logged_before_sorting():
    raw = p.raw_prices(np.log([[1.2, 0.9, 1.1], [0.8, 1, 1.3]]), np.array([100, 1000]))
    q, n = p.monotone(raw)
    assert n == 1
    np.testing.assert_allclose(q, [[90, 110, 120], [800, 1000, 1300]])
    stats = p.scores(q, np.array([100, np.nan]), np.array([100, 1000]))
    assert stats["n"] == 1 and stats["cover_25_75"] == 1
    np.testing.assert_allclose(stats["pinball_bps"], [250, 500, 500])


def test_training_may_use_backfills_known_before_fit_but_issues_cannot_use_future_bars():
    fit = 80 * p.HOUR
    ts = np.arange(100) * p.HOUR
    counts = np.full(100, 1000)
    seen = ts + p.HOUR + 30
    values = np.full((100, 1), 200.0)
    tape = (values, values, values, values)
    seen[78] = 81 * p.HOUR + 1  # At 80h the latest possible (78h) bar is still unknown.
    data, ids = p.dataset(np.array([17]), tape, ts, seen, counts, fit, 99 * p.HOUR, train=False)
    assert ids.tolist() == [17] and fit not in data.ts.values
    assert (fit + 4 * p.HOUR) in data.ts.values
    seen[20] = 40 * p.HOUR  # Usable for historical training origins once actually known at the fit.
    data, _ = p.dataset(np.array([17]), tape, ts, seen, counts, fit, 99 * p.HOUR, train=True)
    assert (22 * p.HOUR) in data.ts.values
    assert not data.loc[~data.elapsed6, "low6"].notna().any()
