"""ml/split.py and ml/outcomes.py: the walk-forward embargo and the outcome windows. Pure Python,
so these run with or without the ml dependency group."""

import random

import pytest

from ge_advisor.engine import shadow
from ge_advisor.engine.model import Bucket
from ml import outcomes, split

DAY = split.DAY
T = 1795000000 + 15  # 15 s past a 5m boundary, as the market rows' decision times


@pytest.mark.parametrize("embargo", [0, split.EMBARGO_FILL_S, split.EMBARGO_PROFIT_S])
def test_no_training_row_has_an_outcome_window_open_when_its_test_day_starts(embargo):
    rng = random.Random(embargo)
    times = sorted(rng.randrange(T, T + 6 * DAY) for _ in range(500))
    folds = split.folds(times, embargo=embargo)
    assert len(folds) >= 5
    for f in folds:
        assert all(times[i] + embargo <= f.day for i in f.train)
        assert all(f.day <= times[i] < f.day + DAY for i in f.test)
        assert not set(f.train) & set(f.test)
        # rows whose window straddles the day start are in neither
        straddle = [i for i, t in enumerate(times) if t < f.day < t + embargo]
        assert not set(straddle) & (set(f.train) | set(f.test))


def test_folds_need_training_rows_and_can_start_later():
    times = [T, T + DAY, T + 2 * DAY]
    assert [f.day for f in split.folds(times, embargo=0)] == [
        (T + DAY) // DAY * DAY,
        (T + 2 * DAY) // DAY * DAY,
    ]
    assert split.folds(times, embargo=0, min_train=2)[0].day == (T + 2 * DAY) // DAY * DAY
    later = (T + 2 * DAY) // DAY * DAY
    assert [f.day for f in split.folds(times, embargo=0, first_day=later)] == [later]
    with pytest.raises(ValueError):
        split.folds(times, embargo=-1)


def test_a_first_fill_label_is_censored_only_when_the_clock_stopped_first():
    placed = 1000
    assert outcomes.first_fill_label(placed, 1200, 5000, 300) == 1
    assert outcomes.first_fill_label(placed, 1400, 5000, 300) == 0
    assert outcomes.first_fill_label(placed, None, 1300, 300) == 0  # watched exactly 5 min
    assert outcomes.first_fill_label(placed, None, 1299, 300) is None  # cancelled before
    assert outcomes.first_fill_label(placed, 1200, 1100, 300) is None  # fill after the stop


def buckets(seed, start, end):
    rng = random.Random(seed)
    return {
        s: Bucket(
            s,
            rng.uniform(990, 1010),
            rng.randint(0, 50),
            rng.uniform(960, 1000),
            rng.randint(0, 50),
        )  # fmt: skip
        for s in range(start // 300 * 300, end, 300)
    }


def test_a_market_bids_outcome_window_starts_after_every_bucket_its_features_read():
    newest_feature = shadow.five_starts(T)[-1]
    first = outcomes.first_outcome_bucket(T)
    assert newest_feature + 300 + 15 <= T < first  # known at t, and the outcome starts after t
    assert first - (newest_feature + 300) == 300  # the bucket in progress at t is skipped
    five = buckets(1, T - 8 * 3600, T + 3 * 3600)
    labels = outcomes.crossing_labels(T, five, 985, newest=max(five))
    # the labels ignore every bucket before the first outcome one
    early = {s: Bucket(s, 1, 10**6, 1.0, 10**6) for s in five if s < first}
    assert outcomes.crossing_labels(T, five | early, 985, newest=max(five)) == labels
    # and the features ignore every bucket from it on
    late = {s: Bucket(s, 1, 10**6, 1.0, 10**6) for s in five if s >= first - 300}
    m = shadow.market_features(T, five, {})
    assert shadow.market_features(T, five | late, {}) == m
    assert shadow.bid_features(T, five | late, m, 985) == shadow.bid_features(T, five, m, 985)


def test_crossing_labels_by_horizon_and_unknown_past_the_data():
    first = outcomes.first_outcome_bucket(T)
    five = {first + 600: Bucket(first + 600, 1000.0, 5, 980.0, 7)}  # the third outcome bucket
    assert outcomes.crossing_labels(T, five, 985, newest=first + 3600) == {
        300: 0,
        900: 1,
        3600: 1,
    }
    assert outcomes.crossing_labels(T, five, 979, newest=first + 3600)[3600] == 0  # above bid
    assert outcomes.crossing_labels(T, five, 985, newest=first + 1200) == {
        300: 0,
        900: 1,
        3600: None,
    }
