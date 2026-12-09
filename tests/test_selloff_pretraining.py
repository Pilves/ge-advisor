"""Only vintages known before fitting may enter retrospective pretraining."""

import json
from contextlib import closing

import pytest

from ge_advisor import db

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from test_selloff_data import STEP, T, _seed  # noqa: E402
from test_selloff_onset import _history  # noqa: E402

from ml import selloff_pretraining as sp  # noqa: E402


def _archive(path):
    _seed(path)
    # Every old source bucket came in one archival load after its event day.
    with closing(db.connect(path)) as c, c:
        c.execute("UPDATE fetch_log SET fetched_at=?", (T + sp.DAY,))


def _reconstructed(path, excluded=()):
    return sp.archive_training(path, T, T + sp.HORIZON_S, T + 2 * sp.DAY, set(excluded))


def test_archive_delays_availability_and_cannot_duplicate_live_decisions(tmp_path):
    path = tmp_path / "market.db"
    _archive(path)
    out = _reconstructed(path)
    assert out.item_id.tolist() == [1, 2, 3, 4]
    assert out.ts.eq(T).all()
    assert out.archive_available_ts.eq(T + sp.DAY + 1).all()
    for field in ("blind_known_ts", "outcome_known_ts"):
        assert out[field].dropna().eq(T + sp.DAY + 1).all()
    assert pd.isna(out.set_index("item_id").loc[4, "outcome_known_ts"])
    assert _reconstructed(path, [T]).empty


@pytest.mark.parametrize(
    ("bucket", "mutation"),
    [
        (-37, "revised=1"),  # Earliest quality warmup bar.
        (-35, f"fetched_at={T + 2 * sp.DAY}"),
        (-3, "http_status=500"),
        (-2, "n_items=1"),
        (-1, "revised=1"),  # The blind predecision bar.
        (5, f"fetched_at={T + 2 * sp.DAY - 1}"),  # Availability at cutoff is too late.
        (4, f"fetched_at={T + 4 * STEP}"),  # Bucket had not closed.
    ],
)
def test_invalid_archive_vintage_drops_the_window(tmp_path, bucket, mutation):
    path = tmp_path / "market.db"
    _archive(path)
    with closing(db.connect(path)) as c, c:
        c.execute(f"UPDATE fetch_log SET {mutation} WHERE ts=?", (T + bucket * STEP,))
    assert _reconstructed(path).empty


def _shift(rows, offset):
    rows = rows.copy()
    for col in ("ts", "blind_known_ts", "outcome_known_ts", "first_cross_ts"):
        rows[col] += offset
    return rows


def test_comparison_ranks_identical_real_candidates_before_reading_their_labels(tmp_path):
    path = tmp_path / "market.db"
    _archive(path)
    raw = _history()
    actual = _shift(raw, sp.FIT - 2 * sp.DAY - raw.ts.min())
    old = _shift(raw, sp.START - raw.ts.min())
    old["archive_available_ts"] = sp.STOP + 1
    old[["blind_known_ts", "outcome_known_ts"]] = sp.STOP + 1
    held = _shift(actual.iloc[:40], 2 * sp.DAY)
    history = pd.concat([actual, held], ignore_index=True)
    initial = sp.compare(path, history, old)
    assert initial["development"]["candidates"] == 40
    assert initial["training"]["actual"]["training_rows"] == len(raw)
    assert initial["training"]["augmented"]["training_rows"] == 2 * len(raw)
    assert all(row["clocks"] == 2 for row in initial["watches"].values())
    revised = history.copy()
    revised.loc[revised.ts >= sp.FIT, "dumped"] = 0
    second = sp.compare(path, revised, old)
    assert second["development"]["onsets"] == 0 < initial["development"]["onsets"]
    assert second["selections"] == initial["selections"]
    with pytest.raises(ValueError, match="overlap"):
        sp.compare(path, pd.concat([history, old]), old)


def test_frozen_frequency_lookup_reproduces_augmented_ranking_and_excludes_late_labels(monkeypatch):
    raw = _history()
    actual = _shift(raw, sp.FIT - 2 * sp.DAY - raw.ts.min())
    old = _shift(raw, sp.START - raw.ts.min())
    old["archive_available_ts"] = sp.STOP + 1
    old[["blind_known_ts", "outcome_known_ts"]] = sp.STOP + 1
    old.loc[old.item_id == 0, "dumped"] = 1
    old.loc[old.item_id == 0, "first_cross_ts"] = old.ts + 600
    actual.loc[actual.item_id == 10, "outcome_known_ts"] = sp.FIT
    actual.loc[actual.item_id == 11, "blind_known_ts"] = sp.FIT
    monkeypatch.setattr(sp, "archive_training", lambda *args: old)
    rates = json.loads(json.dumps(sp.prepare_item_rates(None, actual, sp.FIT)))
    assert rates["archive_rows"] == len(old)
    assert rates["rows"] == len(old) + len(actual) - 64
    assert rates["item_counts"]["10"][1] == 32
    assert rates["item_counts"]["0"][0] > 32
    held = _shift(actual.iloc[:40], 2 * sp.DAY)
    held.loc[held.item_id == 0, "observed_history_clean"] = False
    expected = sp.onset_forecasts(pd.concat([actual, old], ignore_index=True), held, sp.FIT)
    expected = expected.iloc[::-1]
    flags = sp.archive_watch(rates, expected)
    assert expected.onset_baseline_watch.tolist() == flags.tolist()
    assert flags.index.equals(expected.index)
    assert flags.groupby(expected.ts).sum().eq(1).all()
    tied = pd.DataFrame({"ts": [sp.FIT, sp.FIT], "item_id": [6002, 6001]}, index=[0, 0])
    assert sp.archive_watch(rates, tied).tolist() == [False, True]
    assert sp.archive_watch(rates, tied.iloc[:0]).empty
    with pytest.raises(ValueError, match="Duplicate"):
        sp.archive_watch(rates, pd.concat([tied, tied]))
    with pytest.raises(ValueError, match="cutoff"):
        sp.archive_watch(rates, tied.assign(ts=sp.FIT - sp.HORIZON_S))
