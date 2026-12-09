import hashlib
import json
import sqlite3
from contextlib import closing

import pytest

from ml import timed_ticket_labels as labels


def ticket(placed=630, item=1):
    return {
        "shown_ts": 630,
        "placed_ts": placed,
        "item_id": item,
        "bid": 100,
        "ask": 120,
        "qty": 10,
        "features": [float(i) for i in range(10)],
        "rank": 1,
    }


def test_shown_snapshot_survives_delayed_placement():
    row = ticket()
    delayed = ticket(750)
    groups = labels.ticket_groups([row, delayed])
    assert groups[630, 750][1] == delayed
    for changed in (
        dict(delayed, bid=101),
        dict(delayed, qty=12),
        dict(delayed, features=[99.0] * 10),
    ):
        with pytest.raises(ValueError, match="changed with the delay"):
            labels.ticket_groups([row, changed])
    with pytest.raises(ValueError, match="Duplicate"):
        labels.ticket_groups([row, ticket(item=2)])
    with pytest.raises(ValueError, match="precedes"):
        labels.ticket_groups([dict(row, placed_ts=629)])
    with pytest.raises(ValueError, match="finite"):
        labels.ticket_groups([dict(row, features=[float("nan")] * 10)])


@pytest.mark.parametrize(
    ("offset", "first_tick", "last_tick"),
    [
        (0, 30, 6930),
        (1, 30, 6930),
        (29, 30, 6930),
        (30, 330, 7230),
        (31, 330, 7230),
        (150, 330, 7230),
        (299, 330, 7230),
        (300, 330, 7230),
    ],
)
def test_native_decisions_and_true_bar_starts(offset, first_tick, last_tick):
    hour = 10 * 3600
    p = hour + offset
    trail, future, ticks = labels.grid(p)
    assert (len(trail), len(future), len(ticks)) == (12, 24, 24)
    assert (ticks[0], ticks[-1]) == (hour + first_tick, hour + last_tick)
    assert all(t % 300 == 0 for t in (*trail, *future))
    assert trail[-1] + 300 == future[0] == p // 300 * 300
    assert p < ticks[0] and ticks[-1] <= p + 7200 < ticks[-1] + 300


def test_source_support_and_embargo_do_not_become_closed_zero_tickets():
    rows = [{"placed_ts": 36_030}]
    end = 43_230
    assert labels.settle_group(rows, None, None, None, None, None, None, None, None, end) == (
        [],
        "horizon_at_or_after_cutoff",
    )
    trail, bars, _ = labels.grid(36_030)
    complete = {u: u + 315 for u in (*trail, *bars)}
    del complete[bars[4]]  # absent or rejected by the source's quality detector
    assert labels.settle_group(
        rows, None, None, None, lambda _: complete, None, None, None, None, end + 1
    ) == ([], "missing_or_suspect_market_coverage")


def test_mark_two_hour_window_strict_receipt_and_partial_repriced_cost():
    p = 36_030
    end = p + 7_200
    # Four bought at 101 and six at 105; three sold. Account.held_cost floors the pooled basis.
    cost = 7 * (4 * 101 + 6 * 105) // 10
    with closing(sqlite3.connect(":memory:")) as con:
        con.execute("CREATE TABLE bucket_5m(item_id,ts,avg_low,low_vol)")
        con.executemany(
            "INSERT INTO bucket_5m VALUES(1,?,?,?)",
            [
                (36_000, 500, 1),  # placement bucket starts 30s before the mark window
                (36_300, 103, 3),  # only usable sale with a strictly earlier receipt
                (42_300, 105, 0),
                (42_600, 110, 5),
                (42_900, 111, 4),
                (43_200, 200, 1),
            ],
        )
        known = {36_000: 36_315, 36_300: 36_615, 42_300: 42_615, 42_900: end, 43_200: end - 1}
        assert labels.residual_mark(con, 1, 7, cost, end, known, False) == (
            36_300,
            36_615,
            101,
            707,
        )
        assert labels.residual_mark(con, 1, 7, 650, end, known, False)[3] == 650
        assert labels.residual_mark(con, 1, 7, cost, end, {36_000: 36_315}, False) == (
            None,
            None,
            None,
            0,
        )
        assert labels.residual_mark(con, 1, 0, 0, end, known, False) == (None, None, None, 0)


def test_signed_producer_and_legacy_source_agree_on_actual_market_and_cutoff(tmp_path):
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    file = tmp_path / "manifest.json"
    file.write_text(
        json.dumps({"phase": "train", "market_sha256": "abc", "cutoff_exclusive": 9000})
    )
    metadata = {
        "market_sha256": "abc",
        "cutoff_exclusive": 9000,
        "training_manifest_sha256": sha(file),
    }
    upstream = {"market_sha256": "abc", "train_manifest_sha256": sha(file)}
    source = {"metadata": metadata, "source": upstream, "training_cutoff_exclusive": 9000}
    market = tmp_path / "market.db"
    labels.check_provenance(source, market, "abc", 9000, sha)
    for changed in (
        dict(source, metadata=dict(metadata, cutoff_exclusive=9001)),
        dict(source, source=dict(upstream, market_sha256="def")),
        dict(source, source=dict(upstream, train_manifest_sha256="other")),
        dict(source, training_cutoff_exclusive=8999),
    ):
        with pytest.raises(ValueError):
            labels.check_provenance(changed, market, "abc", 9000, sha)


def test_minimum_known_lag_must_be_strictly_before_embargo_even_on_early_raw_receipt():
    p = 36_001
    trail, bars, _ = labels.grid(p)
    qualified_at_cut = {u: u + 301 for u in (*trail, *bars)}
    cutoff = bars[-1] + 315
    assert p + 7200 < cutoff
    assert labels.settle_group(
        [{"placed_ts": p}],
        None,
        None,
        None,
        lambda _: qualified_at_cut,
        None,
        None,
        None,
        None,
        cutoff,
    ) == ([], "label_not_known_before_cutoff")
