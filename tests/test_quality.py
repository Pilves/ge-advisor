from dataclasses import replace

import pytest

from ge_advisor import db
from ge_advisor.config import Config
from ge_advisor.ingest import expected_buckets
from ge_advisor.quality import (
    MIN_TRAILING,
    compact_ranges,
    flag_suspects,
    quality_report,
    render_text,
    suspect_buckets,
)

H0 = 1794906000  # 2026-11-17T09:00Z
HOUR = 3600


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    db.migrate(c)
    yield c
    c.close()


def test_compact_ranges():
    assert compact_ranges([], 300) == []
    assert compact_ranges([0, 300, 600, 1200, 2400, 2700], 300) == [
        {"first": 0, "last": 600, "count": 3},
        {"first": 1200, "last": 1200, "count": 1},
        {"first": 2400, "last": 2700, "count": 2},
    ]


def counts(*ns):
    return [(i * 300, n) for i, n in enumerate(ns)]


@pytest.mark.parametrize(
    ("ns", "flagged"),
    [
        pytest.param((1500, 1490, 1510, 1480, 426), {4: 1495}, id="partial"),
        # recon §8.3: three partial buckets in a row all stay flagged, because flagged
        # buckets don't feed the median.
        pytest.param(
            (1502, 1536, 1495, 1409, 426, 63, 76, 1450),
            {4: 1498.5, 5: 1498.5, 6: 1498.5},
            id="outage-run",
        ),
        pytest.param((1500, 1490, 1510, 760), {}, id="dip-above-share"),
        pytest.param((1500, 1490, 100), {}, id="too-little-history"),
        pytest.param((1500, 0, 1490, 0, 1510, 1480), {}, id="empties-ignored"),
    ],
)
def test_flag_suspects(ns, flagged):
    assert MIN_TRAILING == 3
    assert flag_suspects(counts(*ns), 0.5) == {i * 300: m for i, m in flagged.items()}


def test_flag_suspects_share_is_a_knob():
    assert flag_suspects(counts(1500, 1500, 1500, 1000), 0.5) == {}
    assert flag_suspects(counts(1500, 1500, 1500, 1000), 0.7) == {900: 1500}


def test_suspect_buckets_warms_up_before_the_range(conn):
    t0 = 1794907200
    for i, n in enumerate((1500, 1490, 1510, 1480, 426, 1470)):
        db.record_fetch(conn, "5m", t0 + i * 300, t0, 200, n)
    db.record_fetch(conn, "1h", t0 + 1200, t0, 200, 10)  # other endpoints don't interfere
    # The range starts at the partial bucket; its median comes from the buckets before it.
    assert suspect_buckets(conn, "5m", t0 + 1200, t0 + 1800, share=0.5) == {t0 + 1200}
    assert suspect_buckets(conn, "5m", t0 + 1500, t0 + 1800, share=0.5) == set()
    assert suspect_buckets(conn, "5m", t0, t0 + 1200, share=0.5) == set()  # until is exclusive


def test_quality_report(conn):
    cfg = replace(Config(), backfill_1h_start=H0)
    now = H0 + 11 * HOUR + 1800  # H0 + 10 h has just settled
    assert list(expected_buckets("1h", now, cfg)) == [H0 + i * HOUR for i in range(11)]

    rows = {  # index: (n_items, revised)
        0: (3000, 0),
        1: (3100, 0),
        2: (2900, 0),
        4: (3050, 5),
        5: (100, 0),  # partial publication
        6: (0, 0),  # settled empty
        7: (3000, 40),
        10: (2950, 0),
        11: (3000, 99),  # not settled yet: outside the report
    }
    for i, (n, revised) in rows.items():
        db.record_fetch(conn, "1h", H0 + i * HOUR, now, 200, n, revised=revised)
    db.upsert_latest(
        conn,
        [
            (1, 100, now - 10, None, None),
            (2, None, None, 90, now - 90_000),  # stale
            (3, None, None, None, None),  # never traded: stale
            (4, 100, now - 90_000, 90, now - 5),  # one fresh side is enough
        ],
        fetched_at=now - 30,
    )
    db.set_poll_state(conn, "latest", ok_at=now - 30)

    report = quality_report(conn, now, cfg)
    one_h, five_m = report["endpoints"]
    assert one_h["endpoint"] == "1h"
    assert (one_h["start"], one_h["end"]) == (H0, H0 + 10 * HOUR)
    assert (one_h["expected"], one_h["fetched"], one_h["missing"]) == (11, 8, 3)
    assert one_h["missing_ranges"] == [
        {"first": H0 + 3 * HOUR, "last": H0 + 3 * HOUR, "count": 1},
        {"first": H0 + 8 * HOUR, "last": H0 + 9 * HOUR, "count": 2},
    ]
    assert one_h["empty_ranges"] == [{"first": H0 + 6 * HOUR, "last": H0 + 6 * HOUR, "count": 1}]
    assert one_h["suspect"] == [{"ts": H0 + 5 * HOUR, "n_items": 100, "median": 3025}]
    assert one_h["revisions"] == 45
    assert one_h["worst_revisions"] == [
        {"ts": H0 + 7 * HOUR, "revised": 40, "n_items": 3000},
        {"ts": H0 + 4 * HOUR, "revised": 5, "n_items": 3050},
    ]

    # Nothing fetched for 5m: the whole 7-day window is one missing range.
    assert five_m["fetched"] == 0
    assert five_m["missing"] == five_m["expected"] == len(expected_buckets("5m", now, cfg))
    assert five_m["missing_ranges"] == [
        {"first": five_m["start"], "last": five_m["end"], "count": five_m["expected"]}
    ]

    assert report["latest"] == {
        "last_ok_at": now - 30,
        "age_s": 30,
        "n_items": 4,
        "stale_24h": 2,
        "stale_share": 0.5,
    }
    assert "can't happen" in report["duplicates"]

    text = render_text(report, "UTC")
    assert "/1h  2026-11-17 09:00 UTC .. 2026-11-17 19:00 UTC" in text
    assert "expected 11, fetched 8, missing 3" in text
    assert "missing: 2026-11-17 12:00 UTC, 2026-11-17 17:00 UTC .. 2026-11-17 18:00 UTC (2)" in text
    assert "suspect (< 50% of trailing median items): 2026-11-17 14:00 UTC (100 vs 3025)" in text
    assert "revisions: 45 rows; worst: 2026-11-17 16:00 UTC (40 of 3000)" in text
    assert "/latest  last success 30 s ago; 4 items, 2 (50.0%)" in text


def test_quality_report_on_an_empty_db(conn):
    cfg = Config()
    report = quality_report(conn, cfg.model_epoch, cfg)  # nothing is even expected yet
    assert [e["expected"] for e in report["endpoints"]] == [
        0,
        len(expected_buckets("5m", cfg.model_epoch, cfg)),
    ]
    assert report["latest"]["age_s"] is None
    text = render_text(report, "Europe/Tallinn")
    assert "/1h  none yet" in text
    assert "last success never; 0 items, 0 (-)" in text


@pytest.mark.parametrize("period, step", [("5m", 300), ("1h", 3600)])
def test_newest_usable_bucket_excludes_partial_empty_open_and_future(conn, period, step):
    from ge_advisor.quality import newest_usable_bucket

    now = H0 + 10 * step
    for i in range(10):
        count = 1500 if i < 8 else (0 if i == 8 else 10)
        db.record_fetch(conn, period, H0 + i * step, now, 200, count)
    # Open and future rows cannot make the feed look fresh.
    for ts in (now, now + step):
        db.record_fetch(conn, period, ts, now, 200, 1500)
    assert newest_usable_bucket(conn, period, now, Config()) == H0 + 7 * step
    assert newest_usable_bucket(conn, period, now + 2 * 86400, Config()) is None
