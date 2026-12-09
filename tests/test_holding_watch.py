"""Market moves that are sufficient, and insufficient, to revisit a watched holding."""

from contextlib import closing

import pytest

from ge_advisor import db, holding_watch
from ge_advisor.config import Config

TICK = 1_794_906_000
STEP = 300
ITEM = 566
CFG = Config()


@pytest.fixture
def conn():
    with closing(db.connect(":memory:")) as c:
        db.migrate(c)
        yield c


def bar(c, index, gp, *, volume=10, n_items=1000, status=200, fetched_at=None):
    ts = TICK + index * STEP
    db.upsert_buckets(c, "5m", ts, [(ITEM, gp, volume, 1, 50)])
    db.record_fetch(c, "5m", ts, ts + STEP if fetched_at is None else fetched_at, status, n_items)


def start(c, history=()):
    for i, gp in enumerate(history, -len(history)):
        bar(c, i, gp)
    holding_watch.save(c, ITEM, TICK, CFG)


def check(c, at):
    return holding_watch.plans(c, TICK + at * STEP, CFG)[ITEM]


def test_requires_two_distinct_later_confirmations_by_buyers(conn):
    start(conn, [292.2] * 4)
    bar(conn, 0, 360)  # Starts at the tick. Conservatively omit this whole bar.
    bar(conn, 1, 294)
    bar(conn, 1, 294)  # A re-fetch is the same observation.
    assert not check(conn, 2)["review"]
    bar(conn, 2, 293.8)  # Below the rounded-up reference + 1 GP, and retreating.
    assert not check(conn, 3)["review"]
    bar(conn, 3, 294)
    bar(conn, 4, 294)
    assert not check(conn, 4)["review"]
    state = check(conn, 5)
    assert (state["review"], state["reference_gp"], state["current_gp"]) == (True, 293, 294)
    assert not check(conn, 8)["review"]  # Latest funded bar closed 15 minutes ago.
    assert check(conn, 8)["current_gp"] is None


def test_volatile_history_requires_larger_move_and_lone_dip_cannot_set_reference(conn):
    start(conn, [300, 304, 300, 304, 300, 304, 300])
    assert check(conn, 0)["noise_gp"] == 8
    bar(conn, 1, 250)
    bar(conn, 2, 300)
    bar(conn, 3, 301)
    bar(conn, 4, 302)
    assert not check(conn, 5)["review"]
    bar(conn, 5, 284)
    bar(conn, 6, 285)
    bar(conn, 7, 293)
    bar(conn, 8, 293)
    state = check(conn, 9)
    assert (state["reference_gp"], state["current_gp"], state["review"]) == (285, 293, True)


def test_no_click_baseline_can_establish_a_subsequent_reference_without_a_get_write(conn):
    start(conn)
    bar(conn, 1, 290)
    bar(conn, 2, 291)
    before = conn.total_changes
    assert not check(conn, 3)["review"]
    assert conn.total_changes == before
    bar(conn, 3, 292)
    bar(conn, 4, 293)
    before = conn.total_changes
    state = check(conn, 5)
    assert (state["baseline_gp"], state["reference_gp"], state["review"]) == (None, 291, True)
    assert conn.total_changes == before


@pytest.mark.parametrize(
    "unusable",
    [
        {"volume": 0},
        {"status": 500},
        {"n_items": 0},
        {"n_items": 15},
        {"fetched_at": TICK + 8 * STEP},
    ],
)
def test_unfunded_unavailable_unfetched_and_incomplete_bars_are_not_confirmations(conn, unusable):
    start(conn, [292] * 6)
    bar(conn, 1, 300)
    bar(conn, 2, 300, **unusable)
    assert not check(conn, 3)["review"]
    bar(conn, 3, 301)
    assert not check(conn, 4)["review"]  # A gap cannot join the two funded bars.


def test_restarting_after_a_rise_does_not_confirm_two_flat_bars_at_the_click_price(conn):
    start(conn, [285] * 4)
    bar(conn, 1, 290)
    bar(conn, 2, 295)
    assert check(conn, 3)["review"]
    holding_watch.save(conn, ITEM, TICK + 3 * STEP, CFG)
    bar(conn, 4, 295)
    bar(conn, 5, 295)
    state = check(conn, 6)
    assert state["baseline_gp"] == 295 and not state["review"]


def test_price_above_old_cash_limit_and_an_infinite_average(conn):
    start(conn, [3_000_000_000] * 4)
    bar(conn, 1, 3_000_000_001)
    bar(conn, 2, float("inf"))
    assert not check(conn, 3)["review"]
    bar(conn, 2, 3_000_000_001)
    assert check(conn, 3)["review"]
