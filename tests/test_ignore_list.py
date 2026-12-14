"""The ignore list: stored per account in its settings, left out of every buy screen before
ranking (so the next candidate takes the slot and cash), and never touching what is already held
or open. With an empty list the screens are called exactly as before."""

from contextlib import closing

import pytest
import trade_fixture as web
from store_fixture import seed_connection

from ge_advisor import db, ignore_list, screener, settings
from ge_advisor.engine.model import Context

WHIP, TBOW, BOND = web.WHIP, web.TBOW, web.BOND


@pytest.fixture
def cfg(tmp_path):
    return web.make_cfg(tmp_path / "ge.db")


@pytest.fixture
def conn(cfg):
    with closing(seed_connection(cfg)) as c:
        yield c


def seed_item(conn, item_id, low, high, vol=400):
    """A steady two-sided item, as web.seed_market seeds the whip."""
    for ts in range(web.T - 2 * 3600, web.T, web.M5):
        db.upsert_buckets(conn, "5m", ts, [(item_id, high, vol, low, vol)])
        db.record_fetch(conn, "5m", ts, ts + 20, 200, 1500)
    for ts in range(web.T - 7 * 86400, web.T, 3600):
        db.upsert_buckets(conn, "1h", ts, [(item_id, high, vol * 12, low, vol * 12)])
        db.record_fetch(conn, "1h", ts, ts + 40, 200, 3000)
    db.upsert_latest(conn, [(item_id, int(high), web.T - 30, int(low), web.T - 20)], web.T)


@pytest.fixture
def two(tmp_path):
    """Two items the real screen passes; with one slot it plans the whip and not the bow."""
    cfg = web.make_cfg(tmp_path / "market.db")
    conn = seed_connection(cfg)
    seed_item(conn, WHIP, 1000.0, 1100.0)
    seed_item(conn, TBOW, 2000.0, 2150.0)
    yield cfg, conn
    conn.close()


def test_the_screen_gives_an_ignored_items_slot_to_the_next_candidate(two):
    cfg, conn = two
    params = settings.load_params()
    ctx = Context(now=web.NOW, bankroll=1_000_000, liquid=1_000_000, display_tz="UTC", slots=1)

    def screen(ignored=frozenset()):
        cands, meta = screener.run_screen(conn, web.NOW, cfg, params, ctx, ignored=ignored)
        return (
            {c.item_id: c.selected for c in cands},
            {f["item_id"] for f in meta["volume_flips"]},
            meta["considered"],
        )

    assert screen() == ({WHIP: True, TBOW: False}, {WHIP, TBOW}, 2)
    # Same inputs but a different list must not reuse the cached screen.
    assert screen(frozenset({WHIP})) == ({TBOW: True}, {TBOW}, 1)
    assert screen(frozenset({TBOW})) == ({WHIP: True}, {WHIP}, 1)
    assert screen() == ({WHIP: True, TBOW: False}, {WHIP, TBOW}, 2)


def offer(conn, offer_id, item_id, placed_ts, *, done=0, side="buy", unobserved=0, opening=0):
    conn.execute(
        "INSERT INTO event_offers (offer_id, slot, side, item_id, price, total, placed_ts, "
        "first_ts, done, spent, done_before, spent_before, unobserved, opening) "
        "VALUES (?, 0, ?, ?, 100, 10, ?, ?, ?, ?, 0, 0, ?, ?)",
        (offer_id, side, item_id, placed_ts, placed_ts, done, done * 100, unobserved, opening),
    )


def test_store_and_the_facts_about_buy_offers_that_never_filled(cfg, conn):
    with closing(db.market_connection(cfg)) as market:
        db.upsert_items(market, [(7, "Seven", True, 10, None, None, 1)], web.H0)
    day = 86400
    old = web.NOW - 15 * day
    rows = [
        (WHIP, web.NOW - day, {}), (WHIP, web.NOW - 2 * day, {}), (WHIP, web.NOW - 3, {}),
        (TBOW, web.NOW - day, {}), (TBOW, web.NOW - day, {}), (TBOW, web.NOW - day, {"done": 1}),
        (BOND, web.NOW - day, {}), (BOND, web.NOW - day, {}), (BOND, old, {}),
        (7, web.NOW - day, {}), (7, web.NOW - day, {}), (7, web.NOW - day, {"unobserved": 1}),
    ]  # fmt: skip
    for n, (item, ts, kw) in enumerate(rows, 1):
        offer(conn, n, item, ts, **kw)
    offer(conn, 99, BOND, web.NOW - day, side="sell")
    conn.commit()
    # Three unfilled whip bids; the bow filled once; one bond bid is too old; one of item 7's
    # slots changed unseen, so its fills are not known.
    assert ignore_list.never_filled(conn, web.NOW) == [
        {"item_id": WHIP, "name": "Abyssal whip", "offers": 3}
    ]
    assert ignore_list.view(conn, web.NOW) == {
        "rows": [],
        "never_filled": [{"item_id": WHIP, "name": "Abyssal whip", "offers": 3}],
    }
    assert ignore_list.add(conn, TBOW, web.NOW - 10) and ignore_list.add(conn, WHIP, web.NOW)
    assert not ignore_list.add(conn, WHIP, web.NOW + 5)  # already ignored: keeps its time
    assert ignore_list.ids(conn) == {WHIP, TBOW}
    view = ignore_list.view(conn, web.NOW)
    assert [r["name"] for r in view["rows"]] == ["Abyssal whip", "Twisted bow"]  # newest first
    assert view["never_filled"] == []  # already ignored
    assert ignore_list.remove(conn, WHIP) and not ignore_list.remove(conn, WHIP)
    assert ignore_list.ids(conn) == {TBOW}
