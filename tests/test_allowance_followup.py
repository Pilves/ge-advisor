"""Four-hour buy capacity through public ingestion and planning paths. All inputs are synthetic."""

import hashlib
import json
from contextlib import closing
from pathlib import Path

import pytest

from ge_advisor import db, ge_bridge, ge_events, offer_ledger, screener
from ge_advisor.engine.model import Candidate

W = 4 * 3600
T = 1_800_000_000
A, B, UNLIMITED = 800_001, 800_002, 800_003
FAMILY = (139, 141, 143, 2434)
PRICE = 73


@pytest.fixture
def conn(tmp_path):
    with closing(db.connect(tmp_path / "allowance.db")) as c:
        db.migrate(c)
        db.upsert_items(
            c,
            [(n, f"Fixture {n}", True, 20, None, None, None) for n in (A, B, *FAMILY)]
            + [(UNLIMITED, "No cap supplied", True, None, None, None, None)],
            T,
        )
        yield c


def mark(at, kind):
    return {"type": kind, "t": at * 1000}


def offer(at, kind, *, item=A, qty=9, done=0, slot=0, state=None, **extra):
    return (
        mark(at, kind)
        | {
            "slot": slot,
            "itemId": item,
            "side": "buy",
            "state": state
            or {
                "completed": "BOUGHT",
                "cancelled": "CANCELLED_BUY",
                "cleared": "BOUGHT",
            }.get(kind, "BUYING"),
            "price": PRICE,
            "total": qty,
            "done": done,
            "spent": done * PRICE,
        }
        | extra
    )


def bought(at, qty, *, item=A, slot=0, clear=True):
    key = {"item": item, "slot": slot, "qty": qty}
    return [
        offer(at - 1, "placed", **key),
        offer(
            at,
            "fill",
            done=qty,
            state="BOUGHT",
            gp=qty * PRICE,
            qty=qty,
            item=item,
            slot=slot,
        )
        | {"qty": qty},
        offer(at, "completed", done=qty, **key),
    ] + ([offer(at + 1, "cleared", done=qty, **key)] if clear else [])


def post(c, now, rows=(), *, eof=True, read_at=None, skipped=0, reset=False):
    before = ge_events.cursor(c)
    start = 0 if reset else before["offset"]
    blob = b"".join(json.dumps(e, sort_keys=True).encode() + b"\n" for e in rows)
    # Use the collector's hash of up to 256 bytes immediately before its next offset.
    path = Path(c.execute("PRAGMA database_list").fetchone()["file"]).with_suffix(".jsonl")
    prior = path.read_bytes() if path.exists() and not reset else b""
    assert len(prior) == start
    data = prior + blob + b"unreadable-line\n" * skipped
    path.write_bytes(data)
    end = len(data)
    anchor = hashlib.sha256(data[-256:]).hexdigest() if data else ""
    reply = ge_events.save(
        c,
        {
            "from": start,
            "to": end,
            "anchor": anchor,
            "eof": eof,
            "read_at": (now if read_at is None else read_at) * 1000,
            "skipped": skipped,
            "events": list(rows),
        },
        now,
    )
    assert reply["offset"] == end
    return reply


def start(c, at=T - W - 60):
    post(c, at, [mark(at - 1, "start"), mark(at, "login")])


def view(c, at, slots=(), *, inventory=()):
    rows = [
        {
            "slot": i,
            "state": "EMPTY",
            "item_id": 0,
            "price": 0,
            "qty": 0,
            "filled": 0,
            "spent": 0,
            "seen": True,
        }
        for i in range(8)
    ]
    for i, item, qty, done, state in slots:
        rows[i].update(
            state=state,
            item_id=item,
            price=PRICE,
            qty=qty,
            filled=done,
            spent=done * PRICE,
        )
    ge_bridge.save(
        c,
        {
            "saved_at": at,
            "logged_in": True,
            "bank_seen": at,
            "bank_loaded": True,
            "inventory_loaded": True,
            "ge_loaded": True,
            "bank_cash": 0,
            "inventory_cash": 0,
            "slots": rows,
            "inventory": [{"item_id": item, "qty": qty} for item, qty in inventory],
        },
        at,
    )


def used(c, at, item=A):
    return screener.load_limit_used(c, at).get(item, 0)


def report(c, at, item=A):
    return next((r for r in screener.buy_limit_report(c, at) if item in r["item_ids"]), None)


def observed_and_hidden(c, at=T):
    """The same two appear in both streams, another five only in events."""
    view(c, at - 31)
    view(c, at - 29, [(0, A, 2, 2, "BOUGHT")])
    view(c, at - 26)
    return (
        bought(at - 30, 2, clear=False)
        + [offer(at - 27, "cleared", qty=2, done=2)]
        + bought(at - 20, 5)
    )


def test_covered_window_uses_one_ledger_and_releases_exact_groups_of_units(conn):
    start(conn)
    rows = observed_and_hidden(conn)
    post(conn, T, rows)
    current = report(conn, T)
    assert current is not None
    assert (
        used(conn, T),
        current["remaining"],
        current["next_release_at"],
        current["next_release_qty"],
    ) == (7, 13, T - 30 + W, 2)
    for at, expected in [(T - 30 + W - 1, 7), (T - 30 + W, 5), (T - 20 + W, 0)]:
        post(conn, at)
        assert used(conn, at) == expected


@pytest.mark.parametrize("lag", ["both_stale", "snapshot_ahead", "non_eof", "future_read"])
def test_live_timestamps_and_eof_gate_the_handoff(conn, lag):
    start(conn)
    rows = observed_and_hidden(conn)
    if lag == "both_stale":
        post(conn, T, rows)
        # Calling the board long after BOTH streams went stale.
        at = T + ge_bridge.MAX_AGE + 1
    elif lag == "snapshot_ahead":
        post(conn, T, rows)
        # Snapshot advances one second, proving another completed buy; cursor must catch up.
        view(conn, T + 1, [(1, A, 3, 3, "BOUGHT")])
        assert used(conn, T + 1) == 5
        post(conn, T + 2, bought(T + 1, 3, slot=1, clear=False))
        assert used(conn, T + 2) == 10
        return
    elif lag == "non_eof":
        post(conn, T, rows, eof=False)
        at = T
    else:
        # Ingest allows up to a day of game-PC skew. A future EOF must not prove live coverage.
        post(conn, T, rows, read_at=T + 86400)
        at = T
    assert used(conn, at) == 2
    # An accepted sequential live EOF reestablishes the timely upper bound.
    post(conn, at + 1)
    assert used(conn, at + 1) == 7


def test_recent_initial_file_falls_back_until_prestart_window_expires(conn):
    start(conn, T - 60)
    post(conn, T, observed_and_hidden(conn))
    assert used(conn, T) == 2
    at = T - 60 + W
    post(conn, at)
    assert used(conn, at) == 7


@pytest.mark.parametrize("gap", ["skipped", "rejected_line", "replacement", "unobserved_clear"])
def test_known_hole_ages_out_without_a_lifetime_ban(conn, gap):
    start(conn)
    pre = observed_and_hidden(conn)
    if gap == "replacement":
        post(conn, T - 3, pre)
        post(conn, T, [mark(T, "start"), mark(T, "login")], reset=True)
    elif gap == "unobserved_clear":
        pre += [
            offer(T - 2, "placed", slot=2, item=B),
            offer(T, "cleared", slot=2, item=B, state="CANCELLED_BUY", unobserved=True),
        ]
        post(conn, T, pre)
    else:
        rows = pre + ([mark(T, "bad_type")] if gap == "rejected_line" else [])
        got = post(conn, T, rows, skipped=int(gap == "skipped"))
        assert got["dropped"] == int(gap == "rejected_line")
    assert used(conn, T) == 2
    post(conn, T + 100, bought(T + 90, 3))
    assert used(conn, T + 100) == 2
    post(conn, T + W - 1)
    assert used(conn, T + W - 1) == 0
    post(conn, T + W)
    assert used(conn, T + W) == 3


def test_snapshot_counter_ahead_of_events_wins_until_the_same_offer_reconciles(conn):
    start(conn)
    rows = bought(T - 40, 4, slot=1) + [
        offer(T - 15, "placed", qty=10),
        offer(T - 14, "fill", qty=10, done=2, gp=2 * PRICE) | {"qty": 2},
    ]
    view(conn, T - 16)
    # Terminal snapshot reveals 3 more fills even though the file reached EOF.
    view(conn, T - 5, [(0, A, 10, 5, "CANCELLED_BUY")])
    post(conn, T, rows)
    assert used(conn, T) == 5
    # Arrival out of time order can happen. Cumulative done=5 synthesizes only delta=3.
    post(conn, T + 1, [offer(T - 6, "cancelled", qty=10, done=5)])
    assert used(conn, T + 1) == 9


def test_offline_and_inferred_fills_release_at_upper_bound(conn):
    start(conn)
    low, high = T - 600, T - 10
    rows = [
        offer(low - 10, "placed", qty=11),
        offer(high, "fill", qty=11, done=6, gp=4 * PRICE, offline=True, since=low * 1000)
        | {"qty": 4},  # two inferred from cumulative counters
        offer(high + 1, "cancelled", qty=11, done=6),
        offer(high + 2, "cleared", qty=11, done=6, state="CANCELLED_BUY"),
    ]
    post(conn, T, rows)
    assert [
        tuple(r) for r in conn.execute("SELECT basis, qty FROM event_fills ORDER BY fill_id")
    ] == [("gap", 2), ("offline", 4)]
    row = report(conn, T)
    assert row and (row["used"], row["next_release_at"], row["next_release_qty"]) == (
        6,
        high + W,
        6,
    )
    post(conn, high + W)
    assert used(conn, high + W) == 0


def test_family_caps_pool_once_and_overage_absorbs_the_first_expiry(conn):
    start(conn)
    i, j, *_ = FAMILY
    post(
        conn,
        T,
        bought(T - 50, 4, item=i) + bought(T - 40, 12, item=j) + bought(T - 30, 8, item=i),
    )
    row = report(conn, T, j)
    assert row and (
        row["used"],
        row["remaining"],
        row["next_release_at"],
        row["next_release_qty"],
    ) == (24, 0, T - 40 + W, 12)
    assert screener.load_limit_used(conn, T) == dict.fromkeys(FAMILY, 24)
    at = T - 40 + W
    post(conn, at)
    assert used(conn, at, j) == 8


def test_absent_empty_unfilled_pending_and_held_are_distinct(conn):
    with conn:
        offer_ledger.persist_recommendations(
            conn,
            [
                Candidate(
                    item_id=B,
                    name="Fixture B",
                    passed=True,
                    selected=True,
                    reasons=(),
                    flags=(),
                    bid=PRICE,
                    ask=2 * PRICE,
                    qty=8,
                    numbers={"capture": 0.05},
                )
            ],
            now=T - 2,
            mode="session",
            window_end_ts=None,
        )
    assert conn.execute("SELECT count(*) FROM recommendation_exposures").fetchone()[0] == 1
    assert screener.load_limit_used(conn, T) == {}
    start(conn)
    # Seven still ordered, nothing actually filled. Holdings of B do not use a buy allowance.
    view(
        conn,
        T - 1,
        [(1, UNLIMITED, 7, 0, "BUYING"), (0, FAMILY[0], 8, 0, "BUYING")],
        inventory=[(B, 3)],
    )
    post(
        conn,
        T,
        [
            offer(T - 2, "placed", slot=1, item=UNLIMITED, qty=7),
            offer(T - 2, "placed", item=FAMILY[0], qty=8),
        ],
    )
    assert conn.execute("SELECT count(*) FROM event_fills").fetchone()[0] == 0
    assert {UNLIMITED, *FAMILY} <= screener.active_buy_items(conn, T)
    row = report(conn, T, FAMILY[0])
    assert row and (row["remaining"], row["next_release_at"]) == (0, None)
    assert report(conn, T, UNLIMITED)["remaining"] is None
    assert report(conn, T, B) is None


def test_counter_conflict_survives_snapshot_replacement_and_process_restart(conn):
    start(conn)
    hidden = bought(T - 50, 3, slot=1)
    view(conn, T - 20)
    view(conn, T - 6, [(0, A, 9, 2, "CANCELLED_BUY")])
    view(conn, T - 3)
    post(conn, T, hidden)
    path = next(r["file"] for r in conn.execute("PRAGMA database_list") if r["name"] == "main")
    with closing(db.connect(path)) as reopened:
        # The current slots are EMPTY: the contradictory positive counter was seen earlier.
        assert used(reopened, T) == 2
        post(
            reopened,
            T + 1,
            [
                offer(T - 10, "placed"),
                offer(T - 7, "cancelled", done=2),
                offer(T - 4, "cleared", done=2, state="CANCELLED_BUY"),
            ],
        )
        assert used(reopened, T + 1) == 5


def test_committed_raw_batch_cannot_promote_an_incomplete_fold(conn, monkeypatch):
    start(conn)
    first = observed_and_hidden(conn)

    def fail_fold(*args, **kwargs):
        raise RuntimeError("test fold interrupted")

    with monkeypatch.context() as m:
        m.setattr(ge_events, "fold", fail_fold)
        with pytest.raises(RuntimeError, match="interrupted"):
            post(conn, T, first)
    assert used(conn, T) == 2
    assert not ge_events.active(conn)
    post(conn, T + 1)
    assert used(conn, T + 1) == 7


def test_pending_units_and_active_sibling_block_do_not_become_purchased_units(conn):
    start(conn)
    at = T - 20
    post(
        conn,
        T,
        [
            offer(at - 2, "placed", item=FAMILY[0], qty=9),
            offer(at, "fill", item=FAMILY[0], done=2, qty=9, gp=2 * PRICE) | {"qty": 2},
        ],
    )
    view(conn, T, [(0, FAMILY[0], 9, 2, "BUYING")])
    assert set(FAMILY) <= screener.active_buy_items(conn, T)
    assert report(conn, T, FAMILY[0])["next_release_at"] is None
    # After cancellation, only the two purchased units carry a cooldown. Seven unfilled units
    # were ever only a block on new orders. Market/GE purchases are not inferred from inventory.
    view(conn, T + 5, inventory=[(FAMILY[0], 2)])
    post(
        conn,
        T + 6,
        [
            offer(T + 1, "cancelled", qty=9, done=2, item=FAMILY[0]),
            offer(T + 3, "cleared", qty=9, done=2, item=FAMILY[0], state="CANCELLED_BUY"),
        ],
    )
    found = report(conn, T + 6, FAMILY[0])
    assert found and (
        found["used"],
        found["remaining"],
        found["next_release_at"],
        found["next_release_qty"],
    ) == (2, 18, at + W, 2)
    assert not (set(FAMILY) & screener.active_buy_items(conn, T + 6))


def test_unobserved_offline_session_recovers_after_resumption_window(conn):
    start(conn)
    post(conn, T, observed_and_hidden(conn) + [mark(T, "logout")])
    # Reading a quiet file repeatedly while logged out cannot verify the slot counters.
    post(conn, T + 10)
    assert used(conn, T + 10) == 2
    # On return, the old slot vanished without observed execution/collection (authoritative gap).
    post(
        conn,
        T + 21,
        [
            mark(T + 11, "login"),
            offer(T + 12, "placed", item=B, slot=1),
            offer(
                T + 20,
                "cleared",
                item=B,
                slot=1,
                state="CANCELLED_BUY",
                unobserved=True,
            ),
        ],
    )
    post(conn, T + 120, bought(T + 100, 6))
    assert used(conn, T + 120) == 2
    post(conn, T + 20 + W)
    assert used(conn, T + 20 + W) == 6


def test_opening_counter_expires_as_a_single_purchase_at_its_upper_bound(conn):
    started = T - W
    maybe_before_log = offer(started, "baseline", qty=10, done=4)
    post(
        conn,
        started,
        [mark(started - 1, "start"), mark(started, "login"), maybe_before_log],
    )
    view(conn, started, [(0, A, 10, 4, "BUYING")])
    # At startup both sources see four pre-existing units, of unknown fill times.
    post(
        conn,
        started + 2,
        [
            offer(started + 1, "cancelled", qty=10, done=4),
            offer(started + 2, "cleared", qty=10, done=4, state="CANCELLED_BUY"),
        ],
    )
    view(conn, started + 3)
    post(conn, T - 1, bought(T - 10, 3, slot=1))
    # New log does not claim the preceding four hours; the conservative opening balance remains.
    earliest = report(conn, T - 1)
    assert earliest and earliest["next_release_at"] == T
    post(conn, T)
    # Startup's four have now expired; only three independently observed inside the window remain.
    assert used(conn, T) == 3


def test_rotated_predecessor_drain_keeps_history_but_needs_a_new_live_eof(conn):
    start(conn)
    post(conn, T, observed_and_hidden(conn))
    previous = ge_events.cursor(conn)
    assert report(conn, T)["source"] == "events"
    packet = {
        "base": previous,
        "from": previous["offset"],
        "to": 0,
        "anchor": "",
        "eof": False,
        "read_at": (T + 1) * 1000,
        "skipped": 0,
        "events": [],
    }
    ge_events.save(conn, packet, T + 1)
    assert report(conn, T + 1)["source"] == "snapshot"
    # A second delivery from the previous reader cannot promote any new covered time.
    ge_events.save(conn, packet | {"eof": True, "read_at": (T + 2) * 1000}, T + 2)
    assert used(conn, T + 2) == 2
    post(conn, T + 3, reset=True)
    result = report(conn, T + 3)
    assert (result["source"], result["source_as_of"], result["observed_qty"]) == (
        "events",
        T + 3,
        7,
    )


def test_prior_database_observations_are_conservative_until_expiry(conn):
    start(conn)
    post(conn, T, observed_and_hidden(conn))
    # A database created before the coverage recorder has neither type of checkpoint.
    with conn:
        conn.execute("DELETE FROM settings WHERE key GLOB 'ge_allowance.*'")
    assert used(conn, T) == 2
    post(conn, T + 1)
    assert used(conn, T + 1) == 2
    post(conn, T + 60, bought(T + 50, 3))
    post(conn, T + 1 + W)
    assert used(conn, T + 1 + W) == 3


def test_missing_legacy_witness_uses_snapshot_observations(conn):
    start(conn)
    post(conn, T, observed_and_hidden(conn))
    conn.execute("DELETE FROM settings WHERE key GLOB 'ge_allowance.observation.*'")
    assert (used(conn, T), report(conn, T)["source_as_of"]) == (2, T - 26)


def test_day_size_combines_only_proven_purchases_per_dose_on_incomplete_history(conn):
    start(conn, T - 90)  # the earlier four-hour history is unavailable
    view(conn, T - 32)
    view(conn, T - 29, [(0, FAMILY[0], 2, 2, "BOUGHT")])
    view(conn, T - 26)
    view(conn, T - 18, [(2, FAMILY[2], 3, 3, "BOUGHT")])
    view(conn, T - 15)
    post(conn, T, bought(T - 30, 2, item=FAMILY[0]) + bought(T - 22, 5, item=FAMILY[1], slot=1))
    rows = screener.buy_limit_report(conn, T)
    assert rows[0]["source"] == "snapshot" and rows[0]["used"] == 5
    # Two units appear in both sources, five only in the event log, three only on the board.
    assert screener._day_limit_used(conn, T, rows) == dict.fromkeys(FAMILY, 10)
    assert used(conn, T, FAMILY[0]) == 5
    later = T + W
    assert screener._day_limit_used(conn, later, screener.buy_limit_report(conn, later)) == {}


def test_preserves_last_verified_unchanged_purse_clock_across_repeated_logout(conn):
    import test_web_trade_log as web

    def board(at, logged_in):
        payload = web.bridge_snapshot(at, logged_in=logged_in)
        ge_bridge.save(conn, payload, at)

    board(T - 80, True)
    post(
        conn,
        T - 50,
        [
            offer(T - 60, "placed"),
            offer(T - 56, "cancelled"),
            offer(T - 55, "cleared", state="CANCELLED_BUY"),
        ],
    )
    board(T - 40, True)
    board(T - 10, False)
    board(T - 5, False)
    assert not ge_events.unconfirmed_buys(conn, ge_bridge.load(conn, T), T).waiting
    assert (
        conn.execute("SELECT max(ts) FROM cash_series WHERE inventory_cash IS NOT NULL").fetchone()[
            0
        ]
        == T - 80
    )
