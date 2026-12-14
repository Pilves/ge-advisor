"""Every buy row the page shows is recorded (DECISIONS 189): the rows recorded before exactly as
before, every other one for the record only, each with its panel, its position in the engine's
order, the model's id and score and the engine's numbers; a buy also links to the shown row that
explains it when every recorded row counts. Synthetic stores only."""

import json
import sqlite3
from contextlib import closing

from test_end_of_session import NOW, save  # noqa: F401 (setup: a fixture)
from test_ge_events import ITEM, OTHER, T0, batch, partial_buy_cancelled
from test_ge_events import conn as events_conn  # noqa: F401 (a fixture)
from test_ml_slot import MODEL  # noqa: F401 (engine: a fixture)
from test_offer_ledger import T0 as SNAP_T0
from test_offer_ledger import candidate, feed, lifecycles, persist
from test_offer_ledger import conn as ledger_conn  # noqa: F401 (a fixture)

from ge_advisor import db, ge_events, offer_ledger, storage_split


def recorded(cfg) -> list[dict]:
    with closing(db.account_connection(cfg)) as conn:
        rows = conn.execute(
            "SELECT rec_id, mode, item_id, assumed_capture_rate, record_only, shown_json "
            "FROM screener_recommendations ORDER BY rec_id"
        ).fetchall()
    return [dict(r) | {"shown": json.loads(r["shown_json"] or "null")} for r in rows]


def setting(cfg, key):
    with closing(db.account_connection(cfg)) as conn:
        row = conn.execute("SELECT value_json FROM settings WHERE key = ?", (key,)).fetchone()
    return None if row is None else json.loads(row[0])


# --- Buy now ---------------------------------------------------------------------------------


# --- At day low, Overnight and the checklists --------------------------------------------------


# --- links -----------------------------------------------------------------------------------


def shown_row(conn, rec_id, shown_ts, *, bid=976, record_only=None, panel="plan", item=ITEM):
    record = json.dumps({"panel": panel, "rank": rec_id, "E_buy": 12.5})
    with conn:
        conn.execute(
            "INSERT INTO screener_recommendations (rec_id, fingerprint, mode, item_id, "
            "rec_buy_price, rec_sell_price, rec_qty, liquidity_tier, created_ts, last_seen_ts, "
            "assumed_capture_rate, expected_sold_qty, record_only, shown_json) "
            "VALUES (?, ?, 'flip_now', ?, ?, 1100, 4334, 2, ?, ?, 0.05, 12.5, ?, ?)",
            (rec_id, f"fp{rec_id}", item, bid, shown_ts, shown_ts, record_only, record),
        )
        conn.execute(
            "INSERT INTO recommendation_exposures (rec_id, shown_ts, forecast_json) "
            "VALUES (?, ?, json_set(?, '$.recorded_at_ms', ?, '$.expected_sold_qty', 12.5))",
            (rec_id, shown_ts, record, shown_ts * 1000),
        )


def link_of(conn):
    return dict(
        conn.execute(
            "SELECT status, rec_id, bid_test, shown_rec_id, shown_json FROM event_offer_links"
        ).fetchone()
    )


def test_a_buy_from_a_row_recorded_for_the_record_links_only_in_the_shown_columns(events_conn):  # noqa: F811
    placed = T0 // 1000
    shown_row(events_conn, 1, placed - 3_600, bid=500)  # recorded as before, another price
    shown_row(events_conn, 2, placed - 120, record_only=1, panel="idea")
    ge_events.save(events_conn, batch(partial_buy_cancelled()), placed + 600)
    got = link_of(events_conn)
    # The link as before: nothing recorded as before matched.
    assert (got["status"], got["rec_id"], got["bid_test"]) == ("none", None, None)
    assert got["shown_rec_id"] == 2
    record = json.loads(got["shown_json"])
    assert record == {"panel": "idea", "rank": 2, "E_buy": 12.5, "expected_sold_qty": 12.5,
                      "recorded_at_ms": (placed - 120)*1000, "mode": "flip_now",
                      "shown_ts": placed - 120, "bid": 976, "ask": 1100, "qty": 4334}  # fmt: skip
    # Named by shown_rec_id alone, the row is kept 30 days (r68 R2); row 1 goes at two.
    now = placed + 3 * 86_400
    with events_conn:
        offer_ledger._prune_recommendations(
            events_conn,
            now - offer_ledger.RECOMMENDATION_RETENTION_S,
            now - offer_ledger.LINKED_RETENTION_S,
        )
    rows = events_conn.execute("SELECT rec_id FROM screener_recommendations").fetchall()
    assert [r[0] for r in rows] == [2]


def test_rows_recorded_as_before_keep_their_link_and_the_shown_link_takes_the_latest(events_conn):  # noqa: F811
    placed = T0 // 1000
    shown_row(events_conn, 1, placed - 300)
    with events_conn:
        events_conn.execute(
            "UPDATE screener_recommendations SET bid_arm='plus1', bid_ref=975 WHERE rec_id=1"
        )
    # Later, the same price with another arm, for the record only: were it read as before, the
    # two arms would make the buy ambiguous for the bid placement test (bid_test 0).
    shown_row(events_conn, 2, placed - 60, record_only=1, panel="volume_flip")
    with events_conn:
        events_conn.execute(
            "UPDATE screener_recommendations SET bid_arm='join', bid_ref=975 WHERE rec_id=2"
        )
    ge_events.save(events_conn, batch(partial_buy_cancelled()), placed + 600)
    got = link_of(events_conn)
    assert (got["status"], got["rec_id"], got["bid_test"]) == ("app", 1, 1)
    assert got["shown_rec_id"] == 2


def test_a_linked_buy_keeps_its_shown_row_thirty_days_and_its_record_after(events_conn):  # noqa: F811
    """RECORDING-GAPS 5 and r68 R2: rows a buy links to only from event_offer_links (rec_id or
    shown_rec_id) are kept LINKED_RETENTION_S after they were last shown, unlinked ones two
    days; the link carries the shown row's record for after that."""
    placed = T0 // 1000
    shown_row(events_conn, 1, placed - 120)
    shown_row(events_conn, 2, placed - 120, record_only=1, panel="idea", item=OTHER)
    ge_events.save(events_conn, batch(partial_buy_cancelled()), placed + 600)

    def prune(now):
        with events_conn:
            offer_ledger._prune_recommendations(
                events_conn,
                now - offer_ledger.RECOMMENDATION_RETENTION_S,
                now - offer_ledger.LINKED_RETENTION_S,
            )
        rows = events_conn.execute("SELECT rec_id FROM screener_recommendations").fetchall()
        exposures = events_conn.execute("SELECT count(*) FROM recommendation_exposures")
        return [r[0] for r in rows], exposures.fetchone()[0]

    assert prune(placed + 3 * 86_400) == ([1], 1)  # the unlinked row went at two days
    assert prune(placed + 30 * 86_400 - 121) == ([1], 1)
    assert prune(placed + 30 * 86_400) == ([], 0)
    got = link_of(events_conn)
    assert (got["rec_id"], got["shown_rec_id"]) == (1, 1)
    assert json.loads(got["shown_json"])["E_buy"] == 12.5


def test_record_only_rows_are_pruned_like_the_rest(events_conn):  # noqa: F811
    shown_row(events_conn, 1, NOW - 3 * 86_400, record_only=1)
    shown_row(events_conn, 2, NOW - 60, record_only=1)
    with events_conn:
        offer_ledger._prune_recommendations(
            events_conn,
            NOW - offer_ledger.RECOMMENDATION_RETENTION_S,
            NOW - offer_ledger.LINKED_RETENTION_S,
        )
    ids = [r[0] for r in events_conn.execute("SELECT rec_id FROM screener_recommendations")]
    assert ids == [2]


def test_the_snapshot_attribution_reads_only_rows_recorded_as_before(ledger_conn):  # noqa: F811
    record = {"record_only": True, "shown": {"panel": "idea", "rank": 3}}
    persist(ledger_conn, [candidate(**record)], SNAP_T0 + 30)
    feed(ledger_conn, (0, {}), (60, {0: ("BUYING", 4151, 1_000, 20, 0, 0)}))
    (life,) = lifecycles(ledger_conn)
    assert (life["attribution_status"], life["recommendation_id"]) == ("UNMATCHED", None)
    # With the same quote also recorded as before, it is that row's, never ambiguous.
    persist(ledger_conn, [candidate(shown={"panel": "plan", "rank": 3})], SNAP_T0 + 90)
    feed(ledger_conn, (120, {}), (180, {0: ("BUYING", 4151, 1_000, 20, 0, 0)}))
    life = lifecycles(ledger_conn)[-1]
    assert life["attribution_status"] == "EXACT"
    fingerprints = ledger_conn.execute(
        "SELECT count(DISTINCT fingerprint), count(*) FROM screener_recommendations"
    ).fetchone()
    assert tuple(fingerprints) == (2, 2)


# --- the migration ---------------------------------------------------------------------------


def test_a_schema_3_store_gains_the_columns_and_keeps_its_rows(tmp_path):
    path = tmp_path / "default.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(f"PRAGMA application_id={db.ACCOUNT_ID}")
        for number in (1, 2, 3):
            entry = next(
                p for p in (db.files("ge_advisor.migrations") / "account").iterdir()
                if p.name.startswith(f"{number:04d}_")
            )  # fmt: skip
            conn.executescript(entry.read_text())
            conn.execute(f"PRAGMA user_version={number}")
        conn.execute(
            "INSERT INTO screener_recommendations (fingerprint, mode, item_id, rec_buy_price, "
            "rec_sell_price, rec_qty, created_ts, last_seen_ts, assumed_capture_rate) "
            "VALUES ('old', 'flip_now', 4151, 1, 2, 3, 0, 0, 0.5)"
        )
        conn.commit()
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            storage_split._numbered(conn, "account")
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 8
        old = conn.execute(
            "SELECT fingerprint, shown_json, record_only FROM screener_recommendations"
        ).fetchone()
        assert old == ("old", None, None)
        columns = {r[1] for r in conn.execute("PRAGMA table_info(event_offer_links)")}
        assert {"shown_rec_id", "shown_json"} <= columns
