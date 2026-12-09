"""Every buy row the page shows is recorded (DECISIONS 189): the rows recorded before exactly as
before, every other one for the record only, each with its panel, its position in the engine's
order, the model's id and score and the engine's numbers; a buy also links to the shown row that
explains it when every recorded row counts. Synthetic stores only."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace

from fastapi.testclient import TestClient
from test_end_of_session import NOW, save, setup  # noqa: F401 (setup: a fixture)
from test_ge_events import ITEM, OTHER, T0, batch, partial_buy_cancelled
from test_ge_events import conn as events_conn  # noqa: F401 (a fixture)
from test_ml_slot import MODEL, engine  # noqa: F401 (engine: a fixture)
from test_offer_ledger import T0 as SNAP_T0
from test_offer_ledger import candidate, feed, lifecycles, persist
from test_offer_ledger import conn as ledger_conn  # noqa: F401 (a fixture)
from test_web_bid_test import draw, liquid_cand
from test_web_bid_test import env as bid_env  # noqa: F401 (a fixture)

from ge_advisor import db, ge_events, offer_ledger, screener, storage_split
from ge_advisor.engine import overnight_signals
from ge_advisor.web.app import create_app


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


def get(cfg, *urls):
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        return [client.get(url).text for url in urls]


# --- Buy now ---------------------------------------------------------------------------------


def test_buy_now_records_its_plan_as_before_and_more_ideas_for_the_record(engine):  # noqa: F811
    _, on = engine
    save(on, {0: ("BUYING", 1001, 5_000, 100, 0, 0)}, cash=7_000_000)
    get(on, "/flip/section/buy")
    rows = recorded(on)
    before = [r for r in rows if r["record_only"] is None]
    rest = [r for r in rows if r["record_only"] == 1]
    # The model's plan, recorded as before and first (test_ml_slot), now with its record.
    assert [r["item_id"] for r in before] == [2001, 2002, 2006, 2007, 2009, 2010, 2011]
    assert max(r["rec_id"] for r in before) < min(r["rec_id"] for r in rest)
    plan = {r["item_id"]: r["shown"] for r in before}
    assert all(s["panel"] == "plan" and s["ml_model"] == MODEL and s["slots"] == 7
               for s in plan.values())  # fmt: skip
    # Its position in the engine's own order, and the score the model gave its family.
    assert plan[2006]["rank"] == 6 and plan[2006]["ml_score"] == 500.0
    assert plan[2001]["rank"] == 1 and plan[2001]["ml_score"] == -1000.0
    # More ideas beside a plan: for the record only, scored where the model's pool had them.
    ideas = {r["item_id"]: r["shown"] for r in rest}
    assert {2003, 2004, 2005, 2008, 2012} <= set(ideas)
    assert all(s["panel"] == "idea" and s["ml_model"] == MODEL for s in ideas.values())
    assert "ml_score" in ideas[2003] and "ml_score" not in ideas[2012]  # pool: 2001..2011
    assert ideas[2012]["rank"] == 12
    # The engine's numbers, as the row had them.
    assert plan[2006]["E_buy"] == 1e9 and plan[2006]["touch_rate_buy"] == 1e6
    assert setting(on, offer_ledger.SHOWN_STARTED_KEY) == NOW


def test_with_every_slot_taken_the_next_up_picks_are_recorded_for_the_record(engine):  # noqa: F811
    _, on = engine
    save(on, {i: ("BUYING", 1001 + i, 5_000, 100, 0, 0) for i in range(8)}, cash=7_000_000)
    get(on, "/flip/section/buy")
    rows = recorded(on)
    next_up = [r for r in rows if r["shown"]["panel"] == "next_up"]
    assert [r["item_id"] for r in next_up] == [2006, 2007, 2001]
    assert all(r["record_only"] == 1 and r["shown"]["slots"] == 0 for r in next_up)
    assert all(r["shown"]["ml_model"] == MODEL and "ml_score" in r["shown"] for r in next_up)
    # Rows recorded for the record only start no clock of the record as before.
    assert all(r["record_only"] == 1 for r in rows)
    assert setting(on, "ml_all.started") is None


def test_without_a_model_rows_carry_no_model(engine):  # noqa: F811
    off, _ = engine
    save(off, {0: ("BUYING", 1001, 5_000, 100, 0, 0)}, cash=7_000_000)
    get(off, "/flip/section/buy")
    rows = recorded(off)
    assert [r["item_id"] for r in rows if r["record_only"] is None] == list(range(2001, 2008))
    assert not any("ml_model" in r["shown"] or "ml_score" in r["shown"] for r in rows)


def test_volume_flips_are_recorded_at_their_own_size_in_the_test_as_before_else_for_the_record(
    bid_env,  # noqa: F811
    set_params,
):
    client, conn, monkeypatch = bid_env
    c = liquid_cand(4151, "Abyssal whip", ref=999.6, ask=1_120, sold=50, ep=0, selected=False)
    flip = {"item_id": 4151, "name": "Abyssal whip", "bid": 1_001, "ask": 1_120,
            "unit_profit": c.unit_profit, "max_buy": 5_000, "quantity_bound": "buy limit",
            "cost": 5_005_000, "quick_profit": 5_000 * c.unit_profit, "session_profit": 4_850,
            "sold": 50, "ep": 4_850, "roi": 0.09, "buy_time_h": 0.5, "sell_time_h": 0.5,
            "cycle_h": 1.1, "hourly_buy_vol": 5_000.0, "hourly_sell_vol": 5_000.0,
            "buy_limit": 10_000, "limit_remaining": 10_000, "flags": (),
            "in_plan": False}  # fmt: skip
    meta = {"newest_ts": 1, "volume_flips": [flip]}
    monkeypatch.setattr(screener, "run_screen", lambda *a, **kw: ([c], meta))
    query = (
        "SELECT rec_qty, bid_arm, record_only, shown_json ->> 'panel' "
        "FROM screener_recommendations ORDER BY rec_id"
    )
    set_params(bid_experiment=False)  # outside the test: for the record only
    client.get("/flip/section/buy")
    assert [tuple(r) for r in conn.execute(query)] == [
        (100, None, None, "idea"),  # More ideas without a plan, as before
        (5_000, None, 1, "volume_flip"),
    ]
    set_params(bid_experiment=True)
    draw(monkeypatch, "deep")  # in the test: as before, at its own size and arm
    client.get("/flip/section/buy")
    # The idea row is the same recommendation as before; the flip in the test is a new one.
    assert [tuple(r) for r in conn.execute(query)][2:] == [(5_000, "deep", None, "volume_flip")]


# --- At day low, Overnight and the checklists --------------------------------------------------


def test_dips_overnight_and_checklists_are_recorded_with_their_panels(setup, monkeypatch):  # noqa: F811
    cfg, _ = setup
    screen = screener.run_screen

    def run_screen(*args, **kw):
        # The fixture's offers, each with its capture and the first two planned, as screened.
        cands, meta = screen(*args, **kw)
        return [
            replace(c, selected=k < 2, numbers={"capture": 0.1, "E_buy": 50.0})
            for k, c in enumerate(cands)
        ], meta

    monkeypatch.setattr(screener, "run_screen", run_screen)
    save(cfg, {}, cash=10_000_000, bank=10_000_000)
    get(
        cfg,
        "/flip",
        "/flip/section/overnight",
        f"/flip?mode=night&started={NOW}",
        "/flip?mode=morning",
    )
    panels = {}
    for r in recorded(cfg):
        panels.setdefault(r["shown"]["panel"], []).append(r)
    # At day low on the page: sized for Buy now, for the record only, at the dip rule's capture.
    day_low = panels["day_low"]
    assert [r["item_id"] for r in day_low] == [3001, 3002, 3003]
    assert [r["shown"]["rank"] for r in day_low] == [1, 2, 3]
    assert all(
        r["mode"] == "flip_now"
        and r["record_only"] == 1
        and r["assumed_capture_rate"] == overnight_signals.SELL_CAPTURE
        and r["shown"]["record"] == 10
        for r in day_low
    )
    # Buy now's plan, Overnight's bids and both checklists' picks as before, in the engine's
    # order; the dips Overnight lists for the record only.
    for panel in ("plan", "overnight", "night", "morning"):
        assert panels[panel] and all(r["record_only"] is None for r in panels[panel]), panel
        assert all(type(r["shown"]["rank"]) is int for r in panels[panel]), panel
    assert all(r["mode"] == "overnight" for r in panels["overnight"] + panels["night"])
    dips = panels["overnight_dip"]
    assert [r["item_id"] for r in dips] == [3001, 3002, 3003]
    assert all(r["mode"] == "overnight" and r["record_only"] == 1 for r in dips)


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
