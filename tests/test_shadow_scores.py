"""Shadow scores in the app (DECISIONS 140): recorded with a shown row at its first showing,
carried into a buy's link, NULL whenever a table or the scoring fails, never read by the ranking,
and summarised on /calibration. The migration is additive: older code runs on the new schema."""

import json
import shutil
import subprocess
import sys
from contextlib import closing
from importlib.resources import files

import pytest
import test_ge_events as ev
import test_offer_ledger as ol
import test_web_trade_log as t
from fastapi.testclient import TestClient
from store_fixture import seed_connection
from test_web_buy_now import BONDS, buy_section, full_slots

from ge_advisor import db, ge_events, offer_ledger, screener, shadow_scores
from ge_advisor.engine import placement, shadow
from ge_advisor.engine.tax import net_proceeds
from ge_advisor.web.app import create_app

SHADOW = "shadow_a8, shadow_a8_version, shadow_fill5, shadow_fill5_version"


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(screener, "_cached", None)
    monkeypatch.setattr(placement, "arm_for", lambda item_id, now: "plus1")
    cfg = t.make_cfg(tmp_path / "shadow.db")
    with (
        closing(seed_connection(cfg)) as conn,
        TestClient(create_app(cfg, run_ingest=False, clock=lambda: t.NOW)) as client,
    ):
        t.seed_market(conn)
        full_slots(conn, [*BONDS, ("EMPTY", 0, 0, 0, 0, 0)], cash=30_000)
        yield client, conn, monkeypatch


def recorded(conn):
    return [
        tuple(r)
        for r in conn.execute(
            f"SELECT item_id, rec_buy_price, rec_qty, {SHADOW} FROM screener_recommendations"
        )
    ]


def test_a_shown_row_is_recorded_with_both_scores_and_their_versions(env):
    client, conn, _ = env
    page = buy_section(client.get("/flip").text)
    ((item, bid, qty, a8, a8_v, fill5, fill5_v),) = recorded(conn)
    assert (item, bid, qty) == (t.WHIP, 1_001, 29)
    assert type(a8) is int and 0 < fill5 < 1
    assert (a8_v, fill5_v) == ("r22-fold1118", "r22-owner1117")
    assert "shadow" not in page.lower()  # the Buy now page shows nothing of it


@pytest.mark.parametrize("failure", ["missing", "malformed", "raises"])
def test_without_usable_tables_the_same_row_is_recorded_with_null_scores(env, failure, tmp_path):
    client, conn, monkeypatch = env
    page = buy_section(client.get("/flip").text)
    want = [r[:3] + (None,) * 4 for r in recorded(conn)]
    with conn:
        conn.execute("DELETE FROM recommendation_exposures")
        conn.execute("DELETE FROM screener_recommendations")
    folder = tmp_path / "tables"
    folder.mkdir()
    if failure == "malformed":
        (folder / "ranker_points_a8.json").write_text('{"version": "x", "features": [}')
        (folder / "fill5_lr8.json").write_text(json.dumps({"version": "x", "terms": []}))
    if failure == "raises":

        def boom(*args, **kwargs):
            raise ZeroDivisionError

        monkeypatch.setattr(shadow, "row_scores", boom)
    else:
        monkeypatch.setattr(
            shadow_scores, "default_tables", lambda: shadow_scores.load_tables(folder)
        )
    assert buy_section(client.get("/flip").text) == page
    assert recorded(conn) == want


def test_one_unusable_table_leaves_the_other_score(tmp_path):
    folder = tmp_path / "tables"
    shutil.copytree(files("ge_advisor.data").joinpath("shadow"), folder)
    (folder / "ranker_points_a8.json").unlink()
    tables = shadow_scores.load_tables(folder)
    assert tables.a8 is None and tables.fill5 is not None


def test_a_score_is_kept_from_the_first_showing(tmp_path):
    with closing(db.connect(tmp_path / "first.db")) as c:
        db.migrate(c)
        for at, score in ((ol.T0, 1), (ol.T0 + offer_ledger.EXPOSURE_INTERVAL_S, 2)):
            with c:
                offer_ledger.persist_recommendations(
                    c,
                    [ol.candidate()],
                    now=at,
                    mode="session",
                    window_end_ts=None,
                    shadow={ol.ITEM: shadow.Scores(score, f"v{score}", score / 4, f"f{score}")},
                )
        assert c.execute("SELECT count(*) FROM recommendation_exposures").fetchone()[0] == 2
        row = c.execute(f"SELECT {SHADOW} FROM screener_recommendations").fetchone()
        assert tuple(row) == (1, "v1", 0.25, "f1")


def test_a_buy_carries_the_scores_of_the_row_it_was_placed_from(tmp_path):
    with closing(db.connect(tmp_path / "events.db")) as conn:
        db.migrate(conn)
        db.upsert_items(conn, [(ev.ITEM, "Abyssal whip", True, 70, None, None, None)], ev.NOW)
        placed = ev.T0 // 1000
        ev.recommend(conn, 1, placed - 120)
        with conn:
            conn.execute(
                "UPDATE screener_recommendations SET shadow_a8 = 12345, "
                "shadow_a8_version = 'a', shadow_fill5 = 0.25, shadow_fill5_version = 'f'"
            )
        ge_events.save(conn, ev.batch(ev.partial_buy_cancelled()), ev.NOW)
        row = conn.execute(f"SELECT status, rec_id, {SHADOW} FROM event_offer_links").fetchone()
        assert tuple(row) == ("app", 1, 12345, "a", 0.25, "f")


def released_schema(path, monkeypatch, version):
    old = path.parent / "old_migrations"
    old.mkdir()
    for entry in files("ge_advisor.migrations").iterdir():
        if (entry.name.endswith(".sql") and int(entry.name[:4]) <= 27) or (
            version == 28 and entry.name == "0028_item_icon.sql"
        ):
            shutil.copy(entry, old / entry.name)
    monkeypatch.setattr(db, "files", lambda _pkg: old)
    c = db.connect(path)
    assert db.migrate(c) == version
    monkeypatch.undo()
    return c


@pytest.mark.parametrize("version", [27, 28])
def test_the_migration_adds_nullable_columns_and_runs_once(tmp_path, monkeypatch, version):
    with closing(released_schema(tmp_path / "before.db", monkeypatch, version)) as c:
        ev.recommend(c, 1, ev.NOW - 60, sampled=False)
        db.set_poll_state(c, "mapping", ok_at=ev.NOW, etag='"current"')
        assert db.migrate(c) == 35
        assert db.migrate(c) == 35  # a second run is a no-op
        assert "icon" in {r[1] for r in c.execute("PRAGMA table_info(items)")}
        assert db.get_poll_state(c, "mapping")["etag"] == (None if version == 27 else '"current"')
        row = c.execute(f"SELECT {SHADOW} FROM screener_recommendations").fetchone()
        assert tuple(row) == (None,) * 4
        for table in ("screener_recommendations", "event_offer_links"):
            cols = {r[1] for r in c.execute(f"PRAGMA table_info({table})")}
            assert set(SHADOW.split(", ")) <= cols
        with pytest.raises(Exception, match="CHECK"), c:
            c.execute("UPDATE screener_recommendations SET shadow_a8 = 5")  # without a version
        with pytest.raises(Exception, match="CHECK"), c:
            c.execute("UPDATE screener_recommendations SET shadow_fill5 = 1.5, "
                      "shadow_fill5_version = 'v'")  # fmt: skip


def test_code_from_before_the_migration_still_writes_and_links_on_the_new_schema(tmp_path):
    """An older image runs against a migrated database: its inserts name only the columns it
    knows (schema 27's, verbatim), and the new ones are nullable."""
    with closing(db.connect(tmp_path / "29.db")) as c:
        db.migrate(c)
        with c:
            c.execute(
                "INSERT INTO screener_recommendations (fingerprint, mode, item_id, rec_buy_price, "
                "rec_sell_price, rec_qty, liquidity_tier, created_ts, last_seen_ts, "
                "window_end_ts, assumed_capture_rate, buy_limit, remaining_limit, "
                "expected_sold_qty, bid_arm, bid_ref) "
                "VALUES ('f', 'flip_now', ?, 976, 1100, 10, 2, 1, 1, NULL, 0.5, 70, 70, 3.0, "
                "NULL, NULL)",
                (ev.ITEM,),
            )
            c.execute(
                "INSERT INTO ge_bridge_events (event_id, t_ms, type, slot, body, received_at) "
                "VALUES (7, 1000, 'placed', 3, '{}', 1)"
            )
            c.execute(
                "INSERT OR IGNORE INTO event_offer_links (offer_id, status, rec_id, mode, "
                "shown_ts, rec_bid, rec_ask, rec_qty, expected_sold_qty, liquidity_tier, "
                "bid_arm, bid_ref, bid_test, linked_at) "
                "VALUES (7, 'app', 1, 'flip_now', 1, 976, 1100, 10, 3.0, 2, NULL, NULL, NULL, 1)"
            )
        for table in ("event_offer_links", "screener_recommendations"):
            assert tuple(c.execute(f"SELECT {SHADOW} FROM {table}").fetchone()) == (None,) * 4


def test_the_ranking_code_never_imports_the_shadow_modules():
    ranking = [
        "ge_advisor.screener",
        "ge_advisor.web.trade_log",
        *(
            f"ge_advisor.engine.{e.name[:-3]}"
            for e in files("ge_advisor.engine").iterdir()
            if e.name.endswith(".py") and e.name not in ("__init__.py", "shadow.py")
        ),
    ]
    code = (
        "import sys\n"
        f"for m in {ranking!r}: __import__(m)\n"
        "bad = [m for m in ('ge_advisor.engine.shadow', 'ge_advisor.shadow_scores') "
        "if m in sys.modules]\n"
        "print(len(sys.modules)); assert not bad, bad\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


# --- the /calibration panel -----------------------------------------------------------------


def scored_buys(conn, n):
    """n app picks of ITEM, 15 min apart: pick i scores A8 = i and fill5 0.8 when its bid fills
    at once (even i) or 0.2 when it takes 400 s (odd i); its 40 units then sell for 1,000 + 10 i
    each. Returns the time after which every pick's 6 h has passed."""
    events = []
    for i in range(n):
        s = 900 * i
        placed = ev.T0 // 1000 + s
        ev.recommend(conn, i + 1, placed - 30)
        with conn:
            conn.execute(
                "UPDATE screener_recommendations SET shadow_a8 = ?, shadow_a8_version = 'a', "
                "shadow_fill5 = ?, shadow_fill5_version = 'f' WHERE rec_id = ?",
                (i, (0.8 if i % 2 == 0 else 0.2) + i / 1000, i + 1),
            )
        wait = 2 if i % 2 == 0 else 400
        price = 1_000 + 10 * i
        events += [
            ev.offer_event("placed", s, 3, "buy", ev.ITEM, 976, 40, 0, 0),
            ev.offer_event(
                "fill", s + wait, 3, "buy", ev.ITEM, 976, 40, 40, 39_040, qty=40, gp=39_040
            ),  # fmt: skip
            ev.offer_event("completed", s + wait, 3, "buy", ev.ITEM, 976, 40, 40, 39_040),
            ev.offer_event("cleared", s + wait + 1, 3, "buy", ev.ITEM, 976, 40, 40, 39_040),
            *ev.quick_sale(s + wait + 2, price=price),
        ]
    return events, ev.T0 // 1000 + 900 * n + 7 * 3600


def test_the_panel_is_empty_until_scored_buys_exist(tmp_path):
    with closing(db.connect(tmp_path / "p.db")) as c:
        db.migrate(c)
        p = shadow_scores.panel(c, ev.NOW)
        assert p["a8"] == {"scored": 0, "known": 0, "thirds": None}
        assert p["fill5"] == {"scored": 0, "known": 0, "thirds": None}


def test_the_panel_splits_scored_buys_into_thirds_once_each_has_ten(tmp_path):
    with closing(db.connect(tmp_path / "p.db")) as c:
        db.migrate(c)
        db.upsert_items(c, [(ev.ITEM, "Abyssal whip", True, 70, None, None, None)], ev.NOW)
        events, later = scored_buys(c, 30)
        ge_events.save(c, ev.batch(events, read_at=later * 1000), later)
        p = shadow_scores.panel(c, later)
        assert (p["a8"]["scored"], p["a8"]["known"]) == (30, 30)
        low, mid, high = p["a8"]["thirds"]
        assert [g["n"] for g in (low, mid, high)] == [10, 10, 10]
        assert low["score"] == 4.5 and high["score"] == 24.5
        # 40 x (1,000 + 10 i - 2% tax) - 39,040
        assert low["realised"] < mid["realised"] < high["realised"]
        assert (
            high["realised"]
            == sum(40 * net_proceeds(1_000 + 10 * i) - 39_040 for i in range(20, 30)) / 10
        )
        slow, _, fast = p["fill5"]["thirds"]
        assert (slow["observed"], fast["observed"]) == (0.0, 1.0)
        assert slow["predicted"] < 0.3 < 0.7 < fast["predicted"]
        # one buy short of ten per third: counts only
        assert shadow_scores.panel(c, ev.T0 // 1000 + 900 * 29 - 1)["a8"]["thirds"] is None


def test_calibration_shows_the_panel_empty_then_by_thirds(tmp_path):
    cfg = t.make_cfg(tmp_path / "cal.db")
    with closing(seed_connection(cfg)) as c:
        db.migrate(c)
        db.upsert_items(c, [(ev.ITEM, "Abyssal whip", True, 70, None, None, None)], ev.NOW)
        with TestClient(create_app(cfg, run_ingest=False, clock=lambda: ev.NOW)) as client:
            page = client.get("/calibration").text
        panel = page.split('id="shadow"', 1)[1].split("</section>", 1)[0]
        assert "Shadow models" in panel and "not used for picks" in panel
        assert panel.count("No scored buys yet.") == 2
        events, later = scored_buys(c, 30)
        ge_events.save(c, ev.batch(events, read_at=later * 1000), later)
        with TestClient(create_app(cfg, run_ingest=False, clock=lambda: later)) as client:
            panel = client.get("/calibration").text.split('id="shadow"', 1)[1]
        panel = panel.split("</section>", 1)[0]
        assert "30 app buys scored, 30 with their 6 h outcome." in panel
        assert panel.count("<tbody>") == 2 and ">Highest</th>" in panel
        assert ">100%</td>" in panel and ">0%</td>" in panel  # fast and slow thirds observed


def test_a_shadow_buy_waits_for_verified_six_hour_coverage(tmp_path):
    with closing(db.connect(tmp_path / "lagging.db")) as c:
        db.migrate(c)
        events, later = scored_buys(c, 1)
        ge_events.save(c, ev.batch(events, read_at=(ev.T0 // 1000 + 60) * 1000), later)
        panel = shadow_scores.panel(c, later)
        assert (panel["a8"]["scored"], panel["a8"]["known"]) == (1, 0)


def test_relink_keeps_both_scores_with_their_original_recommendation(tmp_path):
    with closing(db.connect(tmp_path / "relink.db")) as conn:
        db.migrate(conn)
        placed = ev.T0 // 1000
        ev.recommend(conn, 1, placed - 120, bid=972)
        ev.recommend(conn, 2, placed - 3600, bid=500)
        with conn:
            conn.execute(
                "UPDATE screener_recommendations SET shadow_a8=42, "
                "shadow_a8_version='initial' WHERE rec_id=1"
            )
        ge_events.save(conn, ev.batch(ev.partial_buy_cancelled()), ev.NOW)
        ev.recommend(conn, 3, placed - 60, bid=976)
        with conn:
            conn.execute(
                "UPDATE screener_recommendations SET shadow_a8=808, "
                "shadow_a8_version='other', shadow_fill5=0.75, "
                "shadow_fill5_version='other' WHERE rec_id=3"
            )
        ge_events.link_buys(conn, ev.NOW + 60, relink=True)
        assert tuple(
            conn.execute(f"SELECT rec_id, {SHADOW} FROM event_offer_links").fetchone()
        ) == (
            1,
            42,
            "initial",
            None,
            None,
        )
