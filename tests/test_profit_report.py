"""The Profit page end to end on a small synthetic GE Bridge event log: bridge_views.profit_report,
its agreement with the cockpit strip, and the /pnl and /pnl/ledger pages."""

from contextlib import closing

import pytest
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import bridge_views, db, ge_events
from ge_advisor.config import Config
from ge_advisor.web.app import create_app

T = 1_794_906_000  # 2026-11-17T09:00Z (11:00 in Tallinn)
BASE = T - 86_400  # the log starts the day before
TODAY = BASE + 86_400 - 3_000  # 08:10Z, after a night logged out
LAST = TODAY + 500
NOW = T + 600
ITEM, OTHER = 4151, 11840
STAM4, STAM3, STAM1 = 12625, 12627, 12631
TZ = "Europe/Tallinn"


def offer(kind, t, slot, side, item, price, total, done=0, spent=0, **extra):
    state = "BUYING" if side == "buy" else "SELLING"
    if kind == "completed":
        state = "BOUGHT" if side == "buy" else "SOLD"
    return {
        "t": t * 1000,
        "type": kind,
        "slot": slot,
        "itemId": item,
        "side": side,
        "state": state,
        "price": price,
        "total": total,
        "done": done,
        "spent": spent,
        **extra,
    }


def trade(t, slot, side, item, price, qty, gp, *, clear=True):
    """Placed, filled at once for `gp` and (unless clear=False) completed and cleared."""
    events = [
        offer("placed", t, slot, side, item, price, qty),
        offer("fill", t + 10, slot, side, item, price, qty, qty, gp, qty=qty, gp=gp),
        offer("completed", t + 10, slot, side, item, price, qty, qty, gp),
    ]
    if clear:
        events.append(offer("cleared", t + 20, slot, side, item, price, qty, qty, gp))
    return events


def log() -> list[dict]:
    return [
        {"t": BASE * 1000, "type": "start"},
        # Open when the log starts: 20 of 100 bought for 19,800 (an opening lot).
        offer("baseline", BASE + 1, 0, "buy", ITEM, 1_000, 100, 20, 19_800),
        *trade(BASE + 60, 1, "buy", ITEM, 990, 50, 49_000),
        # Sells the 20 opening units, then 40 of the 50 bought at 980 each.
        *trade(BASE + 100, 2, "sell", ITEM, 1_100, 60, 66_000),
        {"t": (BASE + 1_800) * 1000, "type": "logout"},
        {"t": (TODAY - 600) * 1000, "type": "login"},
        *trade(TODAY, 2, "sell", ITEM, 1_050, 10, 10_500),  # the last 10 bought at 980
        *trade(TODAY + 30, 4, "sell", OTHER, 2_000, 3, 6_000),  # no known buy
        *trade(TODAY + 100, 3, "buy", STAM4, 1_000, 10, 10_000),
        {
            "t": (TODAY + 300) * 1000,
            "type": "decant",
            "doses": 40,
            "from": [{"id": STAM4 + 1, "quantity": 10}],
            "to": [{"id": STAM3 + 1, "quantity": 13}, {"id": STAM1 + 1, "quantity": 1}],
        },
        # Placed from the page's recommendation; bought, not collected yet.
        *trade(TODAY + 400, 5, "buy", ITEM, 1_000, 30, 30_000, clear=False),
        {"t": LAST * 1000, "type": "logout"},
        {"t": LAST * 1000 + 1, "type": "login"},
    ]


@pytest.fixture
def cfg(tmp_path):
    return seed_profit_db(tmp_path)


def seed_profit_db(tmp_path):
    cfg = Config(db_path=tmp_path / "profit.db")
    with closing(seed_connection(cfg)) as conn:
        db.migrate(conn)
        db.upsert_items(
            conn,
            [
                (ITEM, "Abyssal whip", True, 70, None, None, None),
                (OTHER, "Dragon boots", True, 70, None, None, None),
                (STAM4, "Stamina potion(4)", True, 2000, None, None, None),
                (STAM3, "Stamina potion(3)", True, 2000, None, None, None),
                (STAM1, "Stamina potion(1)", True, 2000, None, None, None),
            ],
            BASE,
        )
        for ts in range(BASE - 600, NOW - 299, 300):
            # No price for the (1) dose at all.
            rows = [(ITEM, 1_060.0, 5, 1_010.9, 5), (STAM3, 760.0, 5, 700.0, 5)]
            db.upsert_buckets(conn, "5m", ts, rows)
        with conn:
            conn.execute(
                "INSERT INTO screener_recommendations (rec_id, fingerprint, mode, item_id, "
                "rec_buy_price, rec_sell_price, rec_qty, liquidity_tier, created_ts, "
                "last_seen_ts, assumed_capture_rate, expected_sold_qty) VALUES "
                "(1, 'a', 'flip_now', ?, 1000, 1100, 30, 2, ?, ?, 0.05, 20.0), "
                "(2, 'b', 'flip_now', ?, 500, 600, 9, 2, ?, ?, 0.05, 1.0)",
                (ITEM, TODAY + 300, TODAY + 300, OTHER, BASE - 3_600, BASE - 3_600),
            )
            conn.execute(
                "INSERT INTO recommendation_exposures (rec_id, shown_ts, forecast_json) VALUES "
                "(1, ?, json_object('recorded_at_ms', ?, 'expected_sold_qty', 20.0)), "
                "(2, ?, json_object('recorded_at_ms', ?, 'expected_sold_qty', 1.0))",
                (TODAY + 300, (TODAY + 300) * 1000, BASE - 3_600, (BASE - 3_600) * 1000),
            )
        events = log()
        payload = {
            "from": 0,
            "to": 100 * len(events),
            "anchor": "ab" * 32,
            "eof": True,
            "read_at": LAST * 1000 + 1,
            "skipped": 0,
            "events": events,
        }
        assert ge_events.save(conn, payload, NOW)["inserted"] == len(events)
    return cfg


def report(cfg):
    with closing(db.account_connection(cfg)) as conn:
        return bridge_views.profit_report(conn, now=NOW, tz=TZ, ge=None)


def test_results_per_window(cfg):
    r = report(cfg)
    period, today = r["period"], r["today"]
    assert period["start_ts"] == BASE
    # Yesterday: 20 opening units 22,000 - 440 tax - 19,800 = 1,760 and 40 at 44,000 - 880 -
    # 39,200 = 3,920. Today: 10,500 - 210 - 9,800 = 490.
    assert (period["realised_gp"], period["units"]) == (1_760 + 3_920 + 490, 70)
    assert (today["realised_gp"], today["units"]) == (490, 10)
    # Logged in 30 min yesterday and from 08:00Z to the last event today (the login a
    # millisecond after the final logout adds nothing).
    assert period["logged_in_s"] == 1_800 + 1_100 and today["logged_in_s"] == 1_100
    assert period["gp_per_hour"] == round(6_170 * 3600 / 2_900)
    # Slots: the opening buy offer never left its slot (to the log end), the open bought
    # offer 100 s, five others 20 s each.
    assert period["slot_s"] == (LAST - (BASE + 1)) + 100 + 5 * 20
    assert today["slot_s"] == (LAST - (T - 11 * 3_600)) + 100 + 3 * 20
    # Round trips are buy offers: the opening offer and the 990 buy (sold over two days).
    assert period["trips"] | {"profit_factor": None} == {
        "count": 2,
        "wins": 2,
        "hit_rate": 1.0,
        "avg_win_gp": (1_760 + 4_410) // 2,
        "avg_loss_gp": None,
        "profit_factor": None,
    }
    assert today["trips"]["count"] == 1
    assert today["liquidations"] == {"units": 3, "net_proceeds_gp": 6_000 - 120, "unknown_units": 0}
    assert period["drawdown_gp"] == 0


def test_the_cockpit_strip_shows_the_same_realised_today(cfg):
    with closing(db.account_connection(cfg)) as conn:
        strip = bridge_views.flip_profit(conn, now=NOW, tz=TZ)["today"]
    today = report(cfg)["today"]
    assert (strip["profit_gp"], strip["round_trips"]) == (
        today["realised_gp"],
        today["trips"]["count"],
    )


def test_unsold_stock_and_the_marked_curve_agree(cfg):
    r = report(cfg)
    u = r["unsold"]
    # 30 whips at 1,000 each, 13 (3)-dose potions carrying 9,750 of the decanted cost, and one
    # (1)-dose at 250. Marks floor 1,010.9 to 1,010. The (1) never traded, but its doses decant
    # freely into (3)s, which trade on both sides: it is worth a third of a (3) after tax.
    assert (u["units"], u["cost_gp"], u["priced_cost_gp"], u["unpriced_items"]) == (
        44,
        40_000,
        40_000,
        0,
    )
    assert u["at_bid_gp"] == 30 * (1_010 - 20) + 13 * (700 - 14) + (700 - 14) // 3
    assert u["at_ask_gp"] == 30 * (1_059 - 21) + 13 * (759 - 15)
    # The opening lot was worth its cost at the start (20 x 990 = 19,800), so the marked
    # profit is realised plus today's unsold value less its cost.
    curve = r["curve"]
    assert curve["realised"][-1] == r["period"]["realised_gp"]
    assert curve["marked"][-1] == r["period"]["marked_gp"]
    assert r["period"]["marked_gp"] == 6_170 + u["at_bid_gp"] - u["priced_cost_gp"]
    assert curve["ts"][0] == BASE and curve["ts"][-1] == NOW
    assert all(b - a <= 300 for a, b in zip(curve["ts"], curve["ts"][1:], strict=False))
    assert max(curve["unpriced"]) == 0  # the (1)-dose is priced through the (3)


def test_ge_bought_bonds_keep_cost_and_quantity_without_claiming_exit_profits(cfg):
    before = report(cfg)
    bond = 13190
    with closing(seed_connection(cfg)) as conn:
        db.upsert_items(conn, [(bond, "Old school bond", False, 100, None, None, None)], BASE)
        for ts in range(LAST // 300 * 300, NOW, 300):
            db.upsert_buckets(conn, "5m", ts, [(bond, 10_541_265, 4, 10_390_653, 2)])
        offset = ge_events.cursor(conn)["offset"]
        events = trade(LAST + 60, 7, "buy", bond, 10_101_000, 2, 20_202_000)
        saved = ge_events.save(
            conn,
            {
                "from": offset,
                "to": offset + 500,
                "anchor": "bc" * 32,
                "eof": True,
                "read_at": NOW * 1000,
                "skipped": 0,
                "events": events,
            },
            NOW,
        )
        assert saved["inserted"] == len(events)

    after = report(cfg)
    bond_row = next(row for row in after["items"] if row["item_id"] == bond)
    assert (bond_row["held"], bond_row["units"]) == (2, 0)
    old, stock = before["unsold"], after["unsold"]
    assert (stock["units"], stock["cost_gp"]) == (old["units"] + 2, old["cost_gp"] + 20_202_000)
    assert stock["unpriced_items"] == old["unpriced_items"] + 1
    for key in ("at_bid_gp", "priced_cost_gp", "at_ask_gp", "priced_ask_cost_gp"):
        assert stock[key] == old[key]
    for key in ("realised", "marked"):
        assert after["curve"][key] == before["curve"][key]
    assert after["curve"]["unpriced"][-1] == before["curve"]["unpriced"][-1] + 1
    group = next(row for row in after["picks"] if row["status"] == "none")
    assert group["held_unpriced"] == 1
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        page = client.get("/pnl")
        assert page.status_code == 200
        assert "2 GE-bought bonds held at recorded purchase cost" in page.text
        assert "conversion fee for resale is unknown" in page.text


def test_only_freely_reversible_families_are_marked_per_dose(cfg):
    grimy_ranarr, ranarr = 207, 257  # cleaning is one-way: each herb form keeps its own mark
    with closing(db.account_connection(cfg)) as conn:
        families, marks, two_sided = bridge_views._family_marks(
            conn, BASE, NOW, {STAM3, grimy_ranarr}
        )
    assert set(families) == {STAM4, STAM3, 12629, STAM1}
    assert families[STAM3] == {STAM4: 4, STAM3: 3, 12629: 2, STAM1: 1}
    assert grimy_ranarr not in families and ranarr not in families
    # The (3)'s fixture prints are two-sided; the other doses never traded.
    assert marks[STAM3] and two_sided[STAM3] and not marks[STAM4] and not two_sided[STAM1]


def test_app_picks_own_picks_and_plan_against_outcome(cfg):
    r = report(cfg)
    app, own = r["picks"]
    assert (app["status"], app["buys"], app["round_trips"], app["slot_s"]) == ("app", 1, 0, 100)
    assert (app["held_gp"], app["held_unpriced"]) == (30 * 990 - 30_000, 0)
    assert (own["status"], own["buys"], own["round_trips"]) == ("none", 2, 1)
    assert (own["capital_gp"], own["realised_gp"]) == (49_000, 4_410)
    # Every placed buy is in a group; the opening offer's 1,760 is the rest of the realised.
    assert app["realised_gp"] + own["realised_gp"] + 1_760 == r["period"]["realised_gp"]
    # The potion buy's stock: 13 (3)s and a (1) valued per dose at the (3), less their cost.
    assert (own["held_gp"], own["held_unpriced"]) == (13 * 686 + 686 // 3 - 10_000, 0)
    plan = r["plan"]
    (day,) = plan["days"]
    quoted = 1_100 - 22 - 1_000
    assert (day["day"], day["buys"], day["shown_gp"]) == ("2026-11-17", 1, 20 * quoted)
    assert (day["fill_gap_gp"], day["price_gap_gp"], day["realised_gp"]) == (-20 * quoted, 0, 0)
    assert day["held_gp"] == -300 and plan["unforecast"] == 0


def test_legacy_link_survives_refold_and_profit_identifies_its_projection(cfg):
    with closing(db.account_connection(cfg)) as conn, conn:
        conn.execute("UPDATE recommendation_exposures SET forecast_json=NULL")
        conn.execute("UPDATE event_offer_links SET forecast_json=NULL")
        conn.commit()
        query = (
            "SELECT rec_id, shown_ts, expected_sold_qty, shown_json FROM event_offer_links "
            "WHERE status='app'"
        )
        before = tuple(conn.execute(query).fetchone())
        ge_events.rebuild(conn)
        ge_events.link_buys(conn, NOW, relink=True)
        assert tuple(conn.execute(query).fetchone()) == before
    r = report(cfg)
    assert r["plan"]["legacy_by_day"] == {"2026-11-17": 1}
    assert (r["plan"]["days"][0]["shown_gp"], r["period"]["realised_gp"]) == (1560, 6170)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        html = client.get("/pnl").text
        assert (
            "1 legacy" in html
            and "exact forecast served before each of those buys is unknown" in html
        )


def test_items_and_round_trips(cfg):
    r = report(cfg)
    whip, *rest = r["items"]
    assert (whip["name"], whip["profit_gp"], whip["units"], whip["round_trips"]) == (
        "Abyssal whip",
        6_170,
        70,
        2,
    )
    assert whip["held"] == 30
    # Bought in the window and not sold: listed with what is still held.
    assert {(row["name"], row["held"]) for row in rest} == {
        ("Stamina potion(3)", 13),
        ("Stamina potion(1)", 1),
    }
    newest, oldest = r["trips"]
    assert (newest["qty"], newest["buy_price"], newest["sell_price"]) == (50, 980, 1_090)
    assert newest["profit_gp"] == 4_410 and newest["last_sold_ts"] == TODAY + 10
    assert (oldest["qty"], oldest["buy_price"], oldest["profit_gp"]) == (20, 990, 1_760)


def test_an_empty_event_ledger_renders(tmp_path):
    cfg = Config(db_path=tmp_path / "empty.db")
    db.initialize_storage(cfg)
    with closing(db.account_connection(cfg)) as conn:
        assert bridge_views.profit_report(conn, now=NOW, tz=TZ, ge=None) == {
            "empty": True,
            "events": False,
        }
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        page = client.get("/pnl")
        assert page.status_code == 200
        assert "Profit appears after GE Bridge sends your first trades" in page.text
        assert 'href="/connect">Check your connection</a>' in page.text


def test_the_profit_page_shows_event_log_figures_and_no_manual_ledger_figures(cfg):
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        page = client.get("/pnl").text
        assert "Since 16 Nov 11:00" in page and "+6.2K" in page and '"realised":' in page
        for old in ("Recorded trading performance", "Total trading money", "100,000,000"):
            assert old not in page
        assert client.get("/pnl?page=0").status_code == 422
        assert client.get("/pnl?page=9").status_code == 200  # past the end: the last page


def test_profit_is_ready_at_startup_with_an_old_ledger_and_no_collector(cfg):
    with closing(db.account_connection(cfg)) as conn, conn:
        conn.execute("UPDATE event_ledger_state SET version = ?", (ge_events.VERSION - 1,))
        conn.execute("DELETE FROM event_trips")
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        page = client.get("/pnl")
        assert page.status_code == 200
        assert 'title="6,170 gp"' in page.text


def test_profit_explains_a_sold_decant_with_partly_known_cost(cfg):
    # The fixture holds one known-cost single dose. Three more came from outside the log.
    at = LAST + 60
    events = [
        {
            "t": at * 1000,
            "type": "decant",
            "doses": 4,
            "from": [{"id": STAM1 + 1, "quantity": 4}],
            "to": [{"id": STAM4 + 1, "quantity": 1}],
        },
        *trade(at + 10, 0, "sell", STAM4, 1_200, 1, 1_200),
    ]
    with closing(db.account_connection(cfg)) as conn:
        offset = ge_events.cursor(conn)["offset"]
        ge_events.save(
            conn,
            {
                "from": offset,
                "to": offset + 500,
                "anchor": "bc" * 32,
                "eof": True,
                "read_at": NOW * 1000,
                "skipped": 0,
                "events": events,
            },
            NOW,
        )
    period = report(cfg)["period"]
    assert (period["unpriced_units"], period["realised_gp"]) == (1, 6_170)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        page = client.get("/pnl").text
        assert "decanted potions with only some dose costs known" in page
