"""The "Unusually good clicking" section (R27): the reference data, the hourly scan over stored
buckets, the section only while something is unusual and the owner is logged in on fresh prices,
and the "never show" control."""

import html
import re
from contextlib import closing
from dataclasses import replace

import test_web_trade_log as web
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import conversion_alerts, db, ge_bridge, reference_data, screener, settings
from ge_advisor.config import Config
from ge_advisor.engine import conversions as cv
from ge_advisor.engine.conversions import HOUR, Conversion, Leg
from ge_advisor.engine.tax import net_proceeds
from ge_advisor.web.app import create_app

NOW = 1_795_000_000 // HOUR * HOUR + 125  # 2 min after the hour; the newest closed hour is T0 - 1 h
T0 = NOW // HOUR * HOUR
IN, OUT, RUNE = 501, 502, 503
TEST = Conversion(
    key="test:make",
    name="Make the output",
    action="Make",
    legs="XP",
    inputs=(Leg(IN, "Input", 1),),
    consumables=(Leg(RUNE, "Rune", 1),),
    outputs=(Leg(OUT, "Output", 1),),
    byproducts=(),
    coins_out=0,
    actions_per_hour=1000,
    requirements="Magic 7, water staff",
    source="https://oldschool.runescape.wiki/w/Test",
)


def test_reference_data_is_well_formed():
    convs = reference_data.load_conversions()
    assert len({c.key for c in convs}) == len(convs) >= 50
    for c in convs:
        assert c.legs[0] in "PX" and c.legs[1] in "PX" and c.actions_per_hour > 0
        assert c.inputs and all(leg.qty > 0 for leg in c.inputs + c.consumables + c.outputs)
        assert c.requirements and c.source.startswith("https://oldschool.runescape.wiki/w/")
        if c.key.startswith("alch:"):
            assert c.outputs == () and c.coins_out > 0 and c.actions_per_hour == 1200
            assert [leg.item_id for leg in c.consumables] == [561]  # a nature rune a cast
        else:
            assert c.outputs and c.coins_out == 0


def test_hidden_conversions_round_trip_through_settings(tmp_path):
    cfg = web.make_cfg(tmp_path / "hidden.db", items=False)
    with closing(seed_connection(cfg)) as conn:
        assert settings.hidden_conversions(conn) == frozenset()
        settings.set_conversion_hidden(conn, "a", True)
        settings.set_conversion_hidden(conn, "b", True)
        settings.set_conversion_hidden(conn, "a", False)
        assert settings.hidden_conversions(conn) == {"b"}
        settings.set_conversion_hidden(conn, "b", False)
        assert conn.execute("SELECT count(*) FROM settings").fetchone()[0] == 0
        conn.execute("INSERT INTO settings VALUES ('conversions.hidden', 'not json')")
        conn.commit()
        assert settings.hidden_conversions(conn) == frozenset()


def seed(conn, spike_hours=(1, 2), hours=360):
    """Hourly buckets of TEST's legs: steady margins near 420 gp, with the output's instant-buy
    price at 1,900 in the closed hours `spike_hours` back from T0."""
    db.upsert_items(
        conn,
        [
            (IN, "Input", True, 20_000, None, None, 1),
            (OUT, "Output", True, 20_000, None, None, 1),
            (RUNE, "Rune", False, 50_000, None, None, 1),
        ],  # fmt: skip
        updated_at=T0,
    )
    for k in range(1, hours + 1):
        ts = T0 - k * HOUR
        high = 1900.0 if k in spike_hours else 1500.0 + 2 * (k % 7)
        rows = [
            (IN, 1000.0 + k % 5, 10_000, 990.0, 10_000),
            (OUT, high, 10_000, 1480.0, 10_000),
            (RUNE, 50.0, 100_000, 49.0, 100_000),
        ]
        db.upsert_buckets(conn, "1h", ts, rows, fetched_at=ts + HOUR + 60)


def test_scan_reads_stored_buckets_and_sizes_rows_to_coins_and_limits(tmp_path, monkeypatch):
    cfg = web.make_cfg(tmp_path / "scan.db", items=False)
    monkeypatch.setattr(reference_data, "load_conversions", lambda: (TEST,))
    monkeypatch.setattr(conversion_alerts, "_hour", None)
    monkeypatch.setattr(screener, "load_limit_used", lambda conn, now: {IN: 19_000})
    with closing(seed_connection(cfg)) as conn:
        seed(conn)
        scan = conversion_alerts.hour_scan(conn, NOW, cfg)
        assert scan.newest == T0 - HOUR and cv.unusual(*scan.readings[TEST.key], 40_000_000)
        rows = conversion_alerts.rows(conn, NOW, cfg, 40_000_000, 5_000_000, frozenset())
        assert conversion_alerts.rows(conn, NOW, cfg, 40_000_000, 0, frozenset()) == []
        hidden = conversion_alerts.rows(conn, NOW, cfg, 40_000_000, 5_000_000, {TEST.key})
        poor = conversion_alerts.rows(conn, NOW, cfg, 400_000_000, 5_000_000, frozenset())
    assert hidden == [] and poor == []  # 3% of 400M is out of reach
    (r,) = rows
    # Newest hour (T0 - 1 h): output at 1,900 -> ask 1,899; input crossed at its average rounded up.
    buy = 1000 + 1 % 5
    margin = net_proceeds(1899) - buy - 50
    assert r["sells"][0][1] == 1899 and r["buys"][0][1] == buy and r["per_action"] == margin
    assert r["per_hour"] == margin * 1000
    assert 410 <= r["normal_action"] <= 435 and r["normal_hour"] == r["normal_action"] * 1000
    # 1,000 left of the input's 20,000 limit binds before the 5M coins.
    assert r["actions"] == 1000 and r["bound"] == "buy limit" and r["buys"][0][2] == 1000
    assert r["profit"] == margin * 1000 and r["requirements"] == "Magic 7, water staff"


def test_scan_needs_both_spike_hours_and_a_recent_closed_hour(tmp_path, monkeypatch):
    cfg = web.make_cfg(tmp_path / "first" / "scan.db", items=False)
    monkeypatch.setattr(reference_data, "load_conversions", lambda: (TEST,))
    monkeypatch.setattr(screener, "load_limit_used", lambda conn, now: {})
    monkeypatch.setattr(conversion_alerts, "_hour", None)
    with closing(seed_connection(cfg)) as conn:
        seed(conn, spike_hours=(1,))
        assert conversion_alerts.rows(conn, NOW, cfg, 40_000_000, 10**9, frozenset()) == []
    monkeypatch.setattr(conversion_alerts, "_hour", None)
    cfg = web.make_cfg(tmp_path / "second" / "scan.db", items=False)
    with closing(seed_connection(cfg)) as conn:
        seed(conn)
        assert len(conversion_alerts.rows(conn, NOW, cfg, 40_000_000, 10**9, frozenset())) == 1
        # Early in the next hour, before its bucket is fetched: the same scan, from the cache.
        scan = conversion_alerts.hour_scan(conn, NOW, cfg)
        assert conversion_alerts.hour_scan(conn, NOW + HOUR, cfg) is scan
        # Three hours on with nothing fetched since: the hourly feed is behind, nothing shows.
        late = conversion_alerts.rows(conn, NOW + 3 * HOUR, cfg, 40_000_000, 10**9, frozenset())
        assert late == []


ROW = {
    "key": "wiki:Ring of recoil:555+564+1637->2550",
    "name": "Ring of recoil",
    "action": "Cast Lvl-1 Enchant on sapphire rings",
    "requirements": "Magic 7, water staff",
    "source": "https://oldschool.runescape.wiki/w/Lvl-1_Enchant",
    "buys": [(Leg(1637, "Sapphire ring", 1), 1210, 2500), (Leg(564, "Cosmic rune", 1), 100, 2500)],
    "sells": [(Leg(2550, "Ring of recoil", 1), 1890)],
    "coins_out": 0,
    "per_action": 470,
    "normal_action": 310,
    "per_hour": 672_100,
    "normal_hour": 443_300,
    "actions": 2500,
    "bound": "buy limit",
    "profit": 1_200_000,
    "ts": T0 - HOUR,
}


def client_for(tmp_path, monkeypatch, *, rows, logged_in=True, fresh_market=True):
    cfg = web.make_cfg(tmp_path / "page.db")
    calls = []

    def fake_rows(conn, now, cfg, bankroll, coins, hidden):
        calls.append((bankroll, coins, hidden))
        return [r for r in rows if r["key"] not in hidden]

    monkeypatch.setattr(conversion_alerts, "rows", fake_rows)
    monkeypatch.setattr(
        screener, "run_screen", lambda *a, **kw: ([], web.meta() | {"plan_slots": 8})
    )
    monkeypatch.setattr(screener, "dip_rows", lambda *a, **kw: [])
    recent = (NOW - 300,) if fresh_market else (NOW - 3 * HOUR,)
    monkeypatch.setattr(screener, "recent_bucket_ts", lambda *a, **kw: (recent, []))
    with closing(seed_connection(cfg)) as conn:
        ge_bridge.save(conn, web.bridge_snapshot(NOW - 30, logged_in=logged_in), NOW - 30)
    return TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(NOW))), calls, cfg


def section(page: str) -> str | None:
    match = re.search(r'<section class="panel" id="conversions".*?</section>', page, re.S)
    return match and match.group(0)


def test_the_section_shows_only_while_something_is_unusual(tmp_path, monkeypatch):
    client, calls, _ = client_for(tmp_path, monkeypatch, rows=[ROW])
    with client:
        page = client.get("/flip").text
        alone = client.get("/flip/section/buy").text
    s = section(page)
    assert s is not None and section(alone) == s  # the in-place refresh renders the same block
    assert "Ring of recoil: 672K per clicking hour, normally 443K" in s
    assert web.copied(s) == {"Buy": 100, "Qty": 2500, "Sell": 1890}
    assert "Magic 7, water staff" in s and "Cosmic rune" in s and "+1.20M" in s
    assert 'action="/flip/conversions/hide"' in s and f'value="{html.escape(ROW["key"])}"' in s
    # Sized to the session's carried coins (1M in the snapshot) and its bankroll.
    assert calls[0] == (1_000_000, 1_000_000, frozenset())
    assert page.index('id="buy"') < page.index('id="conversions"')


def test_nothing_at_all_when_nothing_is_unusual_logged_out_or_on_stale_prices(
    tmp_path, monkeypatch
):
    for name, kw in (
        ("none", dict(rows=[])),
        ("out", dict(rows=[ROW], logged_in=False)),
        ("stale", dict(rows=[ROW], fresh_market=False)),
    ):
        client, calls, _ = client_for(tmp_path / name, monkeypatch, **kw)
        with client:
            page = client.get("/flip").text
            alone = client.get("/flip/section/buy").text
        assert "conversions" not in page and "Unusually good" not in page, name
        assert section(alone) is None and "Ring of recoil" not in alone, name
        assert (calls == []) == (name != "none"), name  # logged out or stale: no scan at all


def test_hide_and_restore_from_buy_now(tmp_path, monkeypatch):
    client, calls, cfg = client_for(tmp_path, monkeypatch, rows=[ROW])
    with client:
        assert client.post("/flip/conversions/hide", data={"key": "nope"}).status_code == 404
        cross = client.post(
            "/flip/conversions/hide", data={"key": ROW["key"]}, headers={"Origin": "http://evil"}
        )
        assert cross.status_code == 403
        done = client.post(
            "/flip/conversions/hide", data={"key": ROW["key"]}, follow_redirects=False
        )
        assert done.status_code == 303 and done.headers["location"] == "/flip#buy"
        listed = client.get("/flip/section/buy").text
        assert section(listed) is None and "Hidden conversions" in listed
        assert "Ring of recoil" in listed and "Show again" in listed
        back = client.post(
            "/flip/conversions/show", data={"key": ROW["key"]}, headers={"HX-Request": "true"}
        )
        assert back.status_code == 204 and back.headers["HX-Trigger"] == "conversion-changed"
        assert section(client.get("/flip").text) is not None
        assert "Hidden conversions" not in client.get("/flip/section/buy").text
    with closing(db.account_connection(cfg)) as conn:
        assert settings.hidden_conversions(conn) == frozenset()


def test_ingest_warms_the_scan(tmp_path, monkeypatch):
    cfg = Config(db_path=tmp_path / "warm.db")
    db.initialize_storage(cfg)
    seen = []
    monkeypatch.setattr(conversion_alerts, "hour_scan", lambda conn, now, cfg: seen.append(now))
    conversion_alerts.warm(cfg, NOW)
    assert seen == [NOW]


def test_unknown_consumable_limit_withholds_the_batch(tmp_path, monkeypatch):
    cfg = web.make_cfg(tmp_path / "unknown.db", items=False)
    monkeypatch.setattr(reference_data, "load_conversions", lambda: (TEST,))
    with closing(seed_connection(cfg)) as conn, conn:
        seed(conn)
        conn.execute("UPDATE items SET buy_limit = NULL WHERE item_id = ?", (RUNE,))
        assert conversion_alerts.rows(conn, NOW, cfg, 40_000_000, 5_000_000, frozenset()) == []


def test_first_request_can_use_the_scan_warmed_by_startup(tmp_path, monkeypatch):
    cfg = web.make_cfg(tmp_path / "startup.db", items=False)
    monkeypatch.setattr(reference_data, "load_conversions", lambda: (TEST,))
    with closing(seed_connection(cfg)) as conn:
        seed(conn)
    monkeypatch.setattr(conversion_alerts, "_hour", None)
    with TestClient(create_app(cfg, run_ingest=False, clock=web.Clock(NOW))):

        def unexpected_read(*args):
            raise AssertionError("the first request read hourly history again")

        monkeypatch.setattr(screener, "load_baseline", unexpected_read)
        with closing(db.account_connection(cfg)) as conn:
            assert conversion_alerts.rows(conn, NOW, cfg, 40_000_000, 5_000_000, frozenset())


def test_new_alert_appears_and_clears_on_an_already_open_page(tmp_path, monkeypatch):
    rows = []
    client, _, _ = client_for(tmp_path, monkeypatch, rows=rows)
    with client:
        page = client.get("/flip").text
        assert section(page) is None and 'data-section="buy"' in page
        rows.append(ROW)
        assert section(client.get("/flip/section/buy").text) is not None
        rows.clear()
        assert section(client.get("/flip/section/buy").text) is None


def test_market_scan_can_be_shared_while_hidden_preferences_are_private(tmp_path, monkeypatch):
    cfg = web.make_cfg(tmp_path / "first" / "market.db", items=False)
    monkeypatch.setattr(reference_data, "load_conversions", lambda: (TEST,))
    with closing(seed_connection(cfg)) as conn:
        seed(conn)
    db.initialize_storage(cfg)
    independent = Config(db_path=tmp_path / "second" / "market.db")
    db.initialize_storage(independent)
    second = replace(cfg, accounts_dir=db.account_path(independent).parent)
    with (
        closing(db.account_connection(cfg)) as first_conn,
        closing(db.account_connection(second)) as second_conn,
    ):
        first_scan = conversion_alerts.hour_scan(first_conn, NOW, cfg)
        assert conversion_alerts.hour_scan(second_conn, NOW, second) is first_scan
        settings.set_conversion_hidden(first_conn, TEST.key, True)
        assert settings.hidden_conversions(second_conn) == frozenset()
        assert settings.hidden_conversions(first_conn) == {TEST.key}
