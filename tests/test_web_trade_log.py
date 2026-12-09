"""Trade-log pages and their htmx endpoints, against a real SQLite file with ingest off.

Writes are posted the way htmx posts them, with the HX-Request header and no CSRF token. Most tests
replace the screen with a fake.
"""

import json
import re
from contextlib import closing
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import bank_snapshot, db, ge_bridge, holding_watch, screener
from ge_advisor.config import Config
from ge_advisor.engine.model import Candidate, Params
from ge_advisor.engine.tax import break_even_ask
from ge_advisor.web import trade_log
from ge_advisor.web.app import create_app

H0 = 1794906000  # 2026-11-17T09:00Z
T = H0 + 3 * 3600  # 12:00Z
NOW = T + 13  # 11:55 is the newest closed 5m bucket
M5 = 300
WHIP, BOND, TBOW, DAGGER = 4151, 13190, 20997, 1205  # BOND is tax-exempt
HX = {"HX-Request": "true"}
NAV = ["/flip", "/pnl", "/market", "/positions", "/calibration", "/quality"]


class Clock:
    def __init__(self, now: int):
        self.now = now

    def __call__(self) -> int:
        return self.now


def make_cfg(path, *, items=True) -> Config:
    cfg = Config(db_path=path)
    db.initialize_storage(cfg)
    with closing(db.market_connection(cfg)) as conn:
        db.migrate(conn)
        if items:
            db.upsert_items(
                conn,
                [
                    (WHIP, "Abyssal whip", True, 70, None, None, 120_001),
                    (BOND, "Old school bond", False, 100, None, None, 1),
                    (TBOW, "Twisted bow", True, 8, None, None, 1),
                ],
                updated_at=H0,
            )
    return cfg


@pytest.fixture
def cfg(tmp_path):
    return make_cfg(tmp_path / "ge.db")


@pytest.fixture
def clock():
    return Clock(NOW)


@pytest.fixture
def conn(cfg):
    c = seed_connection(cfg)
    yield c
    c.close()


@pytest.fixture
def client(cfg, clock):
    with TestClient(create_app(cfg, run_ingest=False, clock=clock)) as c:
        yield c


@pytest.fixture(autouse=True)
def _empty_screen_cache(monkeypatch):
    monkeypatch.setattr(screener, "_cached", None)


def cand(item_id=WHIP, name="Abyssal whip", *, bid=1_000_000, ask=1_030_000, qty=4, **numbers):
    return Candidate(
        item_id=item_id,
        name=name,
        passed=True,
        reasons=(),
        flags=(),
        bid=bid,
        ask=ask,
        unit_profit=ask - min(ask * 2 // 100, 5_000_000) - bid,
        qty=qty,
        capital_tied=bid * qty,
        ep=12_345.5,
        ep_per_capital=0.003,
        t_roundtrip_h=0.5,
        selected=True,
        numbers={"med_low": 999_999.5, "capture": 0.05, "K": 12} | numbers,
    )


def meta():
    return {
        "recent_ts": (T - M5,),
        "suspect_excluded": [],
        "newest_ts": T - M5,
        "considered": 3,
        "prefiltered": 0,
        "evaluated": 3,
        "passed": 1,
        "failures": {},
        "timings_ms": {"total": 5},
        "cached": False,
    }


@pytest.fixture
def screen(monkeypatch):
    """Sets what run_screen returns; records the contexts it was called with."""
    state = {"result": ([], meta()), "ctx": []}

    def run_screen(conn, now, cfg, params, ctx):
        state["ctx"].append(ctx)
        return state["result"]

    monkeypatch.setattr(screener, "run_screen", run_screen)
    return state


def count(conn, table):
    return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def row(page: str, table: str, item_id: int) -> str | None:
    """A cockpit offer row, <tbody id="{table}-{item_id}"> (plan, idea, vol or night)."""
    match = re.search(rf'<tbody id="{table}-{item_id}"[^>]*>(.*?)</tbody>', page, re.S)
    return match and match.group(1)


def copied(fragment: str) -> dict[str, int]:
    """{label: number} of the copy buttons in a fragment: the values the owner enters in the GE."""
    pairs = re.findall(r'data-copy="(\d+)" data-copy-label="([^"]+)"', fragment)
    return {label: int(value) for value, label in pairs}


def strip(page: str) -> dict[str, str]:
    """The status strip's budget attributes (source, budget, slots)."""
    tag = re.search(r'<section class="strip"[^>]*>', page).group(0)
    return dict(re.findall(r'data-(budget-source|budget|slots)="([^"]*)"', tag))


# --- static files and navigation -------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "content_type"),
    [
        ("/static/htmx.min.js", "javascript"),
        ("/static/uPlot.iife.min.js", "javascript"),
        ("/static/uPlot.min.css", "text/css"),
    ],
)
def test_vendored_static_files_are_served(client, path, content_type):
    resp = client.get(path)
    assert resp.status_code == 200
    assert content_type in resp.headers["content-type"]
    assert len(resp.content) > 1000


def seed_market(conn):
    """A steady two-sided whip: 7 days of 1h and the last 2 h of 5m buckets."""
    for ts in range(T - 2 * 3600, T, M5):
        db.upsert_buckets(conn, "5m", ts, [(WHIP, 1_100.0, 400, 1_000.0, 400)])
        db.record_fetch(conn, "5m", ts, ts + 20, 200, 1500)
    for ts in range(T - 7 * 86400, T, 3600):
        db.upsert_buckets(conn, "1h", ts, [(WHIP, 1_100.0, 4800, 1_000.0, 4800)])
        db.record_fetch(conn, "1h", ts, ts + 40, 200, 3000)
    db.upsert_latest(conn, [(WHIP, 1_100, T - 30, 1_000, T - 20)], fetched_at=T)


@pytest.mark.parametrize("seeded", [False, True], ids=["empty-db", "seeded-db"])
def test_every_nav_page_renders(tmp_path, clock, seeded):
    # The empty case has no items either. The seeded one runs the real screener and engines.
    cfg = make_cfg(tmp_path / "nav.db", items=seeded)
    if seeded:
        with closing(seed_connection(cfg)) as conn:
            seed_market(conn)
    with TestClient(create_app(cfg, run_ingest=False, clock=clock)) as c:
        for path in NAV:
            resp = c.get(path)
            assert resp.status_code == 200, path
            page = resp.text
            assert all(f'href="{href}"' in page for href in NAV), path
            assert f'href="{path}" aria-current="page"' in page, path
            # Scripts only from the app itself: it has to work with no CDN in reach.
            srcs = re.findall(r'<script src="([^"]+)"', page)
            assert all(src.startswith("/static/") for src in srcs), path


# --- Flip now: money -----------------------------------------------------------------------


def test_flip_shows_the_example_budget_without_an_opening_balance(client, screen):
    page = client.get("/flip").text
    assert strip(page)["budget-source"] == "example"


def bridge_snapshot(at, slots=(), *, inventory=None, logged_in=True):
    """A GE Bridge payload; `slots` maps index -> (state, item, price, qty, filled, spent)."""
    rows = [
        dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for i in range(8)
    ]
    for index, (state, item, price, qty, filled, spent) in dict(slots).items():
        rows[index].update(
            state=state,
            item_id=item,
            price=price,
            qty=qty,
            filled=filled,
            spent=spent,
            collected_qty=0,
            collected_gp=0,
        )
    payload = dict(
        saved_at=at,
        logged_in=logged_in,
        bank_seen=at,
        bank_loaded=True,
        inventory_loaded=True,
        ge_loaded=True,
        bank_cash=0,
        inventory_cash=1_000_000,
        slots=rows,
    )
    if inventory is not None:
        payload["inventory"] = [{"item_id": i, "qty": q} for i, q in inventory]
    return payload


def bridge(conn, *steps):
    from ge_advisor import ge_bridge

    for at, slots, *inventory in steps:
        ge_bridge.save(
            conn, bridge_snapshot(at, slots, inventory=inventory[0] if inventory else None), at
        )


def holdings_section(page):
    return page.split('<section id="holdings"', 1)[1].split("</section>", 1)[0]


def test_keep_for_later_survives_quantity_changes_preserves_collection_and_resumes(
    client, conn, cfg, monkeypatch
):
    seed_market(conn)
    bridge(conn, (NOW - 1, {0: ("BOUGHT", WHIP, 1000, 5, 5, 4950)}, [(WHIP, 2)]))

    def snapshot():
        return trade_log.Snapshot(conn, NOW, cfg, Params(), frozenset())

    def held():
        return trade_log.holdings_view(snapshot(), ge_bridge.load(conn, NOW))

    assert held()["rows"][0]["qty"] == 2
    assert (
        client.post(
            f"/holdings/{WHIP}/hold", headers={"Origin": "https://elsewhere.test"}
        ).status_code
        == 403
    )
    assert client.post("/holdings/12345678/hold", headers=HX).status_code == 404
    published = []
    pulse = client.app.state.pulse

    def capture_publish():
        with closing(db.account_connection(cfg)) as reader:
            published.append(holding_watch.watched_ids(reader))

    monkeypatch.setattr(pulse, "holding_preference_changed", capture_publish)
    response = client.post(f"/holdings/{WHIP}/hold", headers=HX)
    assert response.status_code == 204 and response.headers["HX-Trigger"] == "holdings-changed"
    bridge(conn, (NOW, {0: ("BOUGHT", WHIP, 1000, 5, 5, 4950)}, [(WHIP, 3)]))
    assert not held()["rows"] and not held()["leftovers"]
    (plan,) = held()["hold_plans"]
    assert (plan["qty"], plan["location"], plan["review"]) == (3, "inventory", False)
    assert [r["qty"] for r in held()["kept"]] == [3]
    (row,) = trade_log.slot_board(snapshot(), ge_bridge.load(conn, NOW))
    assert (row["action"], row["listing_qty"], row["collect_qty"]) == ("collect", 0, 5)
    assert row["action_price"] is None
    # A legacy tab can still dismiss this quantity. Explicit resume clears both instructions.
    assert client.post(f"/holdings/{WHIP}/dismiss", data={"qty": 3}, headers=HX).status_code == 204
    response = client.post(f"/holdings/{WHIP}/release", follow_redirects=False)
    assert (response.status_code, response.headers["location"]) == (303, "/flip#sell")
    assert held()["rows"][0]["qty"] == 3 and not held()["hold_plans"]
    assert published == [{WHIP}, {WHIP}, set()]


def test_kept_bank_location_requires_recent_evidence_uncontradicted_by_a_sale(conn, cfg):
    seed_market(conn)
    holding_watch.save(conn, WHIP, NOW, cfg)
    bank_snapshot.save(conn, {"saved_at": NOW - 5, "items": [{"item_id": WHIP, "qty": 6}]}, NOW)

    def plan(now):
        snap = trade_log.Snapshot(conn, now, cfg, Params(), frozenset())
        return trade_log.holdings_view(snap, ge_bridge.load(conn, now))["hold_plans"][0]

    assert plan(NOW)["location"] == "bank" and plan(NOW)["qty"] == 6
    assert plan(NOW + 3600)["location"] is None
    bridge(
        conn,
        (NOW - 4, {}, []),
        (NOW - 3, {0: ("SELLING", WHIP, 1099, 6, 0, 0)}, []),
        (NOW - 2, {0: ("SOLD", WHIP, 1099, 6, 6, 6594)}, []),
        (NOW - 1, {}, []),
    )
    assert plan(NOW)["location"] is None and not plan(NOW)["review"]


def test_bridge_buys_with_known_cost_get_break_even_guidance(client, conn, screen):
    seed_market(conn)  # buyers' median 1,100, so the suggested ask is 1,099
    bridge(conn, (NOW - 300, {}), (NOW - 200, {0: ("BOUGHT", WHIP, 1_000, 5, 5, 4_950)}))
    bridge(conn, (NOW - 100, {}, [(WHIP, 5)]))  # collected: carried in the inventory
    section = holdings_section(client.get("/positions").text)
    assert "Abyssal whip" in section and ">990 gp<" in section  # 4,950 / 5
    assert ">1,010 gp<" in section and ">1,099 gp <span" in section  # break-even, ask
    assert "15-min price" in section
    assert "Cost unknown" not in section
    held = row(client.get("/flip").text, "held", WHIP)
    assert '<span class="muted">avg</span> 990' in held and "break-even 1,010" in held
    assert copied(held) == {"Sell price": 1_099, "Qty": 5}
    assert "cost unknown" not in held.lower()


def test_carried_units_without_an_observed_buy_show_only_the_market_price(client, conn, screen):
    seed_market(conn)
    bridge(conn, (NOW - 300, {}), (NOW - 200, {0: ("BOUGHT", WHIP, 1_000, 2, 2, 2_000)}))
    bridge(conn, (NOW - 100, {}, [(WHIP, 5)]))
    held = row(client.get("/flip").text, "held", WHIP)
    assert "some costs unknown" in held and " on 2 " in held  # profit only for the 2 seen bought
    bridge(conn, (NOW - 50, {}, [(TBOW, 1), (WHIP + 1, 3)]))  # a noted whip id is unknown
    assert row(client.get("/flip").text, "held", WHIP) is None  # dropped, not lingering
    section = holdings_section(client.get("/positions").text)
    assert "Abyssal whip" not in section
    assert "1 carried item cannot be priced here" in section


def test_not_selling_hides_an_item_until_its_quantity_changes(client, conn, screen):
    seed_market(conn)
    bridge(conn, (NOW - 100, {}, [(WHIP, 5)]))
    assert row(client.get("/flip").text, "held", WHIP) is not None
    response = client.post(f"/holdings/{WHIP}/dismiss", data={"qty": "5"}, headers=HX)
    assert response.status_code == 204
    assert json.loads(response.headers["HX-Trigger"]) == {
        "holding-dismissed": {"item_id": WHIP, "name": "Abyssal whip"}
    }
    assert row(client.get("/flip").text, "held", WHIP) is None
    # Undo brings it back at once, is harmless twice, and is a page action like the dismissal.
    assert client.post(f"/holdings/{WHIP}/restore").status_code == 403
    assert client.post(f"/holdings/{WHIP}/restore", headers=HX).status_code == 204
    assert row(client.get("/flip").text, "held", WHIP) is not None
    assert client.post(f"/holdings/{WHIP}/restore", headers=HX).status_code == 204
    assert client.post("/holdings/999999999/restore", headers=HX).status_code == 404
    client.post(f"/holdings/{WHIP}/dismiss", data={"qty": "5"}, headers=HX)
    assert row(client.get("/flip").text, "held", WHIP) is None
    bridge(conn, (NOW - 50, {}, [(WHIP, 6)]))
    assert row(client.get("/flip").text, "held", WHIP) is not None
    assert (
        client.post(f"/holdings/{WHIP}/dismiss", data={"qty": "x"}, headers=HX).status_code == 422
    )
    assert client.post(f"/holdings/{WHIP}/dismiss", data={"qty": "5"}).status_code == 403


def test_a_live_bridge_shows_one_call_per_slot(client, conn, screen):
    seed_market(conn)
    bridge(
        conn,
        (NOW - 300, {}),
        (NOW - 100, {0: ("BOUGHT", WHIP, 1_000, 5, 5, 4_950), 1: ("SELLING", TBOW, 900, 2, 0, 0)}),
    )
    page = client.get("/positions").text
    board = page.split('<section id="slot-board"', 1)[1].split("</section>", 1)[0]
    assert 'data-verdict="buy_complete"' in board
    assert (
        "collect 5 and 50 gp, sell at 1,099 gp (15-min price; 88 gp each after tax; "
        "break-even 1,010 gp)" in board
    )
    assert 'data-verdict="no_trades"' in board  # no recent trades for the bow


def test_five_carried_units_still_need_listing_with_eight_in_an_open_sell(client, conn):
    seed_market(conn)
    db.upsert_buckets(conn, "1h", T - 3600, [(WHIP, 1_050.0, 4_800, 1_000.0, 4_800)])
    bridge(
        conn,
        (NOW - 300, {}),
        (NOW - 200, {0: ("BOUGHT", WHIP, 1_000, 13, 13, 13_000)}),
        (NOW - 100, {1: ("SELLING", WHIP, 1_300, 8, 0, 0)}, [(WHIP, 5)]),
    )
    section = client.get("/flip/section/sell").text
    sell = row(section, "held", WHIP)
    assert copied(sell)["Qty"] == 5
    assert "8 listed" in sell and "Not selling" in sell
    assert "at day high: 1,100" in sell and "at day high: 1,100" in row(section, "slot", 1)
    assert 'id="near-high-count">1</b>' in section
    for mode, key in (("night", "eos"), ("morning", "sod")):
        page = client.get(f"/flip/section/{mode}?mode={mode}").text
        held = re.search(rf'<tr id="{key}-held-{WHIP}">(.*?)</tr>', page, re.S)
        assert held and copied(held.group(1))["Qty"] == 5


def price_cell(fragment):
    return fragment.split('class="c-price', 1)[1].split("</td>", 1)[0]


def test_every_owned_row_shows_its_break_even_and_the_market_in_every_state(client, conn, cfg):
    seed_market(conn)  # buyers pay 1,100: the 15-min price is 1,099
    listed = {0: ("SELLING", WHIP, 1_300, 3, 0, 0)}
    bridge(
        conn,
        (NOW - 400, {}),
        (NOW - 300, {0: ("BOUGHT", WHIP, 1_080, 5, 5, 5_400)}),
        (NOW - 200, listed, [(WHIP, 2)]),  # 3 of the 5 listed, 2 carried
    )
    section = client.get("/flip/section/sell").text
    for fragment in (row(section, "held", WHIP), row(section, "slot", 0)):
        cell = price_cell(fragment)
        assert f"break-even {break_even_ask(1_080):,}" in cell and "market 1,099" in cell
    # Kept for later, the carried units keep both numbers.
    holding_watch.save(conn, WHIP, NOW, cfg)
    kept = client.get("/flip/section/sell").text.split(f'id="watch-{WHIP}"', 1)[1]
    kept = kept.split("</li>", 1)[0]
    assert f"break-even {break_even_ask(1_080):,}" in kept and "market 1,099" in kept
    holding_watch.release(conn, WHIP)
    # 4 more bought at 1,000 and not collected yet: owned too.
    bridge(conn, (NOW - 100, listed | {2: ("BUYING", WHIP, 1_000, 10, 4, 4_000)}, [(WHIP, 2)]))
    cell = price_cell(row(client.get("/flip/section/sell").text, "slot", 2))
    assert f"break-even {break_even_ask(1_000):,}" in cell and "market 1,099" in cell
    # Stale prices: no 15-min price, so the last instant-buy and its age; break-even stays.
    conn.execute("DELETE FROM bucket_5m")
    conn.commit()
    cell = price_cell(row(client.get("/flip/section/sell").text, "slot", 0))
    assert f"break-even {break_even_ask(1_080):,}" in cell and "last buy 1,100" in cell


def test_the_cockpit_calls_each_live_offer_against_recent_trades(client, conn, screen):
    seed_market(conn)  # sellers fill bids at 1,000; buyers pay 1,100
    slots = {
        0: ("BUYING", WHIP, 1_000, 10, 0, 0),
        1: ("BUYING", WHIP, 990, 10, 0, 0),
        2: ("SELLING", WHIP, 1_150, 5, 0, 0),
    }
    bridge(conn, (NOW - 300, {}), (NOW - 100, slots))
    section = client.get("/flip/section/sell").text
    row = {i: section.split(f'id="slot-{i}"', 1)[1].split("</tbody>", 1)[0] for i in slots}
    assert 'data-verdict="at_market"' in row[0] and "At market" in row[0]
    assert ">+78</span> ea after tax" in row[0]  # 1,099 less 21 tax, less 1,000
    assert 'data-verdict="behind"' in row[1] and "Raise to" in row[1]
    assert 'data-copy="1001"' in row[1] and "+77 ea after tax" in row[1]
    # Listed 100 s ago: held at its ask for 2 h without a trade before it is lowered.
    assert 'data-verdict="hold"' in row[2] and ">Keep<" in row[2] and "market 1,100" in row[2]
    assert "lower in 1 h 58 min if it hasn&#39;t traded" in row[2] and "data-copy" not in row[2]


def test_slots_filled_to_their_total_read_as_finished_on_both_pages(client, conn, screen):
    seed_market(conn)
    slots = {
        0: ("SELLING", WHIP, 1_100, 132, 132, 145_200),
        1: ("BUYING", WHIP, 1_000, 5, 5, 4_950),
    }
    bridge(conn, (NOW - 300, {}), (NOW - 100, slots))
    section = client.get("/flip/section/sell").text
    sold = section.split('id="slot-0"', 1)[1].split("</tbody>", 1)[0]
    bought = section.split('id="slot-1"', 1)[1].split("</tbody>", 1)[0]
    assert 'data-verdict="sell_complete"' in sold and "Sold" in sold and "Keep" not in sold
    assert 'data-verdict="buy_complete"' in bought and "Collect, sell at" in bought
    board = client.get("/positions").text.split('<section id="slot-board"', 1)[1]
    assert "Sold: collect 142,296 gp" in board  # 145,200 less 22 gp tax on each of 132
    assert "Bought: collect 5 and 50 gp, sell at 1,099 gp" in board


def test_bids_without_a_fill_for_15_min_are_freed_and_their_cash_totalled(client, conn, screen):
    seed_market(conn)  # whip sellers at 1,000; the bow and dagger have no trades
    slots = {
        0: ("BUYING", TBOW, 900, 2, 0, 0),
        1: ("BUYING", DAGGER, 5, 100, 0, 0),
        2: ("BUYING", WHIP, 990, 10, 0, 0),  # behind with a profitable raise: not dead
        3: ("SELLING", TBOW, 1_000, 1, 0, 0),  # sells keep 30 min
    }
    bridge(conn, (NOW - 1_300, {}), (NOW - 1_200, slots), (NOW - 100, slots))
    section = client.get("/flip/section/sell").text
    verdicts = re.findall(r'id="slot-(\d)".*?data-verdict="(\w+)"', section, re.S)
    assert dict(verdicts) == {"0": "dead", "1": "dead", "2": "behind", "3": "no_trades"}
    idle = section.split('id="idle-bids"', 1)[1].split("</p>", 1)[0]
    assert 'title="2,300 gp"' in idle and "idle in 2 bids with no fill for 15+ min" in idle
    bridge(conn, (NOW - 50, {2: slots[2]}))
    assert 'id="idle-bids"' not in client.get("/flip/section/sell").text


def test_negligible_leftovers_fold_into_one_line_unless_their_cost_matters(
    client, conn, cfg, screen
):
    db.upsert_items(conn, [(DAGGER, "Bronze dagger", False, 125, None, None, 10)], updated_at=H0)
    seed_market(conn)
    for ts in range(T - 2 * 3600, T, M5):  # a cheap bow and dagger, for the test's sake
        db.upsert_buckets(
            conn, "5m", ts, [(TBOW, 1_002.0, 40, 990.0, 40), (DAGGER, 6.0, 9, 5.0, 9)]
        )
    for ts in range(T - 7 * 86400, T, 3600):
        db.upsert_buckets(
            conn, "1h", ts, [(TBOW, 1_002.0, 480, 990.0, 480), (DAGGER, 6.0, 9, 5.0, 9)]
        )
    bought = {
        0: ("BOUGHT", TBOW, 140, 1, 1, 140),
        1: ("BOUGHT", DAGGER, 5_000, 1, 1, 5_000),  # worth 5 gp now, but a 5,000 gp loss
        2: ("BOUGHT", WHIP, 1_000, 5, 5, 4_950),
    }
    bridge(conn, (NOW - 400, {}), (NOW - 300, bought))
    bridge(conn, (NOW - 100, {}, [(TBOW, 1), (DAGGER, 1), (WHIP, 5)]))
    # The bankroll is the 1,000,000 carried: 0.1% of it is 1,000 gp.
    page = client.get("/flip").text
    assert row(page, "held", TBOW) is not None  # 1 bow lists at 1,001: not under 1,000
    assert trade_log.plan_context(conn, NOW, cfg, frozenset(), Params())[1]["reserved_slots"] == 3
    for ts in (T - 3 * M5, T - 2 * M5, T - M5):  # buyers at 1,000 now: the 15-min price is 999
        db.upsert_buckets(conn, "5m", ts, [(TBOW, 1_000.0, 40, 990.0, 40)])
    page = client.get("/flip").text
    assert row(page, "held", TBOW) is None
    line = page.split('id="leftovers"', 1)[1].split("</p>", 1)[0]
    assert "1 small leftover worth" in line and 'title="999 gp at market"' in line
    assert "Twisted bow ×1" in line and "Bronze dagger" not in line
    assert ">Hold<" in row(page, "held", DAGGER) and row(page, "held", WHIP) is not None
    # Your items keeps every row.
    assert "Twisted bow" in holdings_section(client.get("/positions").text)
    # Only the rows shown keep a GE slot free for selling: the dagger and the whip, not the bow.
    assert trade_log.plan_context(conn, NOW, cfg, frozenset(), Params())[1]["reserved_slots"] == 2


def bought_then_listed(conn, bought_at, ask, listed_at=NOW - 100):
    """5 whips bought at 1,080 each (break-even 1,102) at `bought_at`, then listed at `ask`."""
    listed = {0: ("SELLING", WHIP, ask, 5, 0, 0)}
    bridge(
        conn,
        (bought_at - 100, {}),
        (bought_at, {0: ("BOUGHT", WHIP, 1_080, 5, 5, 5_400)}),
        (listed_at, listed),
        (NOW - 100, listed),
    )


def test_a_behind_sell_over_break_even_holds_at_break_even_not_the_market(client, conn, screen):
    seed_market(conn)  # buyers pay 1,100: the market move 1,099 is 3 gp under break-even
    bought_then_listed(conn, NOW - 3 * 3600, 1_150, listed_at=NOW - 2 * 3600 - 100)  # patience over
    row = client.get("/flip/section/sell").text.split('id="slot-0"', 1)[1].split("</tbody>")[0]
    assert 'data-verdict="hold"' in row and ">Hold<" in row and "Lower to" in row
    assert 'data-copy="1102"' in row and "break-even; market 1,100" in row
    assert "buyers return to a price like this within 2 h about 3 times in 4" in row
    assert "loses" not in row
    board = client.get("/positions").text.split('<section id="slot-board"', 1)[1]
    assert "Hold: lower to 1,102 gp, your break-even; the market is at 1,100 gp" in board


def test_a_sell_held_past_the_limit_is_cut_to_the_market(client, conn, screen):
    seed_market(conn)
    bought_then_listed(conn, NOW - 49 * 3600, 1_150)
    row = client.get("/flip/section/sell").text.split('id="slot-0"', 1)[1].split("</tbody>")[0]
    assert 'data-verdict="cut"' in row and ">Cut<" in row
    assert 'data-copy="1099"' in row and ">loses 10</span>" in row  # (1,080 - 1,078) x 5
    assert "cut after 49 h held" in row
    board = client.get("/positions").text.split('<section id="slot-board"', 1)[1]
    assert "Cut: lower to 1,099 gp, loses 10 gp (break-even 1,102 gp; cut after 49 h held)" in board


def test_carried_items_under_break_even_are_listed_at_break_even(client, conn, screen):
    seed_market(conn)
    bridge(conn, (NOW - 300, {}), (NOW - 200, {0: ("BOUGHT", WHIP, 1_080, 5, 5, 5_400)}))
    bridge(conn, (NOW - 100, {}, [(WHIP, 5)]))
    held = row(client.get("/flip").text, "held", WHIP)
    assert ">Hold<" in held and copied(held) == {"Sell price": 1_102, "Qty": 5}
    assert "break-even; 15-min price 1,099" in held
    section = holdings_section(client.get("/positions").text)
    assert ">1,102 gp <span" in section and "hold at break-even; 15-min price 1,099" in section


def test_a_finished_buy_under_the_market_lists_at_break_even_unless_the_loss_cut_is_on(
    client, conn, screen, set_params
):
    seed_market(conn)  # quick sell at 1,099 nets 1,078: 10.2% under a 1,200 cost
    bridge(conn, (NOW - 300, {}), (NOW - 100, {0: ("BOUGHT", WHIP, 1_200, 5, 5, 6_000)}))
    row = client.get("/flip/section/sell").text.split('id="slot-0"', 1)[1].split("</tbody>")[0]
    assert "Collect, sell at" in row and 'data-copy="1224"' in row and "break-even 1,224" in row
    assert "buyers return to a price like this" in row and "loses" not in row
    set_params(cut_loss_fraction=0.1)
    row = client.get("/flip/section/sell").text.split('id="slot-0"', 1)[1].split("</tbody>")[0]
    assert "Collect, sell at" in row and 'data-copy="1099"' in row
    assert ">loses 610</span>" in row and "cut at 10.2% of cost" in row  # (1,200 - 1,078) x 5


def test_only_recommendations_visible_on_the_page_are_recorded_as_shown(client, conn, screen):
    seed_market(conn)  # nothing is recorded as shown while prices are stale
    alternative = replace(cand(TBOW, "Twisted bow", bid=1_000, ask=1_100), selected=False)
    screen["result"] = ([cand(), alternative], meta())
    client.get("/flip")
    client.get("/flip")  # the minute refresh of the same advice
    shown = conn.execute(
        "SELECT r.item_id, r.record_only, r.shown_json ->> 'panel' FROM recommendation_exposures e "
        "JOIN screener_recommendations r USING (rec_id) ORDER BY r.rec_id"
    )
    # Alternatives stay hidden behind a toggle: recorded for the record only (DECISIONS 189).
    assert [tuple(row) for row in shown] == [(WHIP, None, "plan"), (TBOW, 1, "idea")]
    screen["result"] = ([alternative], meta())
    client.get("/flip")  # with no plan the alternatives are the visible list
    before = "SELECT count(*) FROM recommendation_exposures JOIN screener_recommendations "
    assert conn.execute(before + "USING (rec_id) WHERE record_only IS NULL").fetchone()[0] == 2


def test_an_offline_snapshot_labels_a_fill_estimate_from_market_activity(client, conn, screen):
    seed_market(conn)
    bridge(conn, (NOW - 1_000, {}), (NOW - 900, {0: ("BUYING", WHIP, 1_000, 10, 0, 0)}))
    board = client.get("/positions").text.split('<section id="slot-board"', 1)[1]
    board = board.split("</section>", 1)[0]
    assert "you are offline or the snapshot is stale" in board
    assert "Estimate while offline: probably filled" in board  # 400 a bucket traded at 1,000
