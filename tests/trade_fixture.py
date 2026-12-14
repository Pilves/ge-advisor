"""Market, GE Bridge and screen fixtures shared by the ledger, screener and engine tests.

Kept from the Python trade-log page tests when the Python web app was removed (DECISIONS 219).
"""

import re
from contextlib import closing

import pytest
from store_fixture import seed_connection

from ge_advisor import db, ge_bridge, screener
from ge_advisor.config import Config
from ge_advisor.engine.model import Candidate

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


def seed_market(conn):
    """A steady two-sided whip: 7 days of 1h and the last 2 h of 5m buckets."""
    for ts in range(T - 2 * 3600, T, M5):
        db.upsert_buckets(conn, "5m", ts, [(WHIP, 1_100.0, 400, 1_000.0, 400)])
        db.record_fetch(conn, "5m", ts, ts + 20, 200, 1500)
    for ts in range(T - 7 * 86400, T, 3600):
        db.upsert_buckets(conn, "1h", ts, [(WHIP, 1_100.0, 4800, 1_000.0, 4800)])
        db.record_fetch(conn, "1h", ts, ts + 40, 200, 3000)
    db.upsert_latest(conn, [(WHIP, 1_100, T - 30, 1_000, T - 20)], fetched_at=T)


# --- Flip now: money -----------------------------------------------------------------------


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

    for at, slots, *inventory in steps:
        ge_bridge.save(
            conn, bridge_snapshot(at, slots, inventory=inventory[0] if inventory else None), at
        )


def holdings_section(page):
    return page.split('<section id="holdings"', 1)[1].split("</section>", 1)[0]


def price_cell(fragment):
    return fragment.split('class="c-price', 1)[1].split("</td>", 1)[0]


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
