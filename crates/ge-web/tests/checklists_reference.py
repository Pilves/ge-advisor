"""Generate compact dashboard goldens from the synthetic Python reference, 54db55c.

Run with the reference virtualenv. All prices, account data and event times
are generated here and the database is in memory.
"""

import json
from dataclasses import asdict
from pathlib import Path

from trade_reference import NOW, START, snapshot

from ge_advisor import db, ge_bridge, ge_events, holding_watch, offer_ledger
from ge_advisor.config import Config
from ge_advisor.engine.model import Candidate
from ge_advisor.web import cockpit

OUT = NOW - 5 * 3600
SHOWN = OUT - 600
UNTIL = SHOWN + 8 * 3600


def offer(at, kind, slot, item, price, total, done=0, spent=0, **extra):
    return dict(
        type=kind,
        t=at * 1000,
        slot=slot,
        side="buy",
        state="BOUGHT" if kind == "completed" else "BUYING",
        itemId=item,
        price=price,
        total=total,
        done=done,
        spent=spent,
        **extra,
    )


def actions(c):
    return [
        dict(
            key=r["key"],
            needs=r["needs"],
            rank=r["rank"],
            relative=r.get("relative"),
            day=asdict(r["day"]) | {"near_high": r["day"].near_high} if r.get("day") else None,
        )
        for r in c.actions
    ]


def plan(c, panel, stale):
    key = "open_buys" if panel == "night" else "bids"
    data = c.end_of_session if panel == "night" else c.start_of_day
    if "money" not in data:
        return data
    summary = dict(data)
    for field in ("collect", "sells", "today", key, "rows"):
        if field in data:
            summary[field] = [
                {
                    k: r[k]
                    for k in (
                        "slot",
                        "item_id",
                        "listing_qty",
                        "call",
                        "pick",
                        "shared_units",
                        "list_price",
                        "cost",
                    )
                    if k in r
                }
                for r in data[field]
            ]
    summary["fits"] = c.cached_checklist_fits(data, key)
    summary["sell_calls"] = cockpit.checklist_sell_calls(data, panel, stale)
    return summary


def main():
    conn = db.connect(":memory:")
    db.migrate(conn)
    cfg = Config()
    steps = []

    def sql(statement):
        with conn:
            conn.execute(statement)
        steps.append(dict(sql=statement))

    def board(payload):
        ge_bridge.save(conn, payload, payload["saved_at"], cfg=cfg)
        steps.append(dict(board=payload))

    def view(now, **query):
        c = cockpit.Cockpit(conn, now, cfg, query)
        stale = bool(c.ge and c.ge["logged_in"] and not c.ge["fresh"])
        expected = dict(
            actions=actions(c),
            action_count=c.action_count,
            near_high=c.near_high,
            holds=c.holds,
            morning_due=c.morning_due,
            night=plan(c, "night", stale),
            morning=plan(c, "morning", stale),
            bank=c.bank,
            bank_calls=cockpit.bank_sell_calls(c.bank, c.market["stale"]),
            sell_calls=cockpit.sell_calls(c.actions, c.market["stale"], stale),
        )
        steps.append(dict(now=now, query=query, expected=expected))

    view(NOW)
    for item, name, price in (
        (139, "Prayer(3)", 1050),
        (141, "Prayer(2)", 750),
        (143, "Prayer(1)", 450),
        (2434, "Prayer(4)", 1350),
        (4151, "Whip", 1600),
        (12625, "Potion", 12100),
        (555, "Rune", 50),
        (13190, "Bond", 12000000),
    ):
        sql(
            "INSERT INTO items(item_id,name,members,buy_limit,updated_at) "
            f"VALUES ({item},'{name}',1,70,{START})"
        )
        sql(f"INSERT INTO latest VALUES ({item},{price},{START},{price - 20},{START},{START})")
        sql(
            "WITH RECURSIVE seq(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM seq WHERE i<12) "
            f"INSERT INTO bucket_5m SELECT {START}-i*300,{item},{price}+i%2,16,{price - 20},15 "
            "FROM seq"
        )
        usual = {12625: 15_000, 4151: 1100}.get(item, price)
        sql(
            "WITH RECURSIVE seq(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM seq WHERE i<72) "
            f"INSERT INTO bucket_1h SELECT {START}-i*3600,{item},"
            f"CASE WHEN i=1 THEN {price} ELSE {usual}+i%3 END,5000,{price - 20},4000 FROM seq"
        )
    for n, endpoint, span in [(12, "5m", 300), (72, "1h", 3600)]:
        sql(
            f"WITH RECURSIVE seq(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM seq WHERE i<{n}) "
            f"INSERT INTO fetch_log SELECT '{endpoint}',{START}-i*{span},"
            f"{START}-i*{span}+{span}+10,200,1200,0 FROM seq"
        )
    bids = [
        Candidate(
            i,
            label,
            True,
            (),
            (),
            bid=bid,
            ask=ask,
            unit_profit=ask - bid - ask // 50,
            qty=n,
            capital_tied=bid * n,
            selected=True,
            numbers={"capture": 0.2},
        )
        for i, label, bid, ask, n in [
            (139, "Prayer", 1000, 1150, 180),
            (4151, "Whip", 900, 1800, 25),
        ]
    ]
    with conn:
        offer_ledger.persist_recommendations(
            conn, bids, now=SHOWN, mode="overnight", window_end_ts=UNTIL
        )
    steps.append(dict(shown=SHOWN, until=UNTIL, bids=bids))
    events = [
        offer(OUT - 86400, "placed", 1, 141, 700, 180),
        offer(SHOWN + 15, "placed", 0, 139, 1000, 180),
        offer(SHOWN + 20, "placed", 2, 4151, 900, 25),
        offer(OUT - 150, "fill", 0, 139, 1000, 180, 2, 1970, qty=2, gp=1970),
        dict(t=OUT * 1000, type="logout"),
        offer(OUT + 60, "fill", 0, 139, 1000, 180, 12, 11870, qty=10, gp=9900),
        offer(OUT + 80, "fill", 2, 4151, 900, 25, 25, 22480, qty=25, gp=22480),
        offer(OUT + 81, "completed", 2, 4151, 900, 25, 25, 22480),
        dict(t=(NOW - 30) * 1000, type="login"),
    ]
    packet = {
        "from": 0,
        "to": 450,
        "anchor": "ac" * 32,
        "eof": True,
        "read_at": NOW * 1000,
        "skipped": 0,
        "events": events,
    }
    ge_events.save(conn, packet, NOW)
    steps.append(dict(events=packet, now=NOW))
    slots = {
        0: ("BUYING", 139, 1000, 180, 12, 11870, 0, 0),
        1: ("BUYING", 141, 700, 180, 0, 0, 0, 0),
        2: ("BOUGHT", 4151, 900, 25, 25, 22480, 0, 0),
        3: ("CANCELLED_SELL", 12625, 13500, 25, 2, 27000, 0, 0),
        4: ("SELLING", 555, 60, 300, 10, 600, 0, 0),
        5: ("BUYING", 13190, 11000000, 1, 0, 0),
    }
    board(snapshot(NOW - 1, slots, [(12625, 10)], bank=[(4151, 70)]))
    view(NOW, started=SHOWN)
    view(NOW, slots="2", budget="850k", sell_hour=23)
    view(NOW + 100)
    view(NOW + 15000, started=SHOWN)
    holding_watch.save(conn, 12625, NOW, cfg)
    steps.append(dict(watch=12625, now=NOW))
    view(NOW)
    board(snapshot(NOW + 5, {}, [(4151, 25)], bank=[(4151, 70)]))
    view(NOW + 6)
    conn.close()
    Path(__file__).with_name("checklists.json").write_text(
        json.dumps(steps, separators=(",", ":"), default=asdict) + "\n"
    )


if __name__ == "__main__":
    main()
