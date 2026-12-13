"""Regenerate trade_views.json against the Python reference from 54db55c.

The entire account, board, uploaded observations and quote history are
synthetic. Never open a live account or fetch external prices.
"""

import json
from dataclasses import asdict, replace
from pathlib import Path

from ge_advisor import db, freshness, ge_bridge, holding_watch, reference_data, settings
from ge_advisor.config import Config
from ge_advisor.pulse import Pulse
from ge_advisor.web import trade_log

NOW = 1_794_916_813
START = NOW - 13


def snapshot(at, occupied, carried=(), *, online=True, bank=None, cash=1_000_000):
    slots = [
        dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for i in range(8)
    ]
    for slot, (state, item, price, qty, filled, spent, *counters) in occupied.items():
        slots[slot].update(
            state=state, item_id=item, price=price, qty=qty, filled=filled, spent=spent
        )
        if counters:
            slots[slot].update(collected_qty=counters[0], collected_gp=counters[1])
    board = dict(
        saved_at=at,
        logged_in=online,
        inventory_loaded=True,
        ge_loaded=True,
        inventory_cash=cash,
        bank_cash=6_000_000,
        bank_loaded=True,
        bank_seen=at,
        slots=slots,
        inventory=[dict(item_id=i, qty=q) for i, q in carried],
    )
    if bank:
        board["bank"] = [dict(item_id=i, qty=q) for i, q in bank]
    return board


def main():
    cfg = Config()
    conn = db.connect(":memory:")
    db.migrate(conn)
    steps = []
    pulse = Pulse()
    exempt = reference_data.load_tax_exempt()
    params = settings.load_params()

    def sql(statement):
        with conn:
            conn.execute(statement)
        steps.append({"sql": statement})

    def post(data):
        at = data["saved_at"]
        ge_bridge.save(conn, data, at, cfg=cfg)
        steps.append({"board": data})

    def watch(item):
        holding_watch.save(conn, item, NOW, cfg)
        steps.append({"watch": item})

    def view(now, *, relist=False):
        ge = ge_bridge.load(conn, now)
        p = replace(params, bank_relist=relist)
        snap = trade_log.Snapshot(conn, now, cfg, p, exempt)
        board = trade_log.slot_board(snap, ge)
        held = trade_log.holdings_view(snap, ge, 1_000_000)
        choices = [
            ("session", None, None),
            ("overnight", None, None),
            ("session", 500_000, 2),
        ]
        plans = []
        for mode, budget, slots in choices:
            ctx, plan = trade_log.plan_context(
                conn,
                now,
                cfg,
                exempt,
                p,
                mode=mode,
                budget=budget,
                slots=slots,
                board=board if mode == "session" else None,
            )
            plans.append([asdict(ctx), plan])
        strip = freshness.strip(conn, now, cfg, pulse, ge=ge, newest_5m=None)
        steps.append(
            dict(
                now=now,
                relist=relist,
                expected=dict(
                    slots=board, held=held, plans=plans, strip=strip, recent=snap.recent_ts
                ),
            )
        )

    view(NOW)
    for item, label, price in [
        (4151, "Whip", 1200),
        (555, "Rune", 51),
        (12625, "Potion(4)", 13000),
        (13190, "Bond", 12_000_000),
    ]:
        sql(
            "INSERT INTO items(item_id,name,members,buy_limit,updated_at) "
            f"VALUES ({item},'{label}',1,70,{START})"
        )
        sql(f"INSERT INTO latest VALUES ({item},{price},{START},{price - 15},{START},{START})")
        sql(f"INSERT INTO bucket_1h VALUES ({START - 3600},{item},{price},5000,{price - 20},3700)")
        for i in range(1, 13):
            sql(
                "INSERT INTO bucket_5m "
                f"VALUES ({START - i * 300},{item},{price + i % 2},14,{price - 25},16)"
            )
    for i in range(1, 13):
        ts = START - 300 * i
        sql(f"INSERT INTO fetch_log VALUES ('5m',{ts},{ts + 315},200,900,0)")
    sql(f"INSERT INTO fetch_log VALUES ('1h',{START - 3600},{START + 5},200,1200,0)")
    sql(f"INSERT INTO poll_state VALUES ('latest',{START},NULL,NULL)")
    post(snapshot(NOW - 11_000, {}))
    post(
        snapshot(
            NOW - 10_000,
            {
                1: ("BOUGHT", 4151, 1000, 25, 25, 24_975, 0, 0),
                5: ("BOUGHT", 12625, 13_500, 7, 7, 94_500, 0, 0),
            },
        )
    )
    post(snapshot(NOW - 9900, {}, [(4151, 25), (12625, 7)]))
    post(
        snapshot(
            NOW - 9800,
            {
                1: ("SELLING", 4151, 1185, 20, 0, 0, 0, 0),
                7: ("SELLING", 12625, 14_000, 7, 0, 0, 0, 0),
            },
            [(4151, 5)],
        )
    )
    post(
        snapshot(
            NOW - 2200,
            {
                1: ("CANCELLED_SELL", 4151, 1185, 20, 2, 2370, 2, 1100),
                7: ("SELLING", 12625, 14_000, 7, 1, 14_000, 0, 0),
            },
            [(4151, 5)],
        )
    )
    post(
        snapshot(
            NOW - 2100,
            {
                7: ("SELLING", 12625, 14_000, 7, 1, 14_000, 0, 0),
            },
            [(4151, 23)],
        )
    )
    active = {
        0: ("BUYING", 4151, 1150, 40, 3, 3421, 2, 25),
        1: ("BOUGHT", 555, 31, 9, 9, 279, 0, 0),
        2: ("BUYING", 12625, 12000, 8, 0, 0, 0, 0),
        3: ("BUYING", 13190, 11_500_000, 1, 0, 0),
        4: ("SOLD", 555, 48, 3, 3, 144, 0, 10),
        5: ("CANCELLED_BUY", 4151, 1000, 3, 1, 996),
        6: ("BUYING", 555, 0, 10, 1, 0),
        7: ("SELLING", 12625, 14_000, 7, 1, 14_000, 0, 0),
    }
    carried = [(4151, 23), (555, 1)]
    post(snapshot(NOW - 1800, active, carried))
    view(NOW - 1798)
    view(NOW)
    post(snapshot(NOW - 1, active, carried, bank=[(12625, 6)]))
    view(NOW)
    view(NOW, relist=True)
    watch(4151)
    watch(12625)
    view(NOW)
    post(snapshot(NOW + 1, {}, [(555, 1)], online=False, bank=[(4151, 10)]))
    view(NOW + 2)
    view(NOW + 4000)

    Path(__file__).with_name("trade_views.json").write_text(
        json.dumps(steps, separators=(",", ":")) + "\n"
    )
    conn.close()


if __name__ == "__main__":
    main()
