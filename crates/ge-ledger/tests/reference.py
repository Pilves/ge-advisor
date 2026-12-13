"""Regenerate the Rust ledger fixture with the Python reference from 54db55c.

Run with that tree's src on PYTHONPATH. All events, counters and names below
are synthetic. This never opens an existing database or reads a player file.
"""

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from ge_advisor import (
    bank_snapshot,
    bid_test,
    bridge_views,
    calibration,
    db,
    fill_record,
    fu_snapshot,
    ge_bridge,
    ge_events,
    holding_watch,
    lead,
    membership,
    offer_ledger,
    shadow_scores,
    shown_sells,
)
from ge_advisor.config import Config
from ge_advisor.engine.model import Bucket, Params
from ge_advisor.engine.shadow import Scores

START = 1_794_906_000
TABLES = (
    "settings",
    "shown_sells",
    "screener_recommendations",
    "recommendation_exposures",
    "fu_snapshot",
    "bank_snapshot",
    "ge_bridge_snapshot",
    "ge_bridge_buy_slots",
    "ge_bridge_buy_observations",
    "cash_series",
    "offer_slot_observations",
    "offer_lifecycles",
    "offer_fill_events",
    "offer_fill_pairs",
    "ge_bridge_events",
    "ge_bridge_event_cursor",
    "event_ledger_state",
    "event_offers",
    "event_fills",
    "event_trips",
    "event_decant_lots",
    "event_offer_links",
)


def offer(second, kind, slot, side, item, price, total, filled, spent, **extra):
    state = "BUYING" if side == "buy" else "SELLING"
    if kind == "completed":
        state = "BOUGHT" if side == "buy" else "SOLD"
    if kind == "cancelled":
        state = "CANCELLED_BUY" if side == "buy" else "CANCELLED_SELL"
    return dict(
        type=kind,
        t=(START + second) * 1000,
        slot=slot,
        side=side,
        state=state,
        itemId=item,
        price=price,
        total=total,
        done=filled,
        spent=spent,
        **extra,
    )


def board(second, offers, *, cash=100000, online=True, **extra):
    slots = [
        dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for i in range(8)
    ]
    for slot, state, item, price, qty, filled, spent in offers:
        slots[slot].update(
            state=state, item_id=item, price=price, qty=qty, filled=filled, spent=spent
        )
    return dict(
        saved_at=START + second,
        logged_in=online,
        bank_seen=START + second,
        bank_loaded=True,
        inventory_loaded=online,
        ge_loaded=online,
        bank_cash=8000,
        inventory_cash=cash,
        slots=slots,
        **extra,
    )


def table_hashes(conn, tables):
    hashes = {}
    for table in tables:
        rows = [list(r) for r in conn.execute(f"SELECT * FROM {table} ORDER BY rowid")]
        assert rows, table
        data = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode()
        hashes[table] = hashlib.sha256(data).hexdigest()
    return hashes


def batch_hashes():
    """Cross several 256-event folds, including a late row that forces a full rebuild."""
    conn = db.connect(":memory:")
    db.migrate(conn)
    events = [{"type": "login", "t": START * 1000}]
    for i in range(137):
        item = 4151 + i % 3
        qty = 12_345_679 if i % 4 == 0 else 17 + i
        for direction, side in enumerate(("buy", "sell")):
            at = i * 10 + direction * 5 + 1
            price = 2_000_000_000 + direction * 10_000_000 + i
            spent = price * qty + (1 if direction else -1)
            key = (i % 8, side, item, price, qty)
            events.extend(
                [
                    offer(at, "placed", *key, 0, 0),
                    offer(at + 1, "fill", *key, qty, spent, qty=qty, gp=spent),
                    offer(at + 1, "completed", *key, qty, spent),
                    offer(at + 2, "cleared", *key, qty, spent),
                ]
            )
    now = START + 1400
    packet = {
        "from": 0,
        "to": 45000,
        "anchor": "ac" * 32,
        "eof": True,
        "read_at": now * 1000,
        "skipped": 0,
        "events": events,
    }
    ge_events.save(conn, packet, now)
    ge_events.save(conn, packet, now)
    late = [{"type": "logout", "t": START * 1000 + 500}]
    ge_events.save(conn, packet | {"from": 45000, "to": 45100, "events": late}, now)
    hashes = table_hashes(
        conn,
        [
            t
            for t in TABLES
            if (t.startswith("event_") and t != "event_decant_lots")
            or t.startswith("ge_bridge_event")
        ],
    )
    conn.close()
    return hashes


def main():
    conn = db.connect(":memory:")
    db.migrate(conn)
    cfg = Config()
    steps = []

    def step(kind, at, payload, reader=None):
        now = START + at
        if kind == "events":
            result = ge_events.save(conn, payload, now, reader=reader)
        elif kind == "forget":
            result = ge_events.forget(conn, payload)
        elif kind == "unforget":
            result = ge_events.unforget(conn, *payload)
        elif kind == "rebuild":
            result = ge_events.rebuild(conn)
        elif kind == "board":
            result = ge_bridge.save(conn, payload, now, cfg=cfg)
        elif kind == "fu":
            result = fu_snapshot.save(conn, payload, now)
        elif kind == "bank":
            result = bank_snapshot.save(conn, payload, now)
        elif kind == "summary":
            result = bridge_views.flip_profit(conn, now=now, tz=payload)
        elif kind == "report":
            result = bridge_views.profit_report(
                conn, now=now, tz=payload, ge=ge_bridge.load(conn, now)
            )
        elif kind == "gaps":
            result = bridge_views.log_gaps(conn, now)
        elif kind == "show":
            with conn:
                offer_ledger.mark_shown_started(conn, now)
                cards = [SimpleNamespace(**c) for c in payload["cards"]]
                scores = {int(k): Scores(**v) for k, v in payload["scores"].items()}
                result = sorted(
                    offer_ledger.persist_recommendations(
                        conn,
                        cards,
                        now=now,
                        mode=payload["mode"],
                        window_end_ts=payload["end"],
                        shadow=scores,
                        computed_at=now - 1,
                        recorded_at_ms=payload["sent"],
                    )
                )
        elif kind == "bootstrap":
            buys = []
            prices = {}
            for i in range(90):
                item = 1 + (i // 3) % 5
                arm = bid_test.ARMS[i % 3]
                placed = START + i
                qty = 3 + i % 11
                unit = 99 if i < 45 else 1014
                filled = i % 7 != 2
                wait = (i * 41) % 1300
                buys.append(
                    bid_test.Buy(
                        i,
                        item,
                        arm,
                        unit + 0.9,
                        100,
                        placed,
                        placed + max(800, wait + 200),
                        ((placed + wait, qty, qty * unit),) if filled else (),
                        (qty, qty * unit) if filled else (0, 0),
                        (qty, qty * 31 - i * 3) if filled else (0, 0),
                        i % 4 == 0,
                        qty * 31 - i * 3 if filled else 0,
                    )
                )
            for item in range(1, 6):
                prices[item] = [
                    Bucket(START + k * 300, 103 + item + k, 11, 101 + item, 8) for k in range(20)
                ]
            result = bid_test.outcomes(buys, prices, now)
        elif kind == "watch":
            holding_watch.save(conn, payload, now, cfg)
            result = holding_watch.plans(conn, now, cfg)
        elif kind == "sell":
            result = shown_sells.record_quietly(conn, payload, now)
        elif kind == "panels":
            with conn:
                bid_test.mark_started(conn, now - 30)
            status = bid_test.status(conn, now, True)
            status["counts"] = {
                t: {a: status["counts"][t, a] for a in bid_test.ARMS} for t in bid_test.TIERS
            }
            outcomes = bid_test.load(conn, now, cfg)
            estimates = calibration.capture_estimates(
                conn, now, cfg, *calibration.tier_priors(Params())
            )
            result = dict(
                status=status,
                outcomes=outcomes,
                conclusions=bid_test.conclusions(outcomes),
                shadow=shadow_scores.panel(conn, now),
                capture=estimates,
                summary=offer_ledger.summary(conn),
                fills=offer_ledger.fill_speed_samples(conn),
                fill_record=fill_record.load(conn, now, cfg),
                lead=lead.load(conn, now, cfg, Params()),
                lead_pairs=lead.outcomes(conn, now),
                watches=holding_watch.plans(conn, now, cfg),
                holdings=bridge_views.holdings(conn, ge_bridge.load(conn, now), now),
            )
        elif kind == "membership":
            zone = ZoneInfo(payload)
            date = datetime.fromtimestamp(now, zone).date() + timedelta(days=6)
            plan = membership.configure(conn, None, now, zone, date, 3, 3)
            initial = membership.view(conn, plan, now)
            initial["plan"] = json.loads(json.dumps(plan))
            membership.redeem(conn, plan, now, 29_202_001)
            with conn:
                membership.save(conn, plan)
            report = bridge_views.profit_report(
                conn, now=now, tz=payload, ge=ge_bridge.load(conn, now)
            )
            membership.apply_to_report(report, plan, now)
            result = dict(initial=initial, plan=membership.load(conn), report=report)
        elif kind == "sql":
            with conn:
                conn.execute(payload)
            result = None
        else:
            raise AssertionError(kind)
        steps.append(dict(kind=kind, now=now, payload=payload, reader=reader, result=result))

    for item, name in [
        (4151, "Whip"),
        (12625, "Stamina potion(4)"),
        (12627, "Stamina potion(3)"),
        (12631, "Stamina potion(1)"),
    ]:
        step(
            "sql",
            0,
            f"INSERT INTO items(item_id,name,members,updated_at) VALUES ({item},'{name}',1,0)",
        )
    step("sql", 0, f"INSERT INTO bucket_1h VALUES ({START - 3600},4151,120.0,100,100.0,100)")
    step("sql", 0, f"INSERT INTO bucket_5m VALUES ({START - 300},4151,120.8,100,103.9,100)")
    for i in range(1, 8):
        step(
            "sql",
            0,
            f"INSERT INTO bucket_5m VALUES ({START - i * 300},12625,1100.0,100,1020.0,100)",
        )
    step("report", 0, "UTC")
    step("bank", 0, {"saved_at": START, "items": [{"item_id": 4151, "qty": 4}]})
    step(
        "fu",
        0,
        {
            "saved_at": START,
            "slots": [dict(slot=1, item_id=4151, state="BUYING", price=100, qty=10, filled=4)],
        },
    )
    step("board", 0, board(0, []))
    card = dict(
        item_id=4151,
        bid=100,
        ask=120,
        qty=10,
        passed=True,
        numbers=dict(
            capture=0.123456789,
            liquidity_tier=2,
            buy_limit=10,
            limit_remaining=10,
            expected_completed_qty=6.9,
            expected_bought_qty=8.888888888,
            buy_time_h=1.234567890123e-5,
            score=0.97539801,
            quantity_bound="capital",
            shown={"panel": "now", "slot": 2, "note": "é", "extra": None, "skip": []},
            bid_arm="plus1",
            bid_ref=99.9,
        ),
    )
    scores = {4151: dict(a8=12, a8_version="a8", fill5=0.2, fill5_version="fill5")}
    for at in [0, 1]:
        step(
            "show",
            at,
            dict(
                mode="session",
                end=START + 7200,
                sent=(START + at) * 1000 + 120,
                cards=[card],
                scores=scores,
            ),
        )
    for delay, hour in [(0, 9), (30, 22), (35, 22), (61, None)]:
        shown = {"panel": "night"}
        if hour is not None:
            shown["plan_sell_hour"] = hour
        alternate = card | {
            "numbers": card["numbers"] | dict(shown=shown, ml_model="v1", record_only=True)
        }
        step(
            "show",
            1,
            dict(
                mode="overnight",
                end=START + 36000,
                sent=(START + 1) * 1000 + delay,
                cards=[alternate],
                scores=scores,
            ),
        )
    step("board", 5, board(5, [(2, "BUYING", 4151, 100, 10, 4, 400)]))
    step("board", 6, board(6, [], online=False))
    step("board", 9, board(9, [(2, "BOUGHT", 4151, 100, 10, 10, 990)], cash=99010))
    step(
        "board",
        11,
        board(
            11, [], bank=[], cash=99010, inventory=[{"item_id": 4152, "name": "Whip", "qty": 10}]
        ),
    )
    step("board", 14, board(14, [(0, "SELLING", 4151, 120, 10, 3, 360)]))
    step("board", 18, board(18, [(0, "SOLD", 4151, 120, 10, 10, 1250)]))
    step("board", 21, board(21, [(1, "BUYING", 4151, 120, 5, 0, 0)]))
    step("board", 22, board(22, [(1, "BUYING", 4151, 0, 5, 1, 118)]))
    step("board", 26, board(26, [(1, "CANCELLED_BUY", 4151, 120, 5, 1, 118)]))
    last = board(32, [], inventory=[{"item_id": 4152, "qty": 2, "name": "Whip"}])
    step("board", 32, last)
    richer = json.loads(json.dumps(last))
    richer["slots"][3].update(collected_qty=0, collected_gp=0)
    richer["slots"].reverse()
    step("board", 33, richer)
    step("board", 34, last)
    step("summary", 34, "Europe/Tallinn")
    first = [
        {"type": "start", "t": START * 1000},
        {"type": "login", "t": START * 1000 + 1},
        offer(2, "baseline", 7, "buy", 12625, 1000, 10, 3, 2999),
        offer(3, "placed", 2, "buy", 4151, 100, 10, 0, 0),
        offer(5, "fill", 2, "buy", 4151, 100, 10, 4, 400, qty=4, gp=400),
        offer(
            9,
            "fill",
            2,
            "buy",
            4151,
            100,
            10,
            10,
            990,
            qty=5,
            gp=493,
            offline=True,
            since=(START + 7) * 1000,
        ),
        offer(10, "cleared", 2, "buy", 4151, 100, 10, 10, 990),
        {
            "type": "decant",
            "t": (START + 12) * 1000,
            "doses": 16,
            "from": [{"id": 12626, "quantity": 4}],
            "to": [{"id": 12628, "quantity": 5}, {"id": 12632, "quantity": 1}],
        },
        {"type": "login", "t": START * 1000, "unexpected": True},
    ]
    second = [
        offer(13, "placed", 0, "sell", 4151, 120, 10, 0, 0),
        offer(14, "fill", 0, "sell", 4151, 120, 10, 3, 360, qty=3, gp=360),
        offer(18, "fill", 0, "sell", 4151, 120, 10, 10, 1250, qty=7, gp=890),
        offer(18, "completed", 0, "sell", 4151, 120, 10, 10, 1250),
        offer(19, "cleared", 0, "sell", 4151, 120, 10, 10, 1250),
        offer(21, "placed", 1, "buy", 4151, 120, 5, 0, 0),
        offer(22, "fill", 1, "buy", 4151, 120, 5, 1, 118, qty=1, gp=118),
        offer(26, "cancelled", 1, "buy", 4151, 120, 5, 1, 118),
        offer(27, "cleared", 1, "buy", 4151, 120, 5, 1, 118),
    ]

    def packet(start, end, events, **extra):
        return {
            "from": start,
            "to": end,
            "anchor": "ab" * 32,
            "eof": True,
            "read_at": (START + 34) * 1000,
            "skipped": 0,
            "events": events,
            **extra,
        }

    step("events", 34, packet(0, 900, first))
    step("events", 35, packet(0, 900, first))
    step("events", 36, packet(900, 1800, second), "a" * 32)
    step("forget", 37, {4151: 1, 12627: 1})
    step(
        "events",
        38,
        packet(1800, 1900, [{"type": "logout", "t": (START + 27) * 1000 + 1}]),
        "a" * 32,
    )
    step("events", 39, packet(0, 20, [{"type": "login", "t": START * 1000 + 2}]), "b" * 32)
    step("events", 40, packet(0, 300, [], base={"offset": 0, "anchor": ""}), "a" * 32)
    step("unforget", 41, [4151, (START + 27) * 1000 + 1])
    step("rebuild", 42, None)
    step("summary", 42, "Europe/Tallinn")
    step("report", 42, "Europe/Tallinn")
    step("gaps", 42, None)
    step("sql", 42, f"INSERT INTO latest VALUES (13190,11500000,{START},NULL,NULL,{START})")
    for i in [1, 2]:
        ts = START - i * 300
        step(
            "sql",
            42,
            f"INSERT INTO fetch_log VALUES ('5m',{ts},{ts + 300},200,900,0)",
        )
    step("sql", 42, f"INSERT INTO bucket_5m VALUES ({START - 600},4151,120.4,100,103.1,100)")
    step("watch", 42, 4151)
    step("panels", 42, None)
    step("bootstrap", 25_200, None)
    step("membership", 42, "Europe/Tallinn")
    sell = dict(
        panel="sell",
        slot=None,
        item_id=4151,
        price=119,
        qty=1,
        verdict="sell",
        action="list",
        record={"ask": 121.0001},
    )
    for t in [43, 45, 103, 1099]:
        step("sell", t, [sell])
    step("sell", 1100, [sell | dict(price=120)])

    hashes = table_hashes(conn, TABLES)
    Path(__file__).with_name("replay.json").write_text(
        json.dumps(
            {"steps": steps, "hashes": hashes, "batches": batch_hashes()}, separators=(",", ":")
        )
        + "\n"
    )
    conn.close()


if __name__ == "__main__":
    main()
