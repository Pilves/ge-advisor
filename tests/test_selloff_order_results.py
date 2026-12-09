import json

import pytest

pytest.importorskip("pandas")

from ml.selloff_order_results import HORIZON_S as H
from ml.selloff_order_results import SCENARIOS, VERSION, offers, results

TS = 1800000000
A, B = "onset_watch", "onset_baseline_watch"


def _write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(value))


def _order(ts, item, a, b, limit):
    ref = item * 1000
    bid, ask, qty = offers(ref, limit)
    return {
        A: a,
        B: b,
        "item_id": item,
        "reference_gp": ref,
        "tax_exempt": False,
        "order_version": VERSION,
        "order_as_of": ts - 90,
        "bid": bid,
        "ask": ask,
        "qty": qty,
        "buy_limit": limit,
        "limit_updated_at": ts - 100 if limit else None,
        "history": [],
    }


def _forecast(root, ts, orders):
    _write(
        root / "forecasts" / f"{ts}.json",
        {
            "as_of": ts,
            "revision": "rev",
            "issued_at": ts - 80,
            "eligible_count": len(orders),
            "rows": orders,
        },
    )


def _settled(root, ts, orders, settled_at):
    rows = []
    for order in orders:
        # Item 1 sells two units at net 980 GP, retains two bought at 970.
        full = order["item_id"] == 1
        for hours, touch in SCENARIOS:
            if ts + hours * 3600 + 15 > settled_at:
                continue
            row = {k: v for k, v in order.items() if k != "history"}
            rows.append(
                row
                | {
                    "ts": ts,
                    "hours": hours,
                    "touch": touch,
                    "status": "simulated",
                    "bought": 4 if full else 0,
                    "sold_at_ask": 2 if full else 0,
                    "liquidated": 0,
                    "inventory": 2 if full else 0,
                    "net_cash_flow_gp": -1920 if full else 0,
                    "realized_matched_gp": 20 if full else 0,
                    "uncertain_active_buckets": 0,
                    "pnl_lower_gp": -1920 if full else 0,
                    "pnl_upper_gp": 40 if full else 0,
                    "strict_pnl_gp": None if full else 0,
                }
            )
    _write(root / "execution" / f"{ts}.json", {"as_of": ts, "graded_at": settled_at, "rows": rows})


def _spec(root, n):
    _write(
        root / "trial.json",
        {
            "start": TS,
            "end": TS + n * H,
            "revision": "rev",
            "primary_policies": [A, B],
            "secondary_policy": "archive_item_watch",
        },
    )


def test_mature_schedule_shared_uncertain_pick_misses_and_inventory(tmp_path):
    _spec(tmp_path, 4)
    orders = [_order(TS, 1, True, False, 10), _order(TS, 2, False, True, 10)]
    _forecast(tmp_path, TS, orders)
    _settled(tmp_path, TS, orders, TS + 7 * 3600)
    _forecast(tmp_path, TS + H, [_order(TS + H, 1, True, True, None)])
    _forecast(tmp_path, TS + 2 * H, [])
    report = results(tmp_path, now=TS + 9 * 3600)
    assert report["scheduled"] == 4
    assert len(report["scenarios"]) == 4
    for row in report["scenarios"]:
        assert (row["matured_scheduled"], row["no_scoreable"], row["missed"], row["issued"]) == (
            4,
            1,
            1,
            2,
        )
        model = row[A]
        assert (model["sized"], model["unsized"], model["awaiting_settlement"]) == (1, 1, 1)
        assert model["proxy_locked_inventory_cost_gp_on_settled_sized"] == 1940
        assert model["proxy_cash_gp_on_settled_sized"] == -1920
        assert model["proxy_matched_gp_per_scheduled_opportunity"] is None
        gain = row["paired_delta"]
        assert gain["conditional_gp_per_scheduled_opportunity_bounds"] == [-480, 10]
        assert gain["proxy_matched_gp_per_scheduled_opportunity"] == 5
        assert gain["unavailable_proxy_clocks"] == 0 and gain["shared"] == 1


def test_partial_settlement_read_as_of_and_awaiting_unique_orders(tmp_path):
    _spec(tmp_path, 1)
    orders = [_order(TS, 1, True, False, 10), _order(TS, 2, False, True, 10)]
    _forecast(tmp_path, TS, orders)
    _settled(tmp_path, TS, orders, TS + 2 * 3600 + 40)
    before = results(tmp_path, now=TS + 2 * 3600 + 39)["scenarios"]
    assert before[0]["paired_delta"]["proxy_matched_gp_per_scheduled_opportunity"] is None
    assert before[0][A]["awaiting_settlement"] == 1
    assert before[2]["matured_scheduled"] == 0
    assert before[2]["paired_delta"]["conditional_gp_per_scheduled_opportunity_bounds"] is None
    after = results(tmp_path, now=TS + 7 * 3600)["scenarios"]
    assert after[0]["paired_delta"]["proxy_matched_gp_per_scheduled_opportunity"] == 20
    assert after[2]["matured_scheduled"] == 1 and after[2][A]["awaiting_settlement"] == 1


@pytest.mark.parametrize("mutation", ["qty", "pnl", "duplicate", "missing", "inventory"])
def test_rejects_corrupted_or_unmatched_execution_rows(tmp_path, mutation):
    _spec(tmp_path, 1)
    orders = [_order(TS, 1, True, True, 10)]
    _forecast(tmp_path, TS, orders)
    _settled(tmp_path, TS, orders, TS + 7 * 3600)
    path = tmp_path / "execution" / f"{TS}.json"
    obj = json.loads(path.read_bytes())
    if mutation == "qty":
        obj["rows"][0]["qty"] += 1
    elif mutation == "pnl":
        obj["rows"][0]["pnl_upper_gp"] = 10**9
    elif mutation == "duplicate":
        obj["rows"].append(obj["rows"][0])
    elif mutation == "missing":
        obj["rows"].pop()
    else:
        obj["rows"][0]["inventory"] += 1
    _write(path, obj)
    with pytest.raises(ValueError):
        results(tmp_path, now=TS + 8 * 3600)


def test_settled_unsized_diff_is_not_a_proxy_zero(tmp_path):
    _spec(tmp_path, 1)
    orders = [_order(TS, 1, True, False, None), _order(TS, 2, False, True, 10)]
    _forecast(tmp_path, TS, orders)
    _settled(tmp_path, TS, orders, TS + 7 * 3600)
    path = tmp_path / "execution" / f"{TS}.json"
    obj = json.loads(path.read_bytes())
    for r in obj["rows"]:
        if r["item_id"] == 1:
            cap = 2_500_000 // r["bid"]
            r.update(
                status="unsized",
                bought=None,
                inventory=None,
                realized_matched_gp=None,
                net_cash_flow_gp=None,
                strict_pnl_gp=None,
                pnl_lower_gp=-cap * 970,
                pnl_upper_gp=cap * 10,
                sold_at_ask=None,
                liquidated=None,
                uncertain_active_buckets=None,
            )
    _write(path, obj)
    case = results(tmp_path, now=TS + 8 * 3600)["scenarios"][0]
    assert case[A]["settled"] == 1 and case[A]["settled_sized"] == 0
    assert case["paired_delta"]["proxy_matched_gp_per_scheduled_opportunity"] is None
    assert case["paired_delta"]["conditional_total_gp_bounds"] == [
        -(2_500_000 // 970) * 970,
        (2_500_000 // 970) * 10,
    ]


def test_no_cash_for_one_unit_guarantees_zero_even_without_settlement(tmp_path):
    _spec(tmp_path, 1)
    orders = [_order(TS, 3000, True, False, None), _order(TS, 4000, False, True, 10)]
    _forecast(tmp_path, TS, orders)
    case = results(tmp_path, now=TS + 8 * 3600)["scenarios"][0]
    assert case[A]["unsized"] == 1 and case[B]["sized"] == 1
    assert case["paired_delta"]["conditional_total_gp_bounds"] == [0, 0]
    assert case["paired_delta"]["proxy_matched_gp_per_scheduled_opportunity"] == 0
