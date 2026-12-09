"""Settlement uses issue-time choices, funded prints, and independent official-feed clocks."""

import json
import sqlite3
from contextlib import closing

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ge_advisor import db  # noqa: E402
from ge_advisor.config import Config  # noqa: E402
from ge_advisor.engine.shadow import FIVE_KNOWN_S, HOUR_KNOWN_S  # noqa: E402
from ml import hourly_regime as h  # noqa: E402
from ml import technical_settlement as settle  # noqa: E402
from ml.selloff_order_trial import snapshot_orders  # noqa: E402

T = h.EPOCH + 3 * h.DAY
IDS = (990001, 990002, 990003)
PRICES = (2000, 2100, 3000)


def sealed(tmp_path, *, prices=PRICES, limits=(4, 4, 4), picked=None):
    market = tmp_path / "market.db"
    db.initialize_storage(Config(db_path=market))
    with closing(sqlite3.connect(market)) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        db.upsert_items(
            conn,
            [
                (item, str(item), 1, limit, None, None, None)
                for item, limit in zip(IDS, limits, strict=True)
            ],
            updated_at=T - h.HOUR,
        )
    chosen = [0] * (len(settle.ARMS) - 1) + [2] if picked is None else picked
    rows = []
    for j, (item, p) in enumerate(zip(IDS, prices, strict=True)):
        # The second item's probability is highest. The seal deliberately picks other items.
        row = {"ts": T, "item_id": item, "reference_gp": p}
        for arm, ix in zip(settle.ARMS, chosen, strict=True):
            row[arm] = [0.2, 0.9, 0.1][j]
            row[arm + "_watch"] = ix == j
        rows.append(row)
    picks = [
        {k: v for k, v in r.items() if k in {"item_id", "reference_gp", *settle.WATCHES}}
        for r in rows
        if any(r[w] for w in settle.WATCHES)
    ]
    cutoff = T - 110
    orders = snapshot_orders(market, T, picks, now=cutoff)
    record = {
        "issue": T,
        "model": "hourly-technical-signals-v1",
        "input_receipts_before": cutoff,
        "generated_at": T - 100,
        "issued_at": T - 80,
        "rows": rows,
        "orders": orders,
    }
    path = tmp_path / "sealed.json"
    path.write_text(json.dumps(record))
    return market, path


def test_matches_hourly_decision_and_keeps_original_reference_and_watch_union(tmp_path):
    path, forecast = sealed(tmp_path)
    low = np.tile(PRICES, (16, 1)).astype(float)
    low[12, 1] = 1950  # A drop in the first blind bar prevents a positive label.
    low[13, 2] = np.nan  # C's second blind bar is unknown.
    low[14, :] = np.array(PRICES) * 0.97  # Exact 3% inclusive crossing in the first target.
    vol = np.where(np.isfinite(low), 100, 0)
    tape = (np.array(IDS), low, vol, low + 5, vol, np.ones(16, bool))
    expected = h.at_decision(tape, {"first": T - 13 * h.HOUR}, 13).set_index("item_id")
    with closing(sqlite3.connect(path)) as conn:
        for k in range(12, 16):
            ts = T + (k - 13) * h.HOUR
            # The unfunded price is attractive but must not turn an unknown into a hit.
            items = [
                (i, p + 5 if np.isfinite(p) else 3005, 100, p if np.isfinite(p) else 1, int(v))
                for i, p, v in zip(IDS, low[k], vol[k], strict=True)
            ]
            db.upsert_buckets(conn, "1h", ts, items, fetched_at=ts + HOUR_KNOWN_S)
        db.upsert_buckets(
            conn, "1h", T - 2 * h.HOUR, [(IDS[0], 105, 70, 100, 70)], fetched_at=T + 3 * h.HOUR + 1
        )
        with conn:
            conn.execute("UPDATE items SET buy_limit=5000,updated_at=?", (T + 1,))
    report = settle.settle(path, forecast)
    assert report["warning_window"]["valid_market_buckets"] == 4
    assert report["warning"]["candidates"] == 3 and report["warning"]["complete"] == 2
    assert report["warning"]["events"] == 1
    assert {w["item_id"] for w in report["watches"]} == {IDS[0], IDS[2]}
    for watch in report["watches"]:
        original = expected.loc[watch["item_id"]]
        label = original.label if np.isfinite(original.label) else None
        assert watch["reference_gp"] == original.reference_gp
        assert (watch["label"], watch["hit_lower"], watch["hit_upper"]) == (
            label,
            original.hit_lower,
            original.hit_upper,
        )
    assert expected.loc[IDS[1], "label"] == 0
    assert all(t["qty"] == 4 for t in report["paper_trades"])
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_two_hour_ticket_matures_before_hourly_warning_and_six_hour_ticket(tmp_path):
    path, forecast = sealed(tmp_path)
    with closing(sqlite3.connect(path)) as conn:
        for k in range(24):
            ts = T + 300 * k
            db.upsert_buckets(conn, "5m", ts, [(IDS[0], 2000, 200, 1940, 200)], fetched_at=ts + 314)
        db.record_fetch(conn, "1h", T + 8 * h.HOUR, T + h.DAY, 500, 200)
        assert all(r["status"] == "pending" for r in settle.settle(path, forecast)["paper_trades"])
        # The final sale bar's receipt reaches the exact publication allowance.
        db.record_fetch(conn, "5m", T + 23 * 300, T + 23 * 300 + FIVE_KNOWN_S, 200, 1)
        result = settle.settle(path, forecast)
        assert result["warning"] is None and result["warning_window"]["status"] == "pending"
        tickets = [r for r in result["paper_trades"] if r["item_id"] == IDS[0]]
        assert [o["status"] for o in tickets] == ["pending", "pending", "simulated"]
        assert tickets[-1]["qty"] == tickets[-1]["bought"] == 4
        assert tickets[-1]["valid_market_buckets"] == 24 and tickets[-1]["strict_pnl_gp"] == 80
        final = T + 2 * h.HOUR
        db.upsert_buckets(
            conn, "1h", final, [(IDS[0], 2050, 1, 1900, 1)], fetched_at=final + h.HOUR + 1
        )
        assert settle.settle(path, forecast)["warning"] is None
        # An empty official market response supplies elapsed time, never a funded price.
        db.record_fetch(conn, "5m", T + 3 * h.HOUR, final + HOUR_KNOWN_S, 200, 0)
        result = settle.settle(path, forecast)
        assert result["warning_window"] == {
            "status": "settled",
            "matures_at": final + HOUR_KNOWN_S,
            "valid_market_buckets": 1,
        }
        assert result["warning"]["complete"] == 0


def test_outage_unsized_and_no_cash_use_distinct_statuses_and_valid_bounds(tmp_path):
    prices = (2000, 2100, 100_000_000)
    path, forecast = sealed(
        tmp_path, prices=prices, limits=(4, None, 4), picked=[0, 1, 2, 0, 1, 2, 0]
    )
    with closing(sqlite3.connect(path)) as conn:
        # The hourly feed proves the exit elapsed while the entire five-minute feed was missing.
        gate = T + 6 * h.HOUR + FIVE_KNOWN_S - 300
        db.record_fetch(conn, "1h", T + 5 * h.HOUR, gate, 200, 0)
        result = settle.settle(path, forecast)
        assert result["warning_window"]["status"] == "no_market_window"
        assert result["warning"]["events"] == result["warning"]["complete"] == 0
        assert all(w["label"] is None and w["hit_upper"] == 1 for w in result["watches"])
        trades = [o for o in result["paper_trades"] if o["bid_h"] == 3 and o["touch"] == 0.5]
        sized, unsized, unaffordable = sorted(trades, key=lambda r: r["item_id"])
        assert sized["status"] == "no_market_window" and sized["valid_market_buckets"] == 0
        assert sized["bought"] is None and sized["pnl_lower_gp"] == -4 * 1940
        assert unsized["status"] == "unsized" and unsized["net_cash_flow_gp"] is None
        assert unsized["pnl_lower_gp"] < 0 < unsized["pnl_upper_gp"]
        assert unaffordable["status"] == "abstained" and unaffordable["strict_pnl_gp"] == 0
        assert unaffordable["occupied_minutes"] == unaffordable["bought"] == 0
        db.upsert_buckets(conn, "5m", T + 300, [(IDS[1], 2100, 5, 2090, 3)], fetched_at=T + 615)
        result = settle.settle(path, forecast)
    sized = next(r for r in result["paper_trades"] if r["item_id"] == IDS[0])
    assert sized["status"] == "no_item_prints" and sized["item_price_buckets"] == 0
    assert sized["valid_market_buckets"] == 1 and sized["realized_matched_gp"] is None


@pytest.fixture(scope="module")
def valid_forecast(tmp_path_factory):
    _, forecast = sealed(tmp_path_factory.mktemp("settlement-record"))
    return forecast.read_text()


@pytest.mark.parametrize(
    "change",
    [
        "omitted",
        "repeat",
        "order_ts",
        "order_as_of",
        "order_version",
        "reference_gp",
        "flags",
        "size",
        "latest_limit",
    ],
)
def test_rejects_mismatched_or_duplicated_sealed_terms(valid_forecast, change):
    record = json.loads(valid_forecast)
    order = record["orders"][0]
    if change == "omitted":
        record["orders"].pop()
    elif change == "repeat":
        record["orders"][-1] = order
    elif change == "flags":
        order["item_watch"] = not order["item_watch"]
    elif change == "size":
        order["qty"] += 1
    elif change == "latest_limit":
        order["limit_updated_at"] = record["input_receipts_before"]
    else:
        order[change] = "wrong"
    with pytest.raises(ValueError, match="sealed|watch|terms"):
        settle.sealed_rows(record)


def test_orphaned_and_early_receipts_remain_unknown_after_horizon_matures(tmp_path):
    path, forecast = sealed(tmp_path)
    with closing(sqlite3.connect(path)) as conn:
        for k in range(-1, 3):
            ts = T + k * h.HOUR
            low = 1900 if k > 0 else 2000
            db.upsert_buckets(conn, "1h", ts, [(IDS[0], 2000, 1, low, 1)])
            if k == 1:
                # A raw target print without a successful official receipt supplies no label.
                continue
            when = ts + h.HOUR - 1 if k == 2 else ts + HOUR_KNOWN_S
            db.record_fetch(conn, "1h", ts, when, 200, 1)
        db.record_fetch(conn, "5m", T + 4 * h.HOUR, T + 4 * h.HOUR + FIVE_KNOWN_S, 200, 0)
    result = settle.settle(path, forecast)
    watch = next(w for w in result["watches"] if w["item_id"] == IDS[0])
    assert result["warning_window"]["valid_market_buckets"] == 2
    assert (watch["label"], watch["hit_lower"], watch["hit_upper"]) == (None, 0, 1)
