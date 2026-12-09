"""One plan response uses one account/market read snapshot despite concurrent bridge writes."""

from contextlib import closing

import pytest
import test_engine_score as fixture
import test_web_trade_log as t
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import db, ge_bridge, screener
from ge_advisor.config import Config
from ge_advisor.web import trade_log
from ge_advisor.web.app import create_app

NOW = fixture.NOW


def observation(at, cash, occupied=False):
    slots = [
        dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for i in range(8)
    ]
    if occupied:
        slots[0].update(state="BUYING", item_id=9999, price=1, qty=1)
    return dict(
        saved_at=at,
        logged_in=True,
        bank_seen=at,
        bank_loaded=True,
        inventory_loaded=True,
        ge_loaded=True,
        bank_cash=0,
        inventory_cash=cash,
        slots=slots,
    )


@pytest.mark.parametrize("path", ["/flip", "/flip/section/overnight", "/items/1"])
def test_concurrent_bridge_update_cannot_mix_old_budget_with_new_capacity(
    tmp_path, monkeypatch, path
):
    cfg = Config(db_path=tmp_path / "snapshot.db", model_epoch=0)
    with closing(seed_connection(cfg)) as conn:
        db.migrate(conn)
        db.upsert_items(conn, [(1, "Thing", False, 250, None, None, 1)], NOW)
        item = fixture.make_item()
        for period, buckets in (("5m", item.recent), ("1h", item.baseline)):
            for b in buckets:
                db.upsert_buckets(
                    conn,
                    period,
                    b.ts,
                    [(1, b.avg_high, b.high_vol, b.avg_low, b.low_vol)],
                    fetched_at=NOW - 1,
                )
        ge_bridge.save(conn, observation(NOW - 1, 14000000), NOW - 1)
    original_context, original_screen = trade_log.screen_context, screener.run_screen
    wrote = False
    reads = []

    def context_then_writer(reader, *args, **kwargs):
        nonlocal wrote
        context = original_context(reader, *args, **kwargs)
        if not wrote:
            with closing(db.account_connection(cfg)) as writer:
                ge_bridge.save(writer, observation(NOW, 0, True), NOW)
                with writer:
                    writer.execute("INSERT INTO watchlist(item_id,created_at) VALUES(1,?)", (NOW,))
            wrote = True
        return context

    def inspect_screen(conn, now, cfg, params, ctx, *args, **kwargs):
        observed = ge_bridge.load(conn, now)
        result = original_screen(conn, now, cfg, params, ctx, *args, **kwargs)
        reads.append(
            (
                ctx.liquid,
                observed["inventory_cash"],
                screener.free_slots(conn, params, now),
                result[0],
            )
        )
        return result

    monkeypatch.setattr(trade_log, "screen_context", context_then_writer)
    monkeypatch.setattr(screener, "run_screen", inspect_screen)
    monkeypatch.setattr(screener, "_cached", None)
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        first = client.get(path)
        assert first.status_code == 200
        assert reads[0][:3] == (14000000, 14000000, 8)
        if path == "/flip":
            assert any(
                c.selected for c in reads[0][3]
            )  # Real engine found a plan from this snapshot.
        if path.startswith("/items"):
            assert "Add to watchlist" in first.text and "Remove from watchlist" not in first.text
        elif path == "/flip":
            assert t.strip(first.text) == {
                "budget-source": "live",
                "budget": "14000000",
                "slots": "8",
            }
        second = client.get(path)
        assert second.status_code == 200
        assert reads[1][:3] == (0, 0, 7)
        assert not any(c.selected for c in reads[1][3])
        if path.startswith("/items"):
            assert "Remove from watchlist" in second.text
        elif path == "/flip":
            assert t.strip(second.text) == {"budget-source": "live", "budget": "0", "slots": "7"}
