"""Daytime exit evidence in real Buy now page/fragment responses during recalculation."""

from contextlib import closing
from threading import Event

import pytest
import test_web_trade_log as web
from fastapi.testclient import TestClient
from store_fixture import seed_connection

from ge_advisor import db, ge_bridge
from ge_advisor.web.app import create_app
from ge_advisor.web.render_cache import Policy


@pytest.mark.parametrize("change", ["clock", "new_market", "unrelated"])
def test_cached_day_quote_requires_two_current_after_tax_sales(tmp_path, set_params, change):
    cfg = web.make_cfg(tmp_path / "market.db")
    # Now falls one second before an interval's evidence will stop supporting the funded Whip.
    clock = web.Clock(web.T + 299)
    set_params(bid_experiment=False)
    with closing(seed_connection(cfg)) as conn:
        web.seed_market(conn)
        # Another qualified item retains a valid exit, including through this clock boundary.
        db.upsert_items(
            conn, [(web.DAGGER, "Bronze dagger", False, 125, None, None, 10)], web.T - 20
        )
        for table in ("bucket_5m", "bucket_1h"):
            conn.execute(
                f"INSERT INTO {table} (ts,item_id,avg_high,high_vol,avg_low,low_vol) "
                f"SELECT ts,?,avg_high,high_vol,avg_low,low_vol FROM {table} WHERE item_id=?",
                (web.DAGGER, web.WHIP),
            )
        conn.commit()
        if change in ("clock", "new_market"):
            # Two higher prints and one losing print initially. When one higher print falls
            # out, the remaining median fails even though the last high is profitable.
            for t, h in ((web.T - 900, 1100), (web.T - 600, 800), (web.T - 300, 1100)):
                db.upsert_buckets(conn, "5m", t, [(web.WHIP, h, 400, 1000, 400)])
        ge_bridge.save(conn, web.bridge_snapshot(clock.now - 1), clock.now)
    app = create_app(
        cfg,
        run_ingest=False,
        clock=clock,
        render_policy=Policy(warm=True, max_age_s=60, wait_s=0.01),
    )
    with TestClient(app) as client, closing(seed_connection(cfg)) as c:
        initial = client.get("/flip").text
        assert web.row(initial, "plan", web.WHIP) and web.row(initial, "plan", web.DAGGER)
        if change != "unrelated":
            assert f'id="plan-{web.WHIP}" data-exit-until="{web.T + 301}"' in initial
        entered, release = Event(), Event()

        def block():
            entered.set()
            assert release.wait(15)

        blocked = app.state.render_cache.run(block)
        try:
            assert entered.wait(5)
            if change == "clock":
                clock.now = web.T + 301
            else:
                # A new complete, causal public receipt arrives while both quotes are cached.
                clock.now = web.T + 300
                db.upsert_buckets(
                    c,
                    "5m",
                    web.T,
                    [
                        (web.WHIP, 700 if change == "new_market" else 1100, 400, 1000, 400),
                        (web.DAGGER, 1100, 400, 1000, 400),
                    ],
                )
                db.record_fetch(c, "5m", web.T, clock.now, 200, 1500)
            full = client.get("/flip").text
            fragment = client.get("/flip/section/buy", headers=web.HX)
            assert web.row(full, "plan", web.DAGGER)
            if change == "unrelated":
                assert web.row(full, "plan", web.WHIP)
            else:
                assert web.row(full, "plan", web.WHIP) is None
                assert fragment.status_code == 200
                assert web.row(fragment.text, "plan", web.DAGGER)
                assert web.row(fragment.text, "plan", web.WHIP) is None
                assert 'data-buy-quotes-verified="1"' in fragment.text
        finally:
            release.set()
            blocked.result(timeout=10)
        fresh = client.get("/flip/section/buy?wait=1")
        assert bool(web.row(fresh.text, "plan", web.WHIP)) == (change == "unrelated")
