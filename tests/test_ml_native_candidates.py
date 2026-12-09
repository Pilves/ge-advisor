import csv
import hashlib
import json
from contextlib import closing
from dataclasses import replace

import pytest
from test_max_order_plan import ctx_for, offer

from ge_advisor import db, screener
from ge_advisor.config import Config
from ge_advisor.engine import max_order
from ge_advisor.engine.model import Params

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import native_candidates as candidates  # noqa: E402


def native_plan(count, params, ctx):
    offers = [
        offer(5, 75, qty=2, limit=17),
        offer(4, 75, group=999),
        offer(3, 100, group=999),
        offer(1, -1),
        replace(offer(2, 1000), passed=False),
    ]
    return max_order.plan(offers[:count], params, ctx, slots=1)[0]


def test_rank_one_matches_production_and_alternatives_use_their_own_single_slot_quantity():
    params, ctx = Params(), ctx_for(800_000, 1)
    ranked = native_plan(5, params, ctx)
    (first,) = [c for c in ranked if c.selected]
    row = {"ts": ctx.now, "status": "order", **{k: getattr(first, k) for k in candidates.TERMS}}
    tickets = candidates.alternatives(row, ranked, params, ctx, None)
    assert [(c["item_id"], c["qty"]) for c in tickets] == [(3, 800), (4, 800), (5, 17)]
    assert [c["rank"] for c in tickets] == [1, 2, 3]
    assert candidates.alternatives(row, ranked, params, ctx, 2) == tickets[:2]
    with pytest.raises(ValueError, match="First candidate"):
        candidates.alternatives(row | {"qty": 999}, ranked, params, ctx, 1)


def test_export_respects_receipts_and_retains_unsupported_clocks(tmp_path, monkeypatch):
    t = Config().model_epoch + 3 * 3600
    source = tmp_path / "public-inputs.db"
    with closing(db.connect(source)) as c:
        db.migrate(c)
        db.upsert_items(c, [(2, "A", False, 100, None, None, 5)], t)
        for i in range(3):
            tick = t + i * 3600 - 900
            # At each issue the newly arrived row is unavailable until the following clock.
            db.upsert_buckets(c, "5m", tick, [(2, 102, 50, 100, 50)])
            db.record_fetch(c, "5m", tick, t + i * 3600, 200, 10)

    def screen(conn, ts, cfg, params, ctx, mode):
        assert mode == "session" and ctx.slots == 1
        (n,) = conn.execute("SELECT count(*) FROM bucket_5m").fetchone()
        assert n == (ts - t) // 3600
        assert conn.execute("SELECT max(fetched_at) FROM fetch_log").fetchone()[0] < ts
        return native_plan(n, params, ctx), {"passed": n}

    monkeypatch.setattr(screener, "run_screen", screen)
    out = tmp_path / "export"
    manifest = candidates.export(t, t + 3 * 3600, source, [], out)
    assert [r["exported"] for r in manifest["clocks"]] == [0, 1, 2]
    assert manifest["clocks"][0]["status"] == "no_dated_catalogue"
    with (out / "native-candidates.csv").open() as src:
        rows = list(csv.DictReader(src))
    assert [int(row["rank"]) for row in rows] == [1, 1, 2]
    assert (
        manifest["candidates_sha256"]
        == hashlib.sha256((out / "native-candidates.csv").read_bytes()).hexdigest()
    )
    with pytest.raises(ValueError, match="already cover"):
        candidates.export(t, t + 4 * 3600, source, [], out)


def test_provenance_checks_the_independent_ticket_and_manifest_hashes(tmp_path):
    market = tmp_path / "market"
    catalogue = tmp_path / "catalogue"
    market.write_bytes(b"A")
    catalogue.write_bytes(b"B")
    reference = tmp_path / "native.json"
    prior = [
        {"ts": 1, "status": "abstained", "passed": 0},
        {"ts": 2, "status": "order", "item_id": 5, "bid": 100, "ask": 112, "qty": 17},
    ]
    reference.write_text(json.dumps(prior))
    incoming = [r | {"exported": i} for i, r in enumerate(prior)]
    manifest = candidates.provenance(market, [catalogue], incoming, reference)
    assert manifest["source_sha256"] == {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [market, catalogue]
    }
    assert manifest["native_reference"]["compared_clocks"] == 2
    assert manifest["native_reference"]["identical_orders"] == 1
    assert manifest["native_reference"]["identical_original_rows"] == 2
    assert manifest["status_counts"] == {"abstained": 1, "order": 1}
    incoming[1]["qty"] += 1
    with pytest.raises(ValueError, match="Independent native reference differs"):
        candidates.provenance(market, [catalogue], incoming, reference)


def test_more_than_ten_catalogue_vintages_keep_distinct_ticks_and_exact_receipt_cutoff(
    tmp_path, monkeypatch
):
    t = Config().model_epoch + 3 * 3600
    sources = []
    for index in range(13):
        p = tmp_path / f"released-{index}.db"
        with closing(db.connect(p)) as c:
            db.migrate(c)
            db.upsert_items(
                c, [(2, "Test item", False, 100 + index, None, None, 5)], t - 100 + index
            )
            price = 1250 + index
            c.execute(
                "INSERT INTO latest(item_id,high,high_time,low,low_time,fetched_at) "
                "VALUES(?, ?, ?, ?, ?, ?)",
                (2, price, t - 100, price - 5, t - 100, t - 12 + index),
            )
            db.record_fetch(c, "5m", t - 300, t + 15, 200, 1)
            c.commit()
        sources.append(p)

    def screen(conn, ts, cfg, params, ctx, mode):
        # All dated catalogues are eligible. The final item tick arrived at exact issue.
        assert conn.execute("SELECT buy_limit FROM items WHERE item_id=2").fetchone()[0] == 112
        assert conn.execute("SELECT high FROM latest WHERE item_id=2").fetchone()[0] == 1261
        return [], {"passed": 0}

    monkeypatch.setattr(screener, "run_screen", screen)
    report = candidates.export(t, t + 3600, sources[-1], sources[:-1], tmp_path / "many")
    assert report["clocks"][0]["status"] == "abstained"


@pytest.mark.parametrize("capital", [2_500_000, 12_500_000])
def test_replay_uses_the_chosen_fundable_balance_in_the_engine(tmp_path, monkeypatch, capital):
    source = tmp_path / "quotes.db"
    ts = Config().model_epoch + 3600
    with closing(db.connect(source)) as conn:
        db.migrate(conn)
        db.upsert_items(conn, [(2, "A", False, 100, None, None, 5)], ts - 1)

    calls = []

    def screen(conn, now, cfg, params, ctx, *, mode):
        calls.append((ctx.bankroll, ctx.liquid, ctx.slots))
        return [], {"passed": 0}

    monkeypatch.setattr(screener, "run_screen", screen)
    stage = tmp_path / "stage"
    stage.mkdir()
    settings = {"capital": capital} if capital != 2_500_000 else {}
    candidates.replay([ts], source, [], stage, **settings)
    assert calls == [(capital, capital, 1)]
