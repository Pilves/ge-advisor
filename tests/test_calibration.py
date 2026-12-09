import sqlite3

import pytest

from ge_advisor import calibration, db, ge_bridge, offer_ledger
from ge_advisor.config import Config

N = calibration.CAPTURE_MIN_OFFERS
S = calibration.CAPTURE_PRIOR_STRENGTH


def shrunk(observed, offers=N, prior=0.05):
    return (observed * offers + S * prior) / (offers + S)


@pytest.fixture
def calibration_db(tmp_path):
    cfg = Config(db_path=tmp_path / "calibration.db", model_epoch=0)
    conn = db.connect(cfg.db_path)
    db.migrate(conn)
    db.upsert_buckets(conn, "1h", 3600, [(1, 120.0, 100, 100.0, 100)])
    for ts in range(7200, 10800, 300):
        db.upsert_buckets(conn, "5m", ts, [(1, 120.0, 100, 100.0, 100)])
        db.record_fetch(conn, "5m", ts, ts + 300, 200, 100)
    yield conn, cfg
    conn.close()


def test_bridge_capture_keeps_sides_separate_and_uses_the_slower_side(calibration_db, monkeypatch):
    conn, cfg = calibration_db

    def samples(side, filled, crossing, count=N):
        return [
            dict(item_id=1, tier=0, side=side, filled=filled, crossing=crossing, open=(filled == 0))
            for _ in range(count)
        ]

    observed = samples("buy", 80, 100) + samples("sell", 0, 100)
    observed += samples("sell", 200, 100, 1)
    monkeypatch.setattr(offer_ledger, "resting_capture_samples", lambda *a, **kw: observed)
    tier = calibration.capture_estimates(conn, 10800, cfg, 0.05, 0.7)[1][0]
    assert tier["sides"]["buy"]["estimate"] == pytest.approx(shrunk(0.8))
    assert tier["sides"]["sell"]["estimate"] == pytest.approx(shrunk(0))
    assert tier["estimate"] == tier["sides"]["sell"]["estimate"]
    assert tier["sides"]["sell"]["unexplained"] == 1 and tier["open_offers"] == N
    assert tier["kappa"] == 0.7 and tier["observed_kappa"] is None


def test_bands_use_absolute_hourly_volume_on_the_thinner_side(tmp_path):
    cfg = Config(db_path=tmp_path / "bands.db", model_epoch=0)
    conn = db.connect(cfg.db_path)
    db.migrate(conn)
    # Two observed hours; item 5 trades only in the first, so its quiet hour counts as zero.
    hourly = {1: (999, 5_000), 2: (1_000, 1_000), 3: (19_999, 30_000), 4: (20_000, 20_000)}
    for ts in (3600, 7200):
        db.upsert_buckets(
            conn,
            "1h",
            ts,
            [(item, 120.0, high, 100.0, low) for item, (high, low) in hourly.items()]
            + ([(5, 120.0, 30_000, 100.0, 30_000)] if ts == 3600 else []),
        )
    tiers = calibration.liquidity_tiers(conn, 7200 + 3600, cfg)
    assert tiers == {1: 0, 2: 1, 3: 1, 4: 2, 5: 1}
    conn.close()


def test_bands_are_kept_while_they_would_read_the_same_hours(tmp_path, monkeypatch):
    cfg = Config(db_path=tmp_path / "bands.db", model_epoch=0)
    conn = db.connect(cfg.db_path)
    db.migrate(conn)
    h = 3600
    base = 10 * 86400

    def hour(ts, vol):
        db.upsert_buckets(conn, "1h", ts, [(1, 120.0, vol, 100.0, vol)], fetched_at=ts + h + 30)

    for ts in range(base - 7 * 86400, base, h):
        hour(ts, 1_500)
    reads = []
    real = conn.execute

    class Spy:  # count the band query itself
        def __getattr__(self, name):
            return getattr(conn, name)

        def execute(self, sql, *args):
            if "GROUP BY item_id" in sql:
                reads.append(sql)
            return real(sql, *args)

    spy = Spy()
    first = calibration.liquidity_tiers(spy, base + 60, cfg)
    # Later in the same hour: the same closed hours, no new fetch, so no new read.
    assert calibration.liquidity_tiers(spy, base + 3000, cfg) == first == {1: 1}
    assert len(reads) == 1
    # The hour's bucket arrives: fetch_log changes, so the bands are read again.
    hour(base, 30_000)
    assert calibration.liquidity_tiers(spy, base + h + 60, cfg) == {1: 1}
    assert len(reads) == 2
    # A revised bucket inside the window changes fetch_log too, and with it the bands.
    for ts in range(base - 7 * 86400 + h, base + h, h):
        db.upsert_buckets(conn, "1h", ts, [(1, 120.0, 25_000, 100.0, 25_000)],
                          fetched_at=base + 2 * h, repolled=True)  # fmt: skip
    assert calibration.liquidity_tiers(spy, base + h + 120, cfg) == {1: 2}
    assert len(reads) == 3
    # Whatever is kept, the answer equals an uncached read at the same moment.
    monkeypatch.setattr(calibration, "_tiers", None)
    assert calibration.liquidity_tiers(conn, base + h + 120, cfg) == {1: 2}
    conn.close()


def test_band_priors_come_from_settings():
    from ge_advisor.engine.model import Params

    captures, kappas = calibration.tier_priors(Params(kappa=0.9, kappa_prior_deep=0.7))
    assert captures == (0.2, 0.2, 0.2)
    assert kappas == (0.9, 0.9, 0.7)


def bridge(conn, cfg, at, slots):
    rows = [
        dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for i in range(8)
    ]
    for index, (state, price, qty, filled) in slots.items():
        rows[index].update(
            state=state, item_id=1, price=price, qty=qty, filled=filled, spent=filled * price
        )
    payload = dict(
        saved_at=at,
        logged_in=True,
        bank_seen=at,
        bank_loaded=True,
        inventory_loaded=True,
        ge_loaded=True,
        bank_cash=0,
        inventory_cash=0,
        slots=rows,
    )
    ge_bridge.save(conn, payload, at, cfg=cfg)


def test_resting_bridge_offers_calibrate_capture_until_completion(calibration_db):
    conn, cfg = calibration_db
    bridge(conn, cfg, 7200, {})
    bridge(conn, cfg, 7260, {0: ("BUYING", 100, 100, 0), 1: ("SOLD", 120, 50, 50)})
    bridge(conn, cfg, 7860, {0: ("BUYING", 100, 100, 30)})
    bridge(conn, cfg, 8460, {0: ("BOUGHT", 100, 100, 100)})
    bridge(conn, cfg, 9600, {0: ("BOUGHT", 100, 100, 100)})  # waiting to be collected

    def allow_bridge_reads(action, table, _column, _db, _trigger):
        if action == sqlite3.SQLITE_READ and table in {"offers", "fills", "recommendations"}:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn.set_authorizer(allow_bridge_reads)
    (sample,) = offer_ledger.resting_capture_samples(conn, cfg, now=10800)
    # Exposure stops in the bucket of the completing observation (8400), not at 9600, and the
    # sell that was already complete when first seen is not a resting sample.
    assert (sample["side"], sample["tier"], sample["filled"], sample["crossing"]) == (
        "buy",
        0,
        100,
        500,
    )
    buy = calibration.capture_estimates(conn, 10800, cfg, 0.2)[1][0]["sides"]["buy"]
    assert (buy["offers"], buy["bridge_offers"], buy["observed"]) == (1, 1, 0.2)
