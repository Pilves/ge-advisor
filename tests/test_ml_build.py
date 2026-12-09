"""ml.build and ml.evaluate on a small synthetic database (no real trades). Needs the ml
dependency group; skipped without it (`uv run --group ml pytest`)."""

import json
import random
from contextlib import closing

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")
pytest.importorskip("pyarrow")

import numpy as np  # noqa: E402

from ge_advisor import db, ge_events  # noqa: E402
from ge_advisor.engine import shadow  # noqa: E402
from ge_advisor.engine.tax import net_proceeds  # noqa: E402
from ml import build, split  # noqa: E402
from ml import evaluate as ev  # noqa: E402

ITEM = 4151
P = 1_794_906_000 + 137  # the buy's placement
ANCHOR = "ab" * 32


def event(kind, s, **fields):
    return {"t": (P + s) * 1000, "type": kind, **fields}


def offer(kind, s, slot, side, price, total, done, spent, **extra):
    state = {("buy", "cancelled"): "CANCELLED_BUY", ("sell", "completed"): "SOLD"}.get(
        (side, kind), "BUYING" if side == "buy" else "SELLING"
    )
    return event(kind, s, slot=slot, itemId=ITEM, side=side, state=state, price=price,
                 total=total, done=done, spent=spent, **extra)  # fmt: skip


def make_db(path, *, poison_after: int | None = None):
    """A whip trading around 1,000 for 9 days of hours and 18 h of 5m buckets, one recommended
    buy (40 of 100 filled at 976 after 5 s, then cancelled), its 40 units sold at 1,100, and a
    login 7 h later. With `poison_after`, every bucket not yet known at that time is wild."""
    rng = random.Random(7)
    with closing(db.connect(path)) as c:
        db.migrate(c)
        db.upsert_items(c, [(ITEM, "Abyssal whip", True, 70, None, None, None)], P)

        def wild(ts, period):
            known = shadow.FIVE_KNOWN_S if period == "5m" else shadow.HOUR_KNOWN_S
            return poison_after is not None and ts + known > poison_after

        for ts in range((P - 9 * 86400) // 3600 * 3600, P + 8 * 3600, 3600):
            row = (ITEM, 1_100.0, 900, 975.0 + rng.random() * 5, 1_000)
            if wild(ts, "1h"):
                row = (ITEM, 9e6, 10**7, 8e6, 10**7)
            db.upsert_buckets(c, "1h", ts, [row], fetched_at=ts + 3600 + 30)
        for ts in range((P - 10 * 3600) // 300 * 300, P + 8 * 3600, 300):
            row = (ITEM, 1_100.0 + rng.random(), 80, 975.0 + rng.random() * 3, 90)
            if wild(ts, "5m"):
                row = (ITEM, 9e6, 10**7, 8e6, 10**7)
            db.upsert_buckets(c, "5m", ts, [row], fetched_at=ts + 315)
        with c:
            c.execute(
                "INSERT INTO screener_recommendations (rec_id, fingerprint, mode, item_id, "
                "rec_buy_price, rec_sell_price, rec_qty, liquidity_tier, created_ts, "
                "last_seen_ts, assumed_capture_rate, remaining_limit, expected_sold_qty) "
                "VALUES (1, 'f', 'flip_now', ?, 976, 1100, 100, 2, ?, ?, 0.5, 70, 30.0)",
                (ITEM, P - 120, P - 120),
            )
            c.execute(
                "INSERT INTO recommendation_exposures (rec_id, shown_ts) VALUES (1, ?)", (P - 120,)
            )
        events = [
            event("login", -60),
            offer("placed", 0, 0, "buy", 976, 100, 0, 0),
            offer("fill", 5, 0, "buy", 976, 100, 40, 39_040, qty=40, gp=39_040),
            offer("cancelled", 20, 0, "buy", 976, 100, 40, 39_040),
            offer("cleared", 25, 0, "buy", 976, 100, 40, 39_040),
            offer("placed", 30, 1, "sell", 1_100, 40, 0, 0),
            offer("fill", 32, 1, "sell", 1_100, 40, 40, 44_000, qty=40, gp=44_000),
            offer("completed", 32, 1, "sell", 1_100, 40, 40, 44_000),
            offer("cleared", 34, 1, "sell", 1_100, 40, 40, 44_000),
            event("logout", 400),
            event("login", 7 * 3600),
            event("logout", 7 * 3600 + 60),
        ]
        batch = {"from": 0, "to": 100 * len(events), "anchor": ANCHOR, "eof": True,
                 "read_at": (P + 7 * 3600 + 61) * 1000, "skipped": 0, "events": events}  # fmt: skip
        ge_events.save(c, batch, P + 7 * 3600 + 61)
    return path


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ml")
    out = {}
    for name, poison in (("clean", None), ("poisoned", P)):
        dbp = make_db(tmp / f"{name}.db", poison_after=poison)
        build.main([str(dbp), "--out", str(tmp / name), "--market-share", "1"])
        out[name] = {
            t: pd.read_parquet(tmp / name / f"{t}.parquet") for t in ("offers", "rows", "market")
        } | {"manifest": json.loads((tmp / name / "manifest.json").read_text())}
    return out


def test_an_offer_row_holds_its_link_features_and_outcomes(built):
    o = built["clean"]["offers"]
    assert len(o) == 1
    r = o.iloc[0]
    assert (r.link, r.rec_id, r.rec_bid, r.limit_source) == ("app", 1, 976, "row")
    assert (r.fill5, r.fill60, r.wait_first_s, r.stop_reason) == (1, 1, 5, "cancelled")
    assert pd.isna(r.share_60)  # cancelled after 20 s: its share at 60 min is not known
    assert (r.bought_units, r.sold_units, r.held_units, r.still_held) == (40, 40, 0, False)
    profit = 40 * net_proceeds(1_100) - 39_040
    assert r.sold_profit_gp == profit and r.profit_6h == profit
    assert r.kept_share == pytest.approx(profit / 40 / (net_proceeds(1_100) - 976))
    # the same features the app's shadow scores compute at placement
    five = {}
    hours = {}
    with closing(db.connect(built["clean"]["manifest"]["db"])) as c:
        for ts, *v in c.execute("SELECT ts, avg_high, high_vol, avg_low, low_vol FROM bucket_5m"):
            five[ts] = shadow.Bucket(ts, *v)
        for ts, *v in c.execute("SELECT ts, avg_high, high_vol, avg_low, low_vol FROM bucket_1h"):
            hours[ts] = shadow.Bucket(ts, *v)
    m = shadow.market_features(P, five, hours)
    x = m | shadow.bid_features(P, five, m, 976, 100)
    for k, v in x.items():
        assert r[k] == pytest.approx(v), k
    assert r.a8 is not None and np.isfinite(r.a8) and 0 < r.fill5_table < 1


def test_nothing_known_after_the_decision_reaches_a_feature(built):
    """Every bucket not yet known at placement replaced by wild values: the offer's and the
    shown row's tables come out identical (outcomes here read fills only)."""
    for table in ("offers", "rows"):
        pd.testing.assert_frame_equal(built["clean"][table], built["poisoned"][table])
    # ...while the market rows decided after the placement do change
    m_clean, m_bad = built["clean"]["market"], built["poisoned"]["market"]
    late = m_clean.t > P
    assert late.any() and not m_clean[late].equals(m_bad[late])
    early = m_clean.t + 3600 + 300 <= P  # decided and labelled before anything was poisoned
    assert early.any()
    pd.testing.assert_frame_equal(
        m_clean[early].reset_index(drop=True), m_bad[early].reset_index(drop=True)
    )


def test_a_shown_row_records_whether_it_was_taken(built):
    rows = built["clean"]["rows"]
    assert len(rows) == 1 and bool(rows.taken.iloc[0]) and bool(rows.logged_in.iloc[0]) is False
    market = built["clean"]["market"]
    assert set(market.position) == set(build.MARKET_POSITIONS)
    assert market[["fill5", "fill15", "fill60"]].notna().any().all()


def test_walk_forward_trains_only_on_rows_whose_outcome_closed_before_the_test_day():
    rng = np.random.default_rng(1)
    t = np.sort(rng.integers(P, P + 5 * split.DAY, 400))
    df = pd.DataFrame({"t": t, "x": rng.normal(size=400)})
    df["y"] = (df.x + rng.normal(size=400) > 0).astype(float)
    seen = []

    def fit_predict(train, test):
        seen.append((train.t.max(), test.t.min()))
        return np.full(len(test), train.y.mean())

    pred, folds = ev.walk_forward(df, fit_predict, time_col="t", embargo=split.EMBARGO_FILL_S)
    assert len(folds) >= 4 and pred.notna().sum() == sum(len(f.test) for f in folds)
    for (train_max, test_min), f in zip(seen, folds, strict=True):
        assert train_max + split.EMBARGO_FILL_S <= f.day <= test_min


def test_the_evaluation_prefers_an_informative_model_and_resamples_items():
    rng = np.random.default_rng(2)
    n = 600
    items = rng.integers(0, 60, n)
    x = rng.normal(size=n)
    y = (x + rng.normal(size=n) > 0).astype(float)
    good = 1 / (1 + np.exp(-x))
    table = ev.compare_classifiers(y, {"flat": np.full(n, 0.5), "good": good}, items, "flat", 200)
    d, (lo, hi) = table.attrs["dauc"]["good"]
    assert d > 0.2 and 0 < lo < d < hi
    rc = ev.rank_correlations({"none": rng.normal(size=n), "x": x}, y, items, "none", 200)
    assert rc.attrs["delta"]["x"][1][0] > 0
    cal = ev.calibration(y, good)
    assert cal.n.sum() == n and len(cal) == 10


def test_lr8_returns_a_table_the_app_can_score():
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.normal(size=(2000, len(ev.FILL_TERMS))), columns=ev.FILL_TERMS)
    df["y"] = (df.log_cross + 0.5 * df.liq + rng.normal(size=2000) > 0).astype(float)
    predict, table = ev.lr8(df, "y")
    logistic = shadow.parse_logistic({"version": "test"} | table)
    assert len(logistic.terms) == 8 and {t[0] for t in logistic.terms} >= {"log_cross", "liq"}
    rows = df.head(20).to_dict("records")
    app = [shadow.probability(logistic, r) for r in rows]
    assert app == pytest.approx(list(predict(df.head(20))), abs=1e-9)


def test_offline_profit_waits_for_verified_coverage_despite_later_log_rows(tmp_path):
    path = make_db(tmp_path / "stale.db")
    with closing(db.connect(path)) as c, c:
        c.execute("UPDATE ge_bridge_event_cursor SET covered_to=?", (P + 3600,))
    out = tmp_path / "dataset"
    build.main([str(path), "--out", str(out), "--no-market"])
    offer = pd.read_parquet(out / "offers.parquet").iloc[0]
    assert pd.isna(offer.profit_6h)
    assert offer.as_of == P + 3600


def test_offline_clock_before_first_buy_reports_no_covered_buys(tmp_path):
    path = make_db(tmp_path / "early.db")
    with closing(db.connect(path)) as conn, conn:
        conn.execute("UPDATE ge_bridge_event_cursor SET covered_to=?", (P - 1,))
        assert build.sessions(conn, P - 1) == [(P - 60, P - 1)]
    with pytest.raises(SystemExit, match="No placed buy offers with catalog data"):
        build.main([str(path), "--out", str(tmp_path / "out"), "--no-market"])


def test_full_build_has_identical_tables_on_a_combined_backup_and_its_split_pair(tmp_path):
    from ge_advisor.config import Config

    src = make_db(tmp_path / "fixture.db")
    combined, split = tmp_path / "old", tmp_path / "new"
    build.main([str(src), "--out", str(combined), "--market-share", "1"])
    cfg = Config(db_path=src)
    db.initialize_storage(cfg)
    build.main(
        [
            str(src),
            "--account-db",
            str(db.account_path(cfg)),
            "--out",
            str(split),
            "--market-share",
            "1",
        ]
    )
    for name in ("offers", "rows", "market"):
        pd.testing.assert_frame_equal(
            pd.read_parquet(combined / f"{name}.parquet"),
            pd.read_parquet(split / f"{name}.parquet"),
        )
    manifest = json.loads((split / "manifest.json").read_text())
    assert manifest["account_db"] == str(db.account_path(cfg))
