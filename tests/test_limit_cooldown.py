"""Limit capacity survives collection, with conservative timed purchases GE Bridge observed."""

from contextlib import closing

import pytest

from ge_advisor import db, ge_bridge, screener

NOW = 1_794_906_013
FOUR_HOURS = 4 * 3600
ITEM = 2
FAMILY = (139, 141, 143, 2434)


@pytest.fixture
def conn(tmp_path):
    with closing(db.connect(tmp_path / "cooldown.db")) as connection:
        db.migrate(connection)
        db.upsert_items(
            connection,
            [(item, f"Item {item}", True, 100, None, None, 1) for item in (ITEM, *FAMILY)],
            NOW,
        )
        yield connection


def observe(conn, at, *, item=ITEM, state="BOUGHT", qty=100, filled=100, source_at=None):
    slots = [
        dict(slot=n, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for n in range(8)
    ]
    if state != "EMPTY":
        slots[0].update(
            state=state, item_id=item, price=1000, qty=qty, filled=filled, spent=1000 * filled
        )
    ge_bridge.save(
        conn,
        dict(
            saved_at=at if source_at is None else source_at,
            logged_in=True,
            bank_seen=at,
            bank_loaded=True,
            inventory_loaded=True,
            ge_loaded=True,
            bank_cash=1_000_000,
            inventory_cash=1_000_000,
            slots=slots,
        ),
        at,
    )


def status(conn, at=NOW, *, item=ITEM):
    return next(row for row in screener.buy_limit_report(conn, at) if item in row["item_ids"])


def test_maxed_observed_purchase_keeps_cooldown_after_collect_sell_and_stale_snapshot(conn):
    observe(conn, NOW)
    observe(conn, NOW + 1, state="EMPTY")
    report = status(conn, NOW + 1)
    assert (report["used"], report["limit"], report["remaining"]) == (100, 100, 0)
    assert report["observed_qty"] == 100
    assert (report["next_release_at"], report["next_release_qty"]) == (NOW + FOUR_HOURS, 100)
    assert not report["active_observed_buy"]
    observe(conn, NOW + 2, state="SELLING", filled=0)
    observe(conn, NOW + 3, state="SOLD")
    observe(conn, NOW + 4, state="EMPTY")
    assert screener.load_limit_used(conn, NOW + 181) == {ITEM: 100}
    assert screener.load_limit_used(conn, NOW + FOUR_HOURS - 1) == {ITEM: 100}
    assert screener.load_limit_used(conn, NOW + FOUR_HOURS) == {}
    assert not conn.execute("SELECT 1 FROM event_offers").fetchall()
    assert not conn.execute("SELECT 1 FROM event_fills").fetchall()


def test_partial_positive_deltas_release_separately_and_active_order_has_no_deadline(conn):
    observe(conn, NOW, state="BUYING", filled=30)
    first = status(conn)
    assert first["used"] == 100 and first["observed_qty"] == 30
    assert first["active_observed_buy"] and first["next_release_at"] is None
    observe(conn, NOW + 60, state="BUYING", filled=60)
    observe(conn, NOW + 90, state="CANCELLED_BUY", filled=60)
    observe(conn, NOW + 91, state="EMPTY")
    report = status(conn, NOW + 91)
    assert report["remaining"] == 40
    assert (report["next_release_at"], report["next_release_qty"]) == (NOW + FOUR_HOURS, 30)
    later = status(conn, NOW + FOUR_HOURS)
    assert later["used"] == 30 and later["remaining"] == 70
    assert (later["next_release_at"], later["next_release_qty"]) == (NOW + 60 + FOUR_HOURS, 30)
    assert screener.load_limit_used(conn, NOW + 60 + FOUR_HOURS) == {}


def test_positive_clock_skew_keeps_conservative_observed_deadline(conn):
    observe(conn, NOW, source_at=NOW + 30)
    report = status(conn)
    assert report["observed_qty"] == 100 and report["next_release_at"] == NOW + 30 + FOUR_HOURS
    assert screener.load_limit_used(conn, NOW + FOUR_HOURS) == {ITEM: 100}
    assert screener.load_limit_used(conn, NOW + 30 + FOUR_HOURS) == {}


def test_shared_family_is_summed_once_and_reported_once(conn):
    observe(conn, NOW - 20, item=143, qty=10, filled=10)
    observe(conn, NOW - 19, state="EMPTY")
    observe(conn, NOW, item=2434, qty=20, filled=20)
    observe(conn, NOW + 1, state="EMPTY")
    report = screener.buy_limit_report(conn, NOW + 1)
    assert len(report) == 1
    row = report[0]
    assert set(row["item_ids"]) == set(FAMILY) and row["group_name"]
    assert (row["observed_qty"], row["used"], row["remaining"]) == (30, 30, 70)
    assert screener.load_limit_used(conn, NOW + 1) == dict.fromkeys(FAMILY, 30)
    assert screener.load_limit_used(conn, NOW + 1) == dict.fromkeys(FAMILY, 30)


@pytest.mark.parametrize("bad_limit", [None, 0, 101])
def test_unknown_family_allowance_keeps_evidence_without_claiming_capacity(conn, bad_limit):
    with conn:
        conn.execute("UPDATE items SET buy_limit=? WHERE item_id=2434", (bad_limit,))
    observe(conn, NOW, item=2434, qty=20, filled=20)
    report = status(conn, item=143)
    assert report["observed_qty"] == 20 and report["used"] == 20
    assert report["limit"] is report["remaining"] is report["next_release_at"] is None
    assert screener.load_limit_used(conn, NOW) == dict.fromkeys(FAMILY, 20)


def test_deadline_skips_expiries_that_do_not_yet_create_capacity(conn):
    observe(conn, NOW - 100, qty=20, filled=20)
    observe(conn, NOW - 99, state="EMPTY")
    observe(conn, NOW, qty=130, filled=130)
    observe(conn, NOW + 1, state="EMPTY")
    report = status(conn, NOW + 1)
    assert report["used"] == 150 and report["remaining"] == 0
    assert (report["next_release_at"], report["next_release_qty"]) == (NOW + FOUR_HOURS, 100)
    assert status(conn, NOW - 100 + FOUR_HOURS)["remaining"] == 0


def test_report_reads_observations_and_the_snapshot_in_one_transaction(conn, tmp_path, monkeypatch):
    observe(conn, NOW, qty=30, filled=30)
    observe(conn, NOW + 1, state="EMPTY")
    original = ge_bridge.buy_observations
    written = False

    def write_after_read(reader, now):
        nonlocal written
        rows = original(reader, now)
        if not written:  # a new snapshot with an open buy lands between the two reads
            written = True
            with closing(db.connect(tmp_path / "cooldown.db")) as writer:
                observe(writer, NOW + 2, state="BUYING", filled=0)
        return rows

    monkeypatch.setattr(ge_bridge, "buy_observations", write_after_read)
    old = status(conn, NOW + 2)
    assert (old["used"], old["active_observed_buy"]) == (30, False)
    current = status(conn, NOW + 2)
    assert (current["used"], current["active_observed_buy"]) == (100, True)


def test_overnight_reset_uses_last_observation_across_doses_and_cache(conn, tmp_path, monkeypatch):
    from ge_advisor.config import Config
    from ge_advisor.engine import overnight_rule, overnight_signals
    from ge_advisor.engine.model import OVERNIGHT_DEFAULTS, Context

    sibling = FAMILY[0]
    observe(conn, NOW - 100, item=FAMILY[1], qty=20, filled=20)
    observe(conn, NOW - 99, state="EMPTY")
    observe(conn, NOW - 50, item=FAMILY[2], qty=80, filled=80)
    observe(conn, NOW - 49, state="EMPTY")
    row = status(conn, NOW, item=sibling)
    assert (row["remaining"], row["next_release_at"], row["observed_clear_by"]) == (
        0,
        NOW - 100 + FOUR_HOURS,
        NOW - 50 + FOUR_HOURS,
    )
    cfg = Config(db_path=tmp_path / "cooldown.db")
    params = OVERNIGHT_DEFAULTS
    ctx = Context(NOW, 100_000, 100_000)
    bucket = NOW - NOW % 300 - 300
    db.upsert_buckets(conn, "5m", bucket, [(sibling, 150, 100, 100, 100)])
    db.record_fetch(conn, "5m", bucket, bucket + 300, 200, 100)
    monkeypatch.setattr(screener, "overnight_universe", lambda *args: frozenset({sibling}))
    monkeypatch.setattr(screener, "_cached", None)
    observed = []
    original = overnight_rule.evaluate

    def capture(item, params, ctx):
        observed.append((item.limit_used, item.limit_reset_at))
        return original(item, params, ctx)

    monkeypatch.setattr(overnight_rule, "evaluate", capture)
    first = screener.run_screen(conn, NOW, cfg, params, ctx, mode="overnight")
    assert first[1]["prefiltered"] == 0
    assert observed == [(100, NOW - 50 + FOUR_HOURS)]
    assert screener.run_screen(conn, NOW, cfg, params, ctx, mode="overnight")[1]["cached"]
    # The same quantity can acquire a different expiry after a corrected snapshot or event
    # handoff. The cached plan must reflect that change even within the same decision second.
    with conn:
        conn.execute(
            "UPDATE ge_bridge_buy_observations SET expires_at=expires_at+1 WHERE item_id=?",
            (FAMILY[2],),
        )
    next_result = screener.run_screen(conn, NOW, cfg, params, ctx, mode="overnight")
    assert not next_result[1]["cached"]
    assert observed[-1] == (100, NOW - 49 + FOUR_HOURS)

    dip = overnight_signals.Dip(100, 150, -0.2, 4, 4)
    monkeypatch.setattr(screener, "hour_dips", lambda *args: {sibling: (dip, (1e12, True))})
    rows = screener.dip_rows(conn, NOW, cfg, params, ctx.bankroll)
    assert (rows[0]["item_id"], rows[0]["limit_used"], rows[0]["limit_reset_at"]) == (
        sibling,
        100,
        NOW - 49 + FOUR_HOURS,
    )


def test_open_overnight_quote_uses_recorded_purchases_excluding_own_reservation(
    conn, tmp_path, monkeypatch
):
    from ge_advisor.config import Config
    from ge_advisor.engine import overnight_rule
    from ge_advisor.engine.model import OVERNIGHT_DEFAULTS, Context

    cfg = Config(db_path=tmp_path / "cooldown.db")
    ctx = Context(NOW, 100_000, 100_000)
    observe(conn, NOW - 10, state="BUYING", filled=0)
    monkeypatch.setattr(screener, "overnight_universe", lambda *args: {ITEM})
    monkeypatch.setattr(overnight_rule, "evaluate", lambda item, *args: item)
    assert screener.load_limit_used(conn, NOW)[ITEM] == 100
    quote = screener.rule_quotes(conn, NOW, cfg, OVERNIGHT_DEFAULTS, ctx, [ITEM])[ITEM]
    assert (quote.limit_used, quote.limit_reset_at) == (0, None)
    observe(conn, NOW - 1, state="BUYING", filled=30)
    quote = screener.rule_quotes(conn, NOW, cfg, OVERNIGHT_DEFAULTS, ctx, [ITEM])[ITEM]
    assert (quote.limit_used, quote.limit_reset_at) == (30, NOW - 1 + FOUR_HOURS)


def test_same_item_standing_quotes_are_keyed_by_slot_and_price_the_unfilled_units(
    conn, tmp_path, monkeypatch
):
    from ge_advisor.config import Config
    from ge_advisor.engine import overnight_rule
    from ge_advisor.engine.model import OVERNIGHT_DEFAULTS, Context

    cfg = Config(db_path=tmp_path / "cooldown.db")
    ctx = Context(NOW, 100_000, 0)
    observe(conn, NOW - 10, state="BUYING", filled=30)
    monkeypatch.setattr(screener, "overnight_universe", lambda *args: {ITEM})
    monkeypatch.setattr(
        overnight_rule, "evaluate", lambda item, _p, _c, qty: (item.item_id, item.limit_used, qty)
    )
    actual = screener.rule_quotes(
        conn, NOW, cfg, OVERNIGHT_DEFAULTS, ctx, standing_orders={2: (ITEM, 70), 5: (ITEM, 3)}
    )
    assert actual == {2: (ITEM, 30, 70), 5: (ITEM, 30, 3)}
