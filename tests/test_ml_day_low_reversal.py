import pytest

np = pytest.importorskip("numpy")

pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import day_low_reversal as study  # noqa: E402


def market():
    h = study.hourly.HOUR
    first = study.hourly.EPOCH
    clock = np.arange(first, first + 200 * h, h)
    issue = first + 180 * h
    side = np.full((200, 3), 110.0)
    side[176:179] = np.array([[103.0, 112.0, 100.0], [100.0, 110.0, 100.0], [101.0, 109.0, 103.0]])
    volume = np.full(side.shape, 300.0)
    tape = study.Tape(
        np.array([1, 10, 100]),
        (side, volume, side + 10, volume.copy()),
        clock,
        clock + 3610,
        np.full(len(clock), 200, dtype=int),
        "synthetic",
    )
    return tape, issue


def test_earlier_dip_then_first_funded_uptick_near_low():
    tape, issue = market()
    rows = study.candidates(tape, issue)
    assert [r["item_id"] for r in rows] == [1, 10, 100]
    assert rows[0]["signal"] and rows[0]["supported"]
    assert rows[0]["day_low"] == 100 and rows[0]["reference_low"] == 101
    assert rows[0]["reference_high"] == 111 and rows[0]["last_bar"] == issue - 2 * 3600
    assert rows[1]["supported"] and not rows[1]["turning"]
    assert rows[2]["turning"] and not rows[2]["near_low"]


def test_future_prices_receipts_and_liquidity_never_change_previous_signal():
    tape, issue = market()
    base = study.candidates(tape, issue)
    # The immediately preceding hour lacks nominal publication lag, even if a bogus payload exists.
    for cells in tape.prices_and_volumes:
        cells[179:] = 1234567
    tape.received_at[179] = issue - 1
    assert study.candidates(tape, issue) == base
    # A truly late receipt for the last permitted hour must hide that price on this clock.
    tape.received_at[178] = issue
    assert not any(r["supported"] for r in study.candidates(tape, issue))
    tape.received_at[178] = issue - 2
    assert not any(r["supported"] for r in study.candidates(tape, issue, observed_before=issue - 2))


def test_missing_hour_cannot_create_an_uptick_and_missing_buyer_is_unsupported():
    tape, issue = market()
    tape.prices_and_volumes[0][177, 0] = np.nan
    tape.prices_and_volumes[2][178, 1] = np.nan
    out = study.candidates(tape, issue)
    assert not out[0]["supported"] and not out[1]["supported"] and out[2]["supported"]


def test_suspect_market_response_is_a_gap_even_with_valid_item_bars():
    tape, issue = market()
    tape.counts[178] = 1
    assert not any(r["supported"] for r in study.candidates(tape, issue))


def test_training_backfill_obeys_fit_receipt_and_historical_market_cutoffs():
    tape, issue = market()
    cutoff = issue + 6 * 3600
    tape.received_at[178] = cutoff - 1
    assert not any(r["supported"] for r in study.candidates(tape, issue))
    rows = study.candidates(tape, issue, training_cutoff=cutoff)
    assert rows[0]["signal"] and rows[0]["last_bar_received_at"] == cutoff - 1
    assert all(
        r["feature_mode"] == "training_backfill" and r["receipts_before"] == cutoff for r in rows
    )
    for cells in tape.prices_and_volumes:
        cells[179:] = 1_000_000
    assert study.candidates(tape, issue, training_cutoff=cutoff) == rows
    assert not any(
        r["supported"] for r in study.candidates(tape, issue, training_cutoff=cutoff - 1)
    )
    with pytest.raises(ValueError, match="Training backfill"):
        study.candidates(tape, issue, observed_before=issue, training_cutoff=cutoff)


def test_deterministic_signal_rank_uses_headroom_then_item_id():
    tape, issue = market()
    low = tape.prices_and_volumes[0]
    low[:, 1:] = low[:, :1]
    low[155:176, 2] = 120.0
    out = study.candidates(tape, issue)
    assert [r["signal_rank"] for r in out] == [2, 3, 1]
    r = out[0]
    assert r["distance_to_low"] == pytest.approx(0.01) and r["one_hour_return"] == pytest.approx(
        0.01
    )
    assert r["range_position"] == pytest.approx(0.1) and r["buyer_share"] == 0.5
    assert all(x["feature_mode"] == "issue_receipts" and x["receipts_before"] == issue for x in out)


def test_real_entrypoint_masks_a_revised_last_market_bucket(tmp_path):
    from contextlib import closing

    from ge_advisor import db
    from ge_advisor.config import Config

    market_path = tmp_path / "market.db"
    cfg = Config(db_path=market_path)
    db.initialize_storage(cfg)
    base = study.hourly.EPOCH
    h = study.hourly.HOUR
    issue = base + 30 * h
    with closing(db.market_connection(cfg)) as con:
        for k in range(29):
            t = base + k * h
            db.upsert_buckets(con, "1h", t, [(7, 120, 100, 100, 250)])
            db.record_fetch(con, "1h", t, t + 3610, 200, 100, revised=int(k == 28))
    tape = study.Tape.read(market_path, end=issue)
    [current] = study.candidates(tape, issue)
    [earlier] = study.candidates(tape, issue - h)
    assert current["item_id"] == 7 and not current["supported"]
    assert earlier["supported"] and earlier["range_position"] == 0.5 and not earlier["turning"]
    assert earlier["reference_low"] == 100 and earlier["reference_high"] == 120


def test_earliest_partial_window_can_supply_the_minimum_eighteen_hours():
    tape, _ = market()
    t0 = int(tape.ts[0])
    assert all(
        r["supported"] and r["funded_seller_hours"] == 18
        for r in study.candidates(tape, t0 + 19 * 3600)
    )
    assert not any(r["supported"] for r in study.candidates(tape, t0 + 18 * 3600))
