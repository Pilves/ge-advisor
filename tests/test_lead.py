"""The buy rows' lead number (lead.py): the kept-share scaling, the range, and their refits."""

from contextlib import closing
from dataclasses import replace

import pytest

from ge_advisor import db, ge_events, lead, offer_ledger
from ge_advisor.config import Config
from ge_advisor.engine.model import Candidate
from ge_advisor.engine.tax import net_proceeds


def test_lead_and_range_are_integer_gp_rounded_outward():
    assert lead.shown(38_201, 0.69) == 26_359  # round(26,358.69)
    assert lead.lead_range(38_201, (0.0, 1.93)) == (0, 73_728)  # ceil(73,727.93)
    assert lead.lead_range(38_201, (-0.031, 1.4)) == (-1_185, 53_482)  # floor(-1,184.2)
    assert all(type(v) is int for v in lead.lead_range(7, (0.1, 0.9)))


def test_range_refits_only_from_a_hundred_picks_and_takes_their_quantiles():
    assert lead.fit_range([(100, 50)] * 99) is None
    pairs = [(100, r) for r in range(-10, 90)]  # ratios -0.10 .. 0.89
    low, high = lead.fit_range(pairs)
    assert low == pytest.approx(-0.10 + 0.099 * 1.0) and high == pytest.approx(-0.10 + 0.891)
    assert lead.fit_range([(0, 5)] * 200) is None  # no positive prediction, nothing to scale


def test_kept_share_moves_only_from_thirty_trips_shrunk_toward_the_default_and_never_up():
    assert lead.fit_kept(0.69, [(50, 100)] * 29) == 0.69
    # 30 trips keeping 50%: half his figure, half the default.
    assert lead.fit_kept(0.69, [(50, 100)] * 30) == pytest.approx((0.5 + 0.69) / 2)
    assert lead.fit_kept(0.69, [(300, 100)] * 1000) == 1.0  # never an uplift
    assert lead.fit_kept(0.69, [(-300, 100)] * 1000) == 0.0
    assert lead.band_index(1) == 0 and lead.band_index(3) == 2 and lead.band_index(None) == 1


def test_the_engine_never_reads_the_kept_shares():
    """The haircut is display-only and applied once, in cockpit.lead_view: no Params path into
    the score (the 54.5% alpha is a units factor, not a margin one)."""
    from test_engine_score import CTX, P, make_item

    from ge_advisor.engine.score import evaluate

    item = make_item()
    low = replace(P, retained_share_thin=0.1, retained_share_mid=0.1, retained_share_deep=0.1)
    a, b = evaluate(item, P, CTX), evaluate(item, low, CTX)
    assert (a.ep, a.numbers["rank_ep"], a.qty) == (b.ep, b.numbers["rank_ep"], b.qty)
    assert a.ep == a.unit_profit * a.numbers["expected_sold_units"]


def test_cockpit_scales_the_lead_once_by_band_and_ranges_the_unscaled_figure():
    from ge_advisor.web.cockpit import lead_view

    info = {"kept": (0.8, 0.69, 0.53), "range": (-0.1, 1.93), "range_own": False}
    v = lead_view(10_000, 3, info)
    assert v == {"lead": 5_300, "lead_raw": 10_000, "kept": 0.53, "lead_lo": -1_000,
                 "lead_hi": 19_300, "range_own": False}  # fmt: skip
    assert lead_view(10_000, None, info)["lead"] == 6_900  # unknown band: mid


T0 = 1_794_906_000
ITEM = 4151


@pytest.mark.parametrize("last_buy", ["exact", "overlaps_cutoff", "after_cutoff", "unknown_cost"])
def test_outcomes_read_round_trips_and_the_six_hour_result_of_linked_app_picks(tmp_path, last_buy):
    cfg = Config(db_path=tmp_path / "lead.db")
    shown = {"capture": 0.5, "liquidity_tier": 2, "expected_completed_qty": 30.9}
    rec = Candidate(ITEM, "Abyssal whip", True, (), (), 1001, 1099, 77, 40, numbers=shown)

    def offer(kind, s, slot, side, price, done, spent, **extra):
        state = {"completed": "BOUGHT" if side == "buy" else "SOLD"}.get(
            kind, "BUYING" if side == "buy" else "SELLING"
        )
        common = {"slot": slot, "itemId": ITEM, "side": side, "state": state, "price": price}
        totals = {"total": 40, "done": done, "spent": spent}
        return {"t": (T0 + s) * 1000, "type": kind, **common, **totals, **extra}

    events = [
        {"t": (T0 - 120) * 1000, "type": "login"},
        offer("placed", 0, 0, "buy", 1001, 0, 0),
        offer("fill", 60, 0, "buy", 1001, 25, 24_750, qty=25, gp=24_750),
        offer("placed", 120, 1, "sell", 1099, 0, 0),
        offer("fill", 300, 1, "sell", 1099, 25, 27_475, qty=25, gp=27_475),
    ]
    end = lead.RANGE_WINDOW_S
    # FIFO sold the first 25 at their own cost. Ten further units are still held at six hours.
    cost = 10_000 if last_buy != "unknown_cost" else 10_500  # above the bid: unreliable
    events.append(offer("fill", 600, 0, "buy", 1001, 35, 24_750 + cost, qty=10, gp=cost))
    offline = {}
    if last_buy in ("overlaps_cutoff", "after_cutoff"):
        since = end - 60 if last_buy == "overlaps_cutoff" else end + 1
        offline = {"offline": True, "since": (T0 + since) * 1000}
    events.append(
        offer("fill", end + 60, 0, "buy", 1001, 40, 29_755 + cost, qty=5, gp=5_005, **offline)
    )
    with closing(db.connect(cfg.db_path)) as conn:
        db.migrate(conn)
        db.upsert_items(conn, [(ITEM, "Abyssal whip", True, 70, None, None, 1)], updated_at=T0)
        with conn:
            offer_ledger.persist_recommendations(
                conn,
                [rec],
                now=T0 - 60,
                mode="flip_now",
                window_end_ts=None,
                computed_at=T0 - 60,
                recorded_at_ms=(T0 - 60) * 1000,
            )
        batch = {"from": 0, "to": 700, "anchor": "ab" * 32, "eof": True,
                 "read_at": (T0 + end + 120) * 1000, "skipped": 0, "events": events}  # fmt: skip
        ge_events.save(conn, batch, T0 + end + 120)
        ge_events.link_buys(conn, T0 + end + 120)
        # Instant-sells at 1,050 in the bucket before the 6 h window closes.
        db.upsert_buckets(conn, "5m", T0 + 6 * 3600 - 300, [(ITEM, 1100.0, 10, 1050.0, 10)])
        # This higher price is published after the valuation deadline.
        db.upsert_buckets(conn, "5m", T0 + end, [(ITEM, 2000.0, 10, 1800.0, 10)])
        early_trips, early_pairs = lead.outcomes(conn, T0 + 3600)
        trips, pairs = lead.outcomes(conn, T0 + 7 * 3600)
        conn.execute("UPDATE ge_bridge_event_cursor SET covered_to = ?", (T0 + end - 1,))
        assert lead.outcomes(conn, T0 + 7 * 3600)[1] == []
    quoted = net_proceeds(1099) - 1001
    assert quoted == 77
    assert (
        early_trips[1] == [(25 * (net_proceeds(1099) - 990), 25 * 77)] and early_pairs == []
    )  # window still open
    assert trips[0] == trips[2] == []
    if last_buy in ("overlaps_cutoff", "unknown_cost"):
        assert pairs == []  # position at the deadline cannot be priced
    else:
        assert pairs == [
            (77 * 30, 25 * (net_proceeds(1099) - 990) + 10 * net_proceeds(1050) - cost)
        ]
    assert lead.fit_range(pairs) is None  # one pick: the replay's range stays


def test_a_range_that_includes_a_loss_says_so_on_the_row(tmp_path, monkeypatch):
    import test_web_buy_now as b
    import test_web_trade_log as t
    from fastapi.testclient import TestClient

    from ge_advisor import screener
    from ge_advisor.web.app import create_app

    monkeypatch.setattr(screener, "_cached", None)
    monkeypatch.setattr(
        lead, "load", lambda *a: {"kept": (0.8, 0.5, 0.5), "range": (-0.25, 1.5), "range_own": True}
    )
    row = replace(t.cand(), ep=20_000, numbers=t.cand().numbers | dict(
        K=12, touch_buy=300.0, touch_sell=600.0, hourly_buy_vol=1200.0, buy_time_h=1.0,
        sell_time_h=1.0, liquidity_tier=2, expected_sold_units=2))  # fmt: skip
    monkeypatch.setattr(screener, "run_screen", lambda *a, **kw: ([row], t.meta()))
    cfg = t.make_cfg(tmp_path / "loss.db")
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: t.NOW)) as client:
        buy = b.buy_section(client.get("/flip").text)
    cell = t.row(buy, "plan", t.WHIP).split('class="c-profit', 1)[1].split("</td>", 1)[0]
    assert "≈ +10.0K" in cell  # 20,000 x the mid band's 0.5
    assert ">loss 5.0K to +30.0K<" in cell
    assert "8 in 10 of your app picks ended between a loss of 5,000 gp and 30,000 gp" in buy
    assert "+20.0K at the full margin, ≈ +10.0K at the 50% fills like this keep" in buy
