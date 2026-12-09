import json
from contextlib import closing
from types import SimpleNamespace

import pytest

pytest.importorskip("sklearn")
pytest.importorskip("pandas")

from ge_advisor import db, reference_data, screener  # noqa: E402
from ge_advisor.config import Config  # noqa: E402
from ge_advisor.engine.model import Context, Params  # noqa: E402
from ml import state_screen_forward as study  # noqa: E402


def test_early_guard_before_any_archive_or_training_read(tmp_path, monkeypatch):
    monkeypatch.setattr(study.time, "time", lambda: study.window.START)
    monkeypatch.setattr(study.custody, "inputs", lambda *a: pytest.fail("Touched the archive"))
    with pytest.raises(ValueError, match="November 27"):
        study.run(*(tmp_path / str(i) for i in range(6)))
    assert not list(tmp_path.iterdir())


def test_release_uses_occupied_time_and_reports_late_print_only_at_usable_issue():
    p = study.PaperAccount("a")
    ts = study.window.START
    offer = {"ts": ts, "item_id": 100, "bid": 20, "ask": 26, "qty": 12, "buy_limit": 99}
    out = dict(
        offer,
        status="order",
        bought=6,
        sold_at_ask=2,
        liquidated=1,
        inventory=3,
        net_cash_flow_gp=-45,
        realized_matched_gp=15,
        occupied_minutes=60,
        uncertain_active_buckets=0,
    )
    p.accept(offer, out)
    received = {u: u + 315 for u in range(ts, ts + 3600, 300)}
    p.release(ts + 1800, received)
    assert p.pending is out and p.cash == 2_500_000 - 240 and not p.stock
    p.release(ts + 3600, received)
    assert p.cash == 2_500_000 - 45 and p.stock[100] == {"units": 3, "cost_gp": 60}
    assert p.debits == [(ts, 100, 6, ts + 1800, ts + 3600, ts + 16200)]
    assert p.delayed_receipts == [
        {
            "decision_ts": ts + 3600,
            "issue": ts,
            "release": ts + 3600,
            "buckets_not_received_before_decision": [ts + 3300],
        }
    ]
    assert p.finish()["account"]["gain_at_cost_gp"] == 15


def test_state_screens_keep_paper_accounts_separate_and_preserve_group_restrictions(
    tmp_path, monkeypatch
):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    group = reference_data.load_buy_limit_groups()[0]
    with closing(db.market_connection(cfg)) as c:
        db.upsert_items(c, [(i, str(i), False, 120, None, None, 1) for i in group.item_ids], 1)
    ts = study.window.START
    accounts = [study.PaperAccount("first"), study.PaperAccount("second")]
    for a in accounts:
        a.cash = 900
    a = accounts[0]
    a.stock[group.item_ids[0]].update(units=3, cost_gp=24)
    a.debits.append((ts - 3600, group.item_ids[0], 7, ts - 1800, ts - 1600, ts + 12600))
    ctx = Context(now=ts, liquid=2500000, bankroll=2500000, slots=1)
    observed = []

    def screen(conn, now, cfg, params, own, *, mode, ignored):
        observed.append((own.liquid, own.bankroll, ignored, screener.load_limit_used(conn, now)))
        return [], {"free_slots": 1}

    monkeypatch.setattr(screener, "run_screen", screen)
    for a in accounts:
        assert a.menu(ctx, Params(), [], tmp_path, {}) == []
    assert observed == [
        (900, 924, frozenset(group.item_ids), dict.fromkeys(group.item_ids, 7)),
        (900, 900, frozenset(), {}),
    ]
    assert db.account_path(cfg).exists()
    with closing(db.account_connection(cfg)) as c:
        assert not screener.load_limit_used(c, ts)


def test_research_menu_width_is_respected_on_neutral_and_cached_screens(tmp_path, monkeypatch):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    acct = study.PaperAccount("menu-width")
    ts = study.window.START
    ctx = Context(now=ts, liquid=2500000, bankroll=2500000, slots=1)
    neutral = list(range(8))
    assert acct.menu(ctx, Params(), neutral, tmp_path, {}) == neutral[:5]
    assert acct.menu(ctx, Params(), neutral, tmp_path, {}, top_k=None) == neutral
    acct.cash -= 1
    calls = []
    monkeypatch.setattr(screener, "run_screen", lambda *args, **kwargs: ([], {"free_slots": 1}))

    def alternatives(row, ranked, params, own, n):
        calls.append(n)
        return []

    monkeypatch.setattr(study.native, "alternatives", alternatives)
    cache = {}
    for k in (5, None, None, 5):
        assert acct.menu(ctx, Params(), neutral, tmp_path, cache, top_k=k) == []
    assert calls == [5, None]


def test_gap_in_source_preserves_all_clocks_and_stops_the_later_account_path(tmp_path, monkeypatch):
    start = study.window.START
    times = list(range(start, start + 10800, 3600))
    monkeypatch.setattr(study.window, "ISSUES", times)
    monkeypatch.setattr(study.window, "TERMINAL", start + 14400)
    known = {t: t + 315 for t in range(start, start + 16200, 300)}
    monkeypatch.setattr(
        study.replay,
        "ExecutionTape",
        lambda *a: SimpleNamespace(latest=start + 18000, known=lambda cutoff: known),
    )
    screened = []

    def inputs(
        times, market, cats, scratch, *, on_screen, include_market_catalogue, catalogue_available_at
    ):
        assert not include_market_catalogue
        rows = [{"ts": t, "status": "abstained", "passed": 0} for t in times]
        rows[1] = {"ts": times[1], "status": "no_dated_catalogue"}
        for row in [rows[0], rows[2]]:
            on_screen(
                row, [], Params(), Context(now=row["ts"], liquid=2500000, bankroll=2500000, slots=1)
            )
        return rows

    monkeypatch.setattr(study, "replay_engine", inputs)
    monkeypatch.setattr(
        study.PaperAccount, "menu", lambda self, ctx, *args: screened.append(ctx.now) or []
    )
    result = study.grade(
        tmp_path, [], {}, start + 18000, None, {start // 86400 * 86400: (6, 0.2, {})}, tmp_path
    )
    assert result["decision"] == "incomplete" and "paths" not in result
    assert list(result["coverage"]) == times
    assert result["coverage"][times[1]]["native_status"] == "no_dated_catalogue"
    assert result["coverage"][times[2]]["native_status"] == "abstained"
    assert screened == [times[0]] * 6


def test_supported_neutral_abstention_still_rescreens_each_nonempty_account(tmp_path, monkeypatch):
    from ml import state_screen_economics

    t = study.window.START
    monkeypatch.setattr(study.window, "ISSUES", [t])
    monkeypatch.setattr(study.window, "TERMINAL", t + 7200)
    tape = SimpleNamespace(
        latest=t + 10000, known=lambda cutoff: {u: u + 315 for u in range(t, t + 9000, 300)}
    )
    monkeypatch.setattr(study.replay, "ExecutionTape", lambda *a: tape)
    rates = {t // 86400 * 86400: (10, 0.2, {2: 0.9})}
    row = {"ts": t, "status": "abstained", "passed": 0}

    def stage(*args, **kw):
        kw["on_screen"](
            row, [], Params(), Context(now=t, liquid=2500000, bankroll=2500000, slots=1)
        )
        return [row]

    monkeypatch.setattr(study, "replay_engine", stage)
    offers = [dict(ts=t, rank=i, item_id=i, bid=10, ask=20, qty=1, buy_limit=10) for i in (1, 2)]
    monkeypatch.setattr(study.PaperAccount, "menu", lambda *a: offers)
    monkeypatch.setattr(study.learning, "select", lambda reg, menu: (menu[1], menu[1]))

    def outcome(t, rows, scenario, known, cutoff):
        o = rows[0]
        return [
            dict(
                o,
                status="order",
                label_available_at=t + 7215,
                bought=0,
                sold_at_ask=0,
                liquidated=0,
                inventory=0,
                net_cash_flow_gp=0,
                realized_matched_gp=0,
                occupied_minutes=30,
                uncertain_active_buckets=0,
            )
        ], "scored"

    tape.outcomes = outcome
    checked = {}

    def economics(paths, terminal, known):
        checked.update(paths)
        assert len(known) == 30 and terminal is tape
        return {"decision": "missed"}

    monkeypatch.setattr(state_screen_economics, "evaluate", economics)
    result = study.grade(tmp_path, [], {}, t + 9999, None, rates, tmp_path)
    assert result["coverage"][t]["native_status"] == "abstained"
    assert result["decision"] == "missed" and result["paths"] == checked
    for peers in checked.values():
        assert [peers[a]["decisions"][0]["chosen_rank"] for a in study.ARMS] == [1, 2, 2]
        for path in peers.values():
            assert path["account"]["accepted"] == 1 and path["account"]["missed"] == 1


def test_published_result_authenticates_inputs_and_output_on_retry(tmp_path, monkeypatch):
    archive = tmp_path / "archive"
    marker = archive / "outcome/source.json"
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({"outcome_archived_at": study.archive_tools.STOP}))
    baseline, market, csv = [tmp_path / k for k in ("baseline", "market", "csv")]
    for p in (baseline, market, csv):
        p.write_text(p.name)
    h = study.archive_tools.file_hash
    spec = {"source_sha256": {str(market): h(market)}, "outcome_marker_sha256": h(marker)}
    monkeypatch.setattr(study.time, "time", lambda: study.archive_tools.STOP + 1)
    monkeypatch.setattr(study.custody, "inputs", lambda *a: (market, [], {}, spec))
    monkeypatch.setattr(study.custody, "BASELINE_SHA256", h(baseline))
    monkeypatch.setattr(study.learning, "MARKET_SHA", h(market))
    monkeypatch.setattr(study.learning, "NATIVE_SHA", h(csv))
    fits = []
    monkeypatch.setattr(study, "frozen_model", lambda *a: (fits.append(1), {}))
    monkeypatch.setattr(study.replay, "past_drop_rates", lambda *a: {})
    monkeypatch.setattr(study, "grade", lambda *a: {"decision": "incomplete"})
    output = tmp_path / "output"
    args = (archive, baseline, tmp_path, csv, market, output)
    assert study.run(*args) == study.run(*args)
    assert (
        fits == [1]
        and json.loads((output / "economics.json").read_text())["decision"] == "incomplete"
    )
    (output / "economics.json").write_text("{}")
    with pytest.raises(ValueError, match="digest mismatch"):
        study.run(*args)


def test_different_opening_cash_rescreens_before_spending_and_reconciles(tmp_path, monkeypatch):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    ts = study.window.START
    baseline = Context(now=ts, liquid=2_500_000, bankroll=2_500_000, slots=1)
    seen = []

    def screen(conn, now, cfg, params, own, *, mode, ignored):
        seen.append((own.liquid, own.bankroll))
        return [], {"free_slots": 1}

    monkeypatch.setattr(screener, "run_screen", screen)
    acct = study.PaperAccount("large", opening_cash=100_000_000)
    assert acct.menu(baseline, Params(), ["baseline only"], tmp_path, {}) == []
    assert seen == [(100_000_000, 100_000_000)]
    assert acct.finish()["account"]["ending_cash_gp"] == 100_000_000
