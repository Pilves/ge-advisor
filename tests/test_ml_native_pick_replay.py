"""Regression checks for market-receipt embargoes and comparisons of engine-native tickets."""

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

from ml import native_pick_replay as replay  # noqa: E402
from ml.selloff_execution import Bar, Side  # noqa: E402

START = replay.FORWARD_START
STEP = replay.BUCKET_S


def public_tape():
    tape = replay.ExecutionTape.__new__(replay.ExecutionTape)
    tape.fetches = {t: (t + 315, 80) for t in range(START, START + 3 * 3600, STEP)}
    tape.latest = max(x[0] for x in tape.fetches.values())
    tape.trails = {(START, 1): [Bar()] * 12}
    tape.bars = {(1, t): Bar(Side(1200, 1000), Side(1700, 1000)) for t in tape.fetches}
    tape.exempt = set()
    return tape


def test_native_training_requires_every_receipt_strictly_before_cutoff():
    tape = public_tape()
    ticket = {"ts": START, "item_id": 1, "bid": 1250, "ask": 1500, "qty": 4}
    cutoff = START + 2 * 3600 + 100
    last = START + 2 * 3600 - STEP
    tape.fetches[last] = (cutoff, 80)
    rows, _ = tape.outcomes(START, [ticket], replay.SCENARIOS[0], tape.known(cutoff), cutoff)
    assert rows[0]["label_available_at"] is None
    rows, _ = tape.outcomes(
        START, [ticket], replay.SCENARIOS[0], tape.known(cutoff + 1), cutoff + 1
    )
    assert rows[0]["label_available_at"] == cutoff
    assert rows[0]["valid_market_buckets"] == 24
    assert rows[0]["bought"] > 0
    assert (
        rows[0]["realized_matched_gp"]
        == rows[0]["net_cash_flow_gp"] + ticket["bid"] * rows[0]["inventory"]
    )


def test_unelapsed_and_feed_outages_do_not_become_zero_profit_trades():
    tape = public_tape()
    assert tape.outcomes(START, [], replay.SCENARIOS[0], {}, START + 3600) == ([], "open_exit")
    assert tape.outcomes(START, [], replay.SCENARIOS[0], {}, tape.latest + 1) == (
        [],
        "no_market_window",
    )


def example_week():
    def sample():
        return {
            "common_clocks": 3,
            "arms": {
                a: {"matched_gp": 301 if a == "model" else 300, "occupied_minutes": 60}
                for a in replay.ARMS
            },
            "pairs": {
                "model-" + b: {"identical": 0, "wealth_delta_per_reserved_bounds": [2, 5]}
                for b in ("engine", "frequency")
            },
        }

    primary = sample()
    primary["all_issued_pairs"] = primary["pairs"].copy()
    primary["exclusions"] = {}
    primary["days"] = {replay.utc_date(START + d * 86400): sample() for d in range(7)}
    return primary


def test_forward_requires_winning_both_on_same_five_days_and_positive_bounds():
    week = example_week()
    assert replay.forward_verdict(week)["status"] == "eligible_for_further_evaluation"
    for i, cell in enumerate(list(week["days"].values())[:3]):
        cell["arms"]["engine" if i % 2 else "frequency"]["matched_gp"] = 301
    assert replay.forward_verdict(week)["status"] == "missed"
    week = example_week()
    week["pairs"]["model-engine"]["wealth_delta_per_reserved_bounds"][0] = 0
    assert replay.forward_verdict(week)["status"] == "missed"
    week = example_week()
    week["arms"]["frequency"]["occupied_minutes"] = 0
    assert replay.forward_verdict(week)["status"] == "incomplete"
    week = example_week()
    week["days"].popitem()
    assert replay.forward_verdict(week)["status"] == "incomplete"


def test_resolved_winners_cannot_hide_incomplete_orders_or_missing_market_windows():
    week = example_week()
    assert replay.forward_verdict(week, unsupported_input_clocks=1)["status"] == "incomplete"
    week["exclusions"]["no_frequency_training"] = 2
    assert replay.forward_verdict(week)["status"] == "incomplete"
    week["exclusions"] = {"no_market_window": 161}
    week["all_issued_pairs"]["model-engine"] = {
        "identical": 0,
        "wealth_delta_per_reserved_bounds": [-243, 12000],
    }
    assert replay.forward_verdict(week)["status"] == "missed"


def test_missing_funded_options_are_detected_before_grading(tmp_path):
    import hashlib
    import json

    def manifests(rows, exported):
        csv = tmp_path / "tickets.csv"
        csv.write_text(
            "ts,rank,item_id,bid,ask,qty,rank_ep,unit_profit\n"
            + "".join(f"{START},{rank},{item},1200,1500,1,2,270\n" for rank, item in rows)
        )
        clock_file = tmp_path / "clocks.json"
        manifest = {
            "start": START,
            "stop_exclusive": START + 3600,
            "top_k": 5,
            "candidates_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
            "clocks": [
                {
                    "ts": START,
                    "status": "order",
                    "exported": exported,
                    "item_id": 1,
                    "bid": 1200,
                    "ask": 1500,
                    "qty": 1,
                }
            ],
        }
        clock_file.write_text(json.dumps(manifest))
        return csv, clock_file

    csv, clocks = manifests([(1, 1), (2, 2)], 2)
    manifest, menus = replay.load_menus(csv, clocks)
    assert len(menus[START]) == 2
    assert manifest["manifest_sha256"] == hashlib.sha256(clocks.read_bytes()).hexdigest()
    csv.write_bytes(csv.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="does not match"):
        replay.load_menus(csv, clocks)
    with pytest.raises(ValueError, match="Missing native"):
        replay.load_menus(*manifests([(1, 1), (2, 2)], 3))
    with pytest.raises(ValueError, match="Duplicate"):
        replay.load_menus(*manifests([(1, 1), (2, 1)], 2))
