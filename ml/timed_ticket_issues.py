"""Export frozen October one-slot tickets at screen time, with explicit placement delays."""

import argparse
import hashlib
import math
import os
import sys
import tempfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path

VINTAGE = "ff96892b1591f9ccab80c7c1a75836b2af759107"
RAW_INPUTS = (
    "qty",
    "bid",
    "unit_profit",
    "rank_ep",
    "e_buy_rank",
    "e_sell_rank",
    "touch_rate_buy",
    "touch_rate_sell",
    "margin_fraction",
    "vol_ratio",
)
VINTAGE_TREE = "3225d8f2c5ae99a52fe8cf9505dcc5e413b05d9ccfcff9150bb53c7cb1fb01bf"
TRAIN_MANIFEST = "9c0ffb4f61d6b27d504e2d0f382c49711f22d85651f001c00bab6b70c0b140f2"
FIVE, HOUR, CAPITAL = 300, 3600, 2_500_000


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_vintage(folder):
    """Digest of relative paths and bytes of the 290 registered revision's archived files."""
    checksum = hashlib.sha256()
    files = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
    for name in files:
        checksum.update(name.encode() + b"\0" + bytes.fromhex(sha(folder / name)))
    if checksum.hexdigest() != VINTAGE_TREE:
        raise ValueError(f"Expected the immutable {VINTAGE} screener archive")


def issue_support(shown, latest_receipts, known, delays, cutoff):
    newest = (shown - 315 - 1) // FIVE * FIVE
    trailing = range(newest - 11 * FIVE, newest + FIVE, FIVE)
    missing = [u for u in trailing if u not in known or known[u] >= shown]
    reasons = []
    if missing:
        reasons.append("incomplete_preissue_5m_history")
    if latest_receipts["1h"] is None:
        reasons.append("no_preissue_hourly_receipt")
    if shown + max(delays) + 2 * HOUR >= cutoff:
        reasons.append("two_hour_horizon_reaches_training_cutoff")
    return {
        "shown_ts": shown,
        "last_receipt_before_show": latest_receipts,
        "latest_eligible_trailing_5m_receipt": max(
            (known[u] for u in trailing if u in known and known[u] < shown),
            default=None,
        ),
        "expected_trailing_5m_starts": [trailing.start, newest],
        "missing_trailing_5m_starts": missing,
        "exclusions": reasons,
    }


def ticket_rows(clock, candidates, orders, features, delays):
    by_item = {o["item_id"]: o for o in orders}
    if len(by_item) != len(orders):
        raise ValueError("Native alternatives repeated an item")
    if len(candidates) != 5:
        return [], "fewer_than_five_families"
    tickets = []
    for rank, candidate in enumerate(candidates, 1):
        o = by_item[candidate.item_id]
        try:
            if not all(math.isfinite(o[k]) for k in RAW_INPUTS):
                return [], "incomplete_model_inputs"
            vector = list(features(o))
            if len(vector) != 10 or not all(map(math.isfinite, vector)):
                raise ValueError("Invalid vector")
        except (KeyError, TypeError, ValueError, ArithmeticError):
            return [], "incomplete_model_inputs"
        if o["bid"] * o["qty"] > CAPITAL or min(o["qty"], o["bid"]) <= 0 or o["ask"] <= o["bid"]:
            raise ValueError("Invalid or unfunded native ticket")
        tickets.append(
            {k: o[k] for k in ("item_id", "bid", "ask", "qty", "buy_limit_group")}
            | {
                "shown_ts": clock,
                "rank": rank,
                "native_rank": o["rank"],
                "features": vector,
            }
        )
    families = {
        ("group", r["buy_limit_group"])
        if r["buy_limit_group"] is not None
        else ("item", r["item_id"])
        for r in tickets
    }
    if len(families) != 5:
        raise ValueError("Five-family selector returned alternatives with a shared allowance")
    return [dict(r, placed_ts=clock + delay) for delay in delays for r in tickets], None


def collect_issues(fit, max_order, source_dir, output, phases, delays, hours):
    if (
        not phases
        or not delays
        or not hours
        or any(not 0 <= p < FIVE for p in phases)
        or any(d < 0 for d in delays)
        or any(not 0 <= h < 24 for h in hours)
    ):
        raise ValueError(
            "Use positive clock sets, phases 0–299, nonnegative delays and UTC hours 0–23"
        )
    if sha(source_dir / "manifest.json") != TRAIN_MANIFEST:
        raise ValueError("Expected the registered October 11–17 physical training prefix")
    if output.is_relative_to(source_dir):
        raise ValueError("Output must be separate from the immutable training source")
    market, source, source_sha = fit.training_source(source_dir, preflight=False)
    params = asdict(fit.settings.load_params("session"))
    if fit.hash_bytes(fit.data_bytes(params)) != fit.SESSION_PARAMS_SHA:
        raise ValueError("Registered neutral session parameters changed")
    first, cutoff, day = (source[k] for k in ("first_train_issue", "cutoff_exclusive", "fit_day"))
    shown_times = [
        h + p for h in range(first, day, HOUR) if h // HOUR % 24 in hours for p in phases
    ]
    # Empty menus load only the qualifying receipt calendar; issue eligibility never reads outcomes.
    calendar = fit.replay.ExecutionTape(market, {first: []})
    decisions = {}
    with fit.open_snapshot(market, market_only=True) as con:
        for t in shown_times:
            recent = dict(
                con.execute(
                    "SELECT endpoint,max(fetched_at) FROM fetch_log WHERE "
                    "endpoint IN ('5m','1h') AND fetched_at<? GROUP BY endpoint",
                    (t,),
                )
            )
            decisions[t] = issue_support(
                t,
                {p: recent.get(p) for p in ("5m", "1h")},
                calendar.known(t),
                delays,
                cutoff,
            )
    supported = {t for t, c in decisions.items() if not c["exclusions"]}
    rows = []

    def collect(clock, ranked, actual, ctx):
        t = clock["ts"]
        if t not in supported:
            return
        if (
            (ctx.now, ctx.bankroll, ctx.liquid, ctx.slots) != (t, CAPITAL, CAPITAL, 1)
            or clock["latest_rows"]
            or clock["catalogue"] >= t
        ):
            raise ValueError("Unexpected neutral account, latest ticks, or catalogue date")
        c = decisions[t]
        c["catalogue_effective_ts"] = clock["catalogue"]
        c["native_status"] = clock["status"]
        if clock["status"] == "order":
            alternatives = fit.native.alternatives(clock, ranked, actual, ctx, None)
            emitted, reason = ticket_rows(
                t, max_order.top_offers(ranked, 5), alternatives, fit.features, delays
            )
            rows.extend(emitted)
            if reason:
                c["exclusions"].append(reason)
        else:
            c["exclusions"].append(clock["status"])
        print(f"Screen {t}: {clock['status']}", flush=True)

    # The vintage's first requested clock fixes its three-day and monthly history anchors.
    clocks = sorted({first, *supported})
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="timed-screen-") as scratch:
        screened = fit.replay_engine(
            clocks,
            market,
            [market],
            Path(scratch),
            on_screen=collect,
            include_market_catalogue=False,
        )
    if [r["ts"] for r in screened] != clocks:
        raise ValueError("Vintage did not return the requested clocks")
    for r in screened:
        c = decisions.get(r["ts"])
        if c is not None and r["ts"] in supported and "native_status" not in c:
            c["exclusions"].append(r["status"])
    n = sum(not c["exclusions"] for c in decisions.values())
    if len(rows) != n * len(delays) * 5:
        raise ValueError("Incomplete issued menu or placement scenario")
    return {
        "schema": "timed-native-issues-v1",
        "rows": rows,
        "clocks": list(decisions.values()),
        "nominated_screens": len(shown_times),
        "issued_screens": n,
        "exclusion_counts": dict(
            Counter(reason for c in decisions.values() for reason in c["exclusions"])
        ),
        "phase_seconds": phases,
        "placement_delay_seconds": delays,
        "utc_hours": hours,
        "capital_gp": CAPITAL,
        "slots": 1,
        "rows_per_menu": 5,
        "training_cutoff_exclusive": cutoff,
        "screen_anchor_ts": first,
        "observation_horizon_seconds": 2 * HOUR,
        "metadata": {
            "cutoff_exclusive": cutoff,
            "vintage_git": VINTAGE,
            "vintage_files_sha256": VINTAGE_TREE,
            "training_manifest_sha256": source_sha,
            "market_sha256": source["market_sha256"],
            "real_acquisition_receipts_sha256": source["receipt_bytes_sha256"],
            "timing": source["timing"],
            "modeled_training_lags": source["modeled_training_lags"],
            "catalogue_sha256": source["catalogue_sha256"],
            "catalogue_projection_effective_at": source["catalogue_projection_effective_at"],
            "catalogue_projection_actual_at": source["catalogue_projection_actual_at"],
            "session_params_sha256": fit.SESSION_PARAMS_SHA,
            "session_params": params,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vintage",
        type=Path,
        required=True,
        help="Archived ff96892b ml/, src/, research/ tree",
    )
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase-seconds", type=int, nargs="+", default=[30])
    parser.add_argument("--placement-delay-seconds", type=int, nargs="+", required=True)
    parser.add_argument("--utc-hours", type=int, nargs="+", default=list(range(24)))
    args = parser.parse_args()
    # Also support python -m from a newer checkout without importing any of its engine.
    if not sys.flags.isolated or not sys.dont_write_bytecode or "ml" in sys.modules:
        os.execv(
            sys.executable,
            [sys.executable, "-I", "-B", str(Path(__file__).resolve()), *sys.argv[1:]],
        )
    vintage = args.vintage.resolve()
    verify_vintage(vintage)
    sys.path[:0] = [str(vintage), str(vintage / "src")]
    from ge_advisor.engine import max_order
    from ml import october_wallet_fit as fit

    output = args.output.resolve()
    if output.is_relative_to(vintage) or output.is_relative_to(args.train_dir.resolve()):
        parser.error("Output must be separate from the immutable source and runtime")
    output.parent.mkdir(parents=True, exist_ok=True)
    result = collect_issues(
        fit,
        max_order,
        args.train_dir.resolve(),
        output,
        *(
            sorted(set(values))
            for values in (
                args.phase_seconds,
                args.placement_delay_seconds,
                args.utc_hours,
            )
        ),
    )
    result["generator_sha256"] = sha(Path(__file__))
    data = fit.data_bytes(result)
    with tempfile.NamedTemporaryFile(
        dir=output.parent, prefix=output.name + "-", delete=False
    ) as f:
        f.write(data)
        f.flush()
        os.fchmod(f.fileno(), 0o444)
        temp = Path(f.name)
    try:
        os.link(temp, output)
    except FileExistsError:
        if output.read_bytes() != data:
            raise ValueError("Output already exists with different issues or provenance") from None
    finally:
        temp.unlink()
    print(
        f"{result['issued_screens']} screens, {len(result['rows'])} tickets in {output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
