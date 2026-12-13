"""Shared call sequence for Python and PyO3 scoring timings.

Invoked by rust_score_parity.py through the isolated wheel interpreter. The
private JSON pipe carries a previously captured, empty-account market batch.
Building the Python input records and emitting output are outside the timed
region. Each evaluate and rank call includes the complete Python API boundary.
"""

import cProfile
import json
import sys
import time
from contextlib import nullcontext

from ge_advisor.engine import max_order, overnight_rule, score
from ge_advisor.engine.model import Bucket, Context, ItemData, Params, UpdateWindow


def measure(batch: dict, *, profile: bool):
    params, ctx, mode = batch["params"], batch["ctx"], batch["mode"]
    items, overrides = batch["items"], batch["item_params"]
    session = mode == "session"
    evaluate = score.evaluate if session else overnight_rule.evaluate
    prefilter = [score.prefilter(item, params, ctx.now) for item in items] if session else None
    with cProfile.Profile() if profile else nullcontext():
        start = time.perf_counter_ns()
        evaluated = [evaluate(item, overrides.get(item.item_id, params), ctx) for item in items]
        middle = time.perf_counter_ns()
        ranked, meta = score.rank_plan(evaluated, params, ctx, batch["free_slots"], mode)
        end = time.perf_counter_ns()
    rows = max_order.volume_flips(ranked, params, ctx) if session else []
    return (
        dict(prefilter=prefilter, evaluated=evaluated, ranked=ranked, meta=meta, volume_flips=rows),
        dict(evaluate_ms=(middle - start) / 1e6, rank_ms=(end - middle) / 1e6),
    )


def _records(batch: dict) -> dict:
    """Restore the public dataclasses before measuring either operation."""
    batch["params"] = Params(**batch["params"])
    batch["item_params"] = {int(i): Params(**p) for i, p in batch["item_params"].items()}
    ctx = batch["ctx"]
    ctx["update_window"] = UpdateWindow(**ctx["update_window"])
    batch["ctx"] = Context(**ctx)
    for i, row in enumerate(batch["items"]):
        for series in ("recent", "baseline"):
            row[series] = tuple(Bucket(**b) for b in row[series])
        if row["baseline_ts"] is not None:
            row["baseline_ts"] = frozenset(row["baseline_ts"])
        if row["latest"] is not None:
            row["latest"] = tuple(row["latest"])
        row["recent_ts"] = tuple(row["recent_ts"])
        batch["items"][i] = ItemData(**row)
    return batch


def main():
    if "ge_advisor._ge" not in sys.modules or "ge_advisor.engine._bridge" not in sys.modules:
        raise ValueError("The wheel interpreter must import the native engine")
    batch = _records(json.load(sys.stdin))
    result, timing = measure(batch, profile=False)
    json.dump(
        {"result": result, "timing": timing, "python": sys.version.split()[0]},
        sys.stdout,
        default=vars,
        separators=(",", ":"),
    )


if __name__ == "__main__":
    main()
