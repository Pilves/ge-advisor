"""Forecast a new 3% hourly seller-price drop from an offline official market checkpoint."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ge_advisor.engine.shadow import HOUR_KNOWN_S
from ml import hourly_regime as hourly
from ml import technical_item_effects as item_model
from ml import technical_signals as model
from ml.price_ranges import availability
from ml.selloff_order_trial import snapshot_orders
from ml.selloff_trial import seal


def score_hour(market, issue, *, as_of=None, include_item_effects=False):
    """Refit at the issue day's UTC midnight and return raw probabilities and one watch per arm.

    issue and as_of are Unix seconds. Records used to predict must have arrived strictly before
    both the physical as-of ceiling and the issue. Writing this output later is a dated replay.
    """
    started = int(time.time())
    if type(issue) is not int or issue % hourly.HOUR or not hourly.EPOCH < issue < 2**63:
        raise ValueError("issue must be a whole post-epoch UTC hour in Unix seconds")
    if as_of is None:
        as_of = started
    if type(as_of) is not int or not hourly.EPOCH < as_of <= started:
        raise ValueError("as_of must be a post-epoch Unix timestamp no later than the current time")
    input_cutoff = min(issue, as_of)
    newest = issue - 2 * hourly.HOUR
    if newest + HOUR_KNOWN_S > input_cutoff:
        raise ValueError("latest feature hour has not reached its publication allowance")

    tape, meta = hourly.read_tape(market, pilot=False, post_end=issue - hourly.HOUR)
    if meta["last"] != newest:
        raise ValueError("checkpoint lacks the latest required hourly bucket")
    clock = model.read_clock(market, meta)
    valid = availability(*clock, input_cutoff)
    i = (issue - meta["first"]) // hourly.HOUR
    # The final input bar is two hours before issue. The blind and future target bars
    # are outside this tape and the empty outcome mask permits no outcome join.
    candidates = model.decision(tape, meta, i, valid, np.zeros_like(valid))
    if candidates is None:
        raise ValueError("no complete as-of feature window or eligible candidates at this hour")

    fit = issue // hourly.DAY * hourly.DAY
    train_cutoff = fit - 4 * hourly.HOUR
    known = availability(*clock, train_cutoff)
    train = model.sample(
        tape, meta, clock, meta["first"], train_cutoff, market_valid=known, grade_valid=known
    )
    with threadpool_limits(limits=1):
        scores, stats = model.forecast(train, candidates, fit)
        if include_item_effects:
            extra, _ = item_model.forecast(train, candidates, fit)
            if not scores[["ts", "item_id", "item"]].equals(extra[["ts", "item_id", "item"]]):
                raise ValueError("Item-effect comparison changed the common candidates or baseline")
            for column in ("identity", "identity_ta", "identity_watch", "identity_ta_watch"):
                scores[column] = extra[column]
    info = {
        "model": "hourly-technical-signals-v1",
        "primary_arm": "combined",
        "item_effects_included": include_item_effects,
        "generated_at": int(time.time()),
        "issue": issue,
        "input_receipts_before": input_cutoff,
        "feature_first_hour": issue - 13 * hourly.HOUR,
        "feature_last_hour": newest,
        "latest_feature_receipt": int(clock[1][i - 13 : i - 1].max()),
        "target_first_hour": issue + hourly.HOUR,
        "target_last_hour": issue + 2 * hourly.HOUR,
        "fit": fit,
        "training_receipts_before": train_cutoff,
        "market_sha256": meta["snapshot_sha256"],
        **stats,
    }
    return info, scores


def seal_paper_hour(market, issue, path, *, as_of=None):
    """Seal pre-issue forecasts and limit order terms once, without altering the market store."""
    if time.time() >= issue:
        raise ValueError("The hour has begun; use the ordinary scorer for a dated replay")
    if path.exists():
        raise FileExistsError(path)
    info, scores = score_hour(market, issue, as_of=as_of, include_item_effects=True)
    watches = [c for c in scores if c.endswith("_watch")]
    selected = scores[scores[watches].any(axis=1)]
    picks = selected[["item_id", "reference_gp", *watches]].to_dict("records")
    orders = snapshot_orders(market, issue, picks, now=info["input_receipts_before"])
    record = {
        **info,
        "issued_at": int(time.time()),
        "orders": orders,
        "rows": scores.to_dict("records"),
    }
    seal(path, record, deadline=issue, clock=time.time)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("market", type=Path, help="Immutable local official-market checkpoint")
    p.add_argument("issue", type=int, help="Whole-hour UTC Unix timestamp to score")
    p.add_argument(
        "--as-of", type=int, help="Optional earlier ceiling on receipt time, Unix seconds"
    )
    p.add_argument("--format", choices=("json", "csv"), default="json")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument(
        "--include-item-effects",
        action="store_true",
        help="Include both regularized item-intercept models in ordinary output",
    )
    choice.add_argument(
        "--seal", type=Path, help="Write all seven arms and paper orders once before issue"
    )
    args = p.parse_args()
    try:
        if args.seal is not None:
            record = seal_paper_hour(args.market, args.issue, args.seal, as_of=args.as_of)
            print(
                f"Sealed {len(record['rows'])} candidates and {len(record['orders'])} paper orders"
            )
            return
        info, scores = score_hour(
            args.market,
            args.issue,
            as_of=args.as_of,
            include_item_effects=args.include_item_effects,
        )
    except (FileNotFoundError, FileExistsError, TimeoutError, ValueError) as exc:
        p.error(str(exc))
    if args.format == "csv":
        scores.assign(**info).to_csv(sys.stdout, index=False)
    else:
        print(json.dumps({**info, "rows": scores.to_dict("records")}, allow_nan=False))


if __name__ == "__main__":
    main()
