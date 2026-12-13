"""Re-run the same wallets with learned and mechanical choices on every proposed increase."""

import argparse
import json
from functools import partial
from pathlib import Path

from ml import bid_replay
from ml.merchant import forward
from ml.revision import decision, model
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import digest
from ml.roundtrip.quotes import path_for
from ml.selloff_trial import seal

DEFAULT = Path(__file__).resolve().parents[1] / "artifacts" / "revision-20261202.json"


def extra(fitted, market, start, stop):
    model.validate(fitted)
    if start < fitted["fit"]["cutoff"]:
        raise ValueError("Cannot use the revision model before its training cutoff")

    def decide(policy, old, new, at, params):
        x = decision.evidence(market, old, new, at, params)
        return model.decide(fitted["heads"], x, policy)

    return {
        name: decision.factory(market, stop, partial(decide, name)) for name in model.PRICE_OF_TIME
    }


def run(archive, start, stop, capital, mode, quotes, actions, path):
    fitted = json.loads(path.read_bytes())
    if actions is None:
        _, assets = forward.bundled()
    else:
        assets = json.loads(path_for(actions, start).with_suffix(".json").read_bytes())["models"]
    if fitted["reference"] != assets["resale"]:
        raise ValueError("Use the matching dated resale model")
    result = bid_replay.run(
        archive, start, stop, capital, mode, quotes, actions, extra=partial(extra, fitted)
    )
    result["model"] = digest(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=instant, required=True)
    parser.add_argument("--stop", type=instant, required=True)
    parser.add_argument("--quotes", type=Path)
    parser.add_argument("--actions", type=Path)
    parser.add_argument("--capital", type=int, default=100_000_000)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--mode", choices=("g0b", "0.5", "1.0"), default="g0b")
    args = parser.parse_args()
    result = run(
        args.archive,
        args.start,
        args.stop,
        args.capital,
        args.mode,
        args.quotes,
        args.actions,
        args.model,
    )
    seal(args.out, result)


if __name__ == "__main__":
    main()
