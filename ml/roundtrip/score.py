"""Generate size-specific out-of-sample predictions, independently of wallet history."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ml.roundtrip.market import DAY, Market, digest, midnight
from ml.roundtrip.quotes import path_for, read_day
from ml.roundtrip.selection import options


def batches(market, frame, model, capital, slots, *, fills=None):
    """Run whole menus in batches to bound the feature matrix in memory."""
    for _, batch in frame.groupby(frame.ts // 7200, sort=True):
        actions = options(market, batch, model, capital, slots, fills=fills)
        if not actions.empty:
            yield actions


def check_pair(quotes, actions, cfg):
    """An old or partial score file must not become a new experiment."""
    record = actions.with_suffix(".json")
    if not record.is_file() or json.loads(record.read_bytes()) != {
        **cfg,
        "quotes": digest(quotes),
        "scores": digest(actions),
    }:
        raise ValueError(f"{actions.name} does not match the quote panel or score settings")


def score(market_dir, quotes, model_path, out, start, stop, capital, slots, *, fill_path=None):
    market = Market(market_dir)
    model = json.loads(model_path.read_bytes())
    fills = json.loads(fill_path.read_bytes()) if fill_path is not None else None
    if fills is not None and fills["cutoff"] > start:
        raise ValueError("Cannot use an owner model fitted after the evaluation begins")
    if (
        not max(model["fit"]["cutoff"], market.meta["reconstruct_before"])
        <= start
        < stop
        <= market.stop
    ):
        raise ValueError("Grading requires recorded quotes after the fit cutoff")
    if json.loads((quotes / "quotes.json").read_bytes()) != {
        "market": digest(market_dir / "manifest.json"),
        "stride": 300,
    }:
        raise ValueError("Rebuild five-minute panels from this market")
    cfg = {
        "model": digest(model_path),
        "market": digest(market_dir / "manifest.json"),
        "capital": capital,
        "slots": slots,
        "carry_minutes": model["fit"].get("carry_minutes", 0),
        "owner_model": digest(fill_path) if fill_path else None,
        "owner_cutoff": fills["cutoff"] if fills else None,
    }
    out.mkdir(exist_ok=True, parents=True)
    spec = out / "scores.json"
    if spec.exists() and json.loads(spec.read_bytes()) != cfg:
        raise ValueError("Choose a fresh folder for this grade")
    spec.write_text(json.dumps(cfg, indent=2) + "\n")
    for day in range(start, stop, DAY):
        dest = path_for(out, day)
        source = path_for(quotes, day)
        if dest.exists():
            check_pair(source, dest, cfg)
            continue
        frame = read_day(source, day, 300)
        parts = list(batches(market, frame, model, capital, slots, fills=fills))
        result = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["ts"])
        temp = dest.with_suffix(".partial")
        result.to_parquet(temp, index=False)
        temp.replace(dest)
        record = {**cfg, "quotes": digest(source), "scores": digest(dest)}
        dest.with_suffix(".json").write_text(json.dumps(record, sort_keys=True) + "\n")
        print(f"{dest.name}: {len(result):,} scored actions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--quotes", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fill-model", type=Path, help="cap arrivals using this owner model")
    parser.add_argument("--start", type=midnight, required=True)
    parser.add_argument("--stop", type=midnight, required=True)
    parser.add_argument("--capital", type=int, default=100_000_000)
    parser.add_argument("--slots", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    score(
        args.market,
        args.quotes,
        args.model,
        args.out,
        args.start,
        args.stop,
        args.capital,
        args.slots,
        fill_path=args.fill_model,
    )


if __name__ == "__main__":
    main()
