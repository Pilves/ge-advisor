"""Export the registered deterministic exit prices for the original 12.5M funded neutral quotes."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from ge_advisor import reference_data
from ge_advisor.engine.model import Bucket
from ml import frozen_ask as ask
from ml import learned_exit_price as rule
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

ORIGINAL_SHA = "5f444d4139f5874e69a8fb93de79dd88767331fa3a29e142e839ea24b151cfbe"
MARKET_SHA = "0a91565809ba085e96b3a5e7cd0204555daf9fad6075843910860a0df344f7dd"
PROTOCOL = "2eda0f2ec214f118023fc81c8d7fb348e3cf8284"


def write_gzip(path, data):
    temp = path.with_suffix(".part")
    with (
        temp.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream,
    ):
        stream.write(json.dumps(data, separators=(",", ":"), allow_nan=False).encode())
    temp.replace(path)


def at_issue(conn, ts, wanted):
    """Read the same earlier point-in-time inputs as frozen_ask.inputs once for the whole menu."""
    window = ask.prior(ts)
    good = ask.usable_clocks(conn, "5m", window[-1], receipt_before=ts)
    known = [t for t in window if t in good]
    bars = defaultdict(list)
    for item, t, hp, hv, lp, lv in conn.execute(
        "SELECT item_id,ts,avg_high,high_vol,avg_low,low_vol FROM bucket_5m "
        "WHERE ts BETWEEN ? AND ? ORDER BY ts,item_id",
        (window[0], window[-1]),
    ):
        if t in good and item in wanted:
            bars[item].append(Bucket(t, hp, hv, lp, lv))
    return known, bars


def export(original, market, output, asset):
    if (digest(original), digest(market)) != (ORIGINAL_SHA, MARKET_SHA):
        raise ValueError(
            "Expected the original registered public market tape and neutral 12.5M menus"
        )
    output.mkdir(parents=True, exist_ok=True)
    model = ask.FrozenAsk.load(asset)
    exempt = reference_data.load_tax_exempt()
    with gzip.open(original, "rt") as f:
        source = json.load(f)
    results = {}
    scores = {}
    counts = defaultdict(Counter)
    with open_snapshot(market, market_only=True) as conn:
        for key, tickets in source.items():
            ts = int(key)
            ids = {r["item_id"] for r in tickets}
            if len(ids) != len(tickets):
                raise ValueError("Duplicate original item on one issue")
            known, bars = at_issue(conn, ts, ids)
            quotes, choices = [], []
            day = datetime.fromtimestamp(ts, UTC).date().isoformat()
            for r in tickets:
                i, bid, native, qty = (r[k] for k in ("item_id", "bid", "ask", "qty"))
                if bid * qty > 12_500_000 or r["ts"] != ts:
                    raise ValueError("Reference fixed-share ticket crossed a boundary")
                q = rule.decision(
                    model,
                    ts,
                    i,
                    bid,
                    native,
                    qty,
                    i in exempt,
                    known,
                    bars[i],
                    allow_retrospective=True,
                )
                counts[day][q.reason] += 1
                quotes.append(
                    {
                        "item_id": i,
                        "bid": bid,
                        "native_ask": native,
                        "qty": qty,
                        "alternate_ask": q.ask if q.ask != native else None,
                    }
                )
                choices.append(
                    {
                        "item_id": i,
                        "reason": q.reason,
                        "salvage_net": q.salvage_net,
                        "candidates": q.candidates,
                    }
                )
            results[key] = quotes
            scores[key] = choices
    total = sum(map(len, results.values()))
    if len(results) != 89 or total != 14666:
        raise ValueError("Registered neutral menu incomplete")
    write_gzip(output / "menu.json.gz", results)
    write_gzip(output / "scores.json.gz", scores)
    manifest = {
        "protocol_commit": PROTOCOL,
        "native_menu_sha256": ORIGINAL_SHA,
        "market_sha256": MARKET_SHA,
        "model_sha256": ask.ASSET_SHA,
        "export_sha256": digest(output / "menu.json.gz"),
        "scores_sha256": digest(output / "scores.json.gz"),
        "clock_count": len(results),
        "quote_count": total,
        "delay_seconds": rule.DELAY_S,
        "horizon_seconds": rule.HORIZON_S,
        "by_date": dict(counts),
        "total": dict(sum(counts.values(), Counter())),
    }
    temp = output / "manifest.part"
    temp.write_text(json.dumps(manifest, indent=2) + "\n")
    temp.replace(output / "manifest.json")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "market", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--asset", type=Path, default=ask.ASSET)
    args = p.parse_args()
    print(json.dumps(export(args.original, args.market, args.output, args.asset), indent=2))
