"""Export the current neutral session engine's single-slot alternatives from dated receipts."""

import argparse
import csv
import json
import tempfile
from collections import Counter
from pathlib import Path

from ge_advisor.config import Config
from ge_advisor.engine import max_order
from ml.replay_session_engine import run as replay
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

NUMBERS = {
    "e_buy_rank": "E_buy_rank",
    "e_sell_rank": "E_sell_rank",
    "buy_limit": "buy_limit",
    "limit_remaining": "limit_remaining",
    "expected_sold_units": "expected_sold_units",
    "e_buy": "E_buy",
    "e_sell": "E_sell",
    "touch_rate_buy": "touch_rate_buy",
    "touch_rate_sell": "touch_rate_sell",
    "vol_ratio": "vol_ratio",
    "margin_fraction": "margin_fraction",
}
COLUMNS = [
    "ts",
    "rank",
    "item_id",
    "bid",
    "ask",
    "qty",
    "rank_ep",
    "e_buy_rank",
    "e_sell_rank",
    "ep",
    "unit_profit",
    "capital_tied",
    "buy_limit",
    "limit_remaining",
    "expected_sold_units",
    "e_buy",
    "e_sell",
    "touch_rate_buy",
    "touch_rate_sell",
    "buy_limit_group",
    "vol_ratio",
    "margin_fraction",
]
TERMS = ("item_id", "bid", "ask", "qty")


def alternatives(row, ranked, params, ctx, top_k):
    """Preserve the returned rank order; size each alternative as the only selected slot."""
    tickets = []
    for c in ranked:
        if not c.passed:
            continue
        # Isolated alternatives may share an allowance with one another. Only one will be placed.
        (sized,), _ = max_order.plan([c], params, ctx, slots=1)
        if not sized.selected or sized.qty <= 0:
            continue
        tickets.append(
            {
                "ts": row["ts"],
                "rank": len(tickets) + 1,
                **{k: getattr(sized, k) for k in TERMS},
                "rank_ep": max_order.rank_ep(sized),
                "ep": sized.ep,
                "unit_profit": sized.unit_profit,
                "capital_tied": sized.capital_tied,
                "buy_limit_group": sized.buy_limit_group,
                **{k: sized.numbers.get(source) for k, source in NUMBERS.items()},
            }
        )
        if len(tickets) == top_k:
            break
    if bool(tickets) != (row["status"] == "order") or (
        tickets and any(tickets[0][k] != row[k] for k in TERMS)
    ):
        raise ValueError("First candidate differs from the selected native plan")
    return tickets


def provenance(market, catalogues, rows, reference):
    """Fingerprint the input files and verify independent previously reconstructed winners."""
    result = {
        "source_sha256": {str(path): digest(path) for path in dict.fromkeys([market, *catalogues])},
        "status_counts": dict(Counter(r["status"] for r in rows)),
    }
    if reference is None:
        return result
    previous = json.loads(reference.read_text())
    if isinstance(previous, dict):
        previous = previous["clocks"]
    current = {r["ts"]: r for r in rows}
    common = [r for r in previous if r["ts"] in current]
    if not common or len({r["ts"] for r in common}) != len(common):
        raise ValueError("Expected a native reference with unique overlapping clocks")
    same_metadata = 0
    for expected in common:
        actual = current[expected["ts"]]
        fields = ("status", *TERMS) if expected["status"] == "order" else ("status",)
        if any(actual.get(k) != expected[k] for k in fields):
            raise ValueError(f"Independent native reference differs at {expected['ts']}")
        same_metadata += all(actual.get(k) == v for k, v in expected.items() if k != "exported")
    result["native_reference"] = {
        "path": str(reference),
        "sha256": digest(reference),
        "compared_clocks": len(common),
        "identical_orders": sum(r["status"] == "order" for r in common),
        "identical_original_rows": same_metadata,
    }
    return result


def export(
    start,
    stop,
    market,
    catalogues,
    output,
    *,
    top_k=None,
    reference=None,
    include_market_catalogue=True,
    catalogue_available_at=None,
):
    if start % 3600 or stop % 3600 or not Config().model_epoch <= start < stop:
        raise ValueError("Use a nonempty post-epoch interval of whole UTC hours")
    if top_k is not None and (type(top_k) is not int or top_k <= 0):
        raise ValueError("top_k must be positive")
    with open_snapshot(market, market_only=True) as conn:
        latest = conn.execute(
            "SELECT max(fetched_at) FROM fetch_log "
            "WHERE endpoint='5m' AND http_status=200 AND n_items>0"
        ).fetchone()[0]
    if latest is None or stop - 3600 > latest:
        raise ValueError("The market snapshot must already cover the last requested issue hour")
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    with tempfile.TemporaryDirectory(dir=output, prefix="native-replay-") as stage:
        scratch = Path(stage)
        csv_file = scratch / "native-candidates.csv"
        with csv_file.open("w", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=COLUMNS)
            writer.writeheader()

            def on_screen(row, ranked, params, ctx):
                tickets = alternatives(row, ranked, params, ctx, top_k)
                writer.writerows(tickets)
                counts[row["ts"]] = len(tickets)

            rows = replay(
                range(start, stop, 3600),
                market,
                catalogues,
                scratch,
                on_screen=on_screen,
                include_market_catalogue=include_market_catalogue,
                catalogue_available_at=catalogue_available_at,
            )
        for row in rows:
            row["exported"] = counts.get(row["ts"], 0)
        report = {
            "start": start,
            "stop_exclusive": stop,
            "top_k": top_k,
            "candidates_sha256": digest(csv_file),
            **provenance(market, catalogues, rows, reference),
            "market": str(market),
            "catalogues": [str(p) for p in catalogues],
            "clocks": rows,
        }
        if not include_market_catalogue or catalogue_available_at:
            report["market_catalogue_included"] = include_market_catalogue
            report["catalogue_available_at"] = {
                str(path): stamp for path, stamp in (catalogue_available_at or {}).items()
            }
        manifest = scratch / "native-clocks.json"
        manifest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        csv_file.replace(output / csv_file.name)
        manifest.replace(output / manifest.name)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", type=Path, required=True)
    parser.add_argument("--catalogue", type=Path, action="append", default=[])
    parser.add_argument(
        "--start", type=int, required=True, help="First UTC epoch second, inclusive"
    )
    parser.add_argument("--stop", type=int, required=True, help="First excluded UTC epoch second")
    parser.add_argument("--top-k", type=int, help="Maximum alternatives per clock (default: all)")
    parser.add_argument("--output", type=Path, required=True, help="Research output directory")
    parser.add_argument(
        "--reference-picks", type=Path, help="Prior native replay for rank-one validation"
    )
    args = parser.parse_args()
    export(
        args.start,
        args.stop,
        args.market,
        args.catalogue,
        args.output,
        top_k=args.top_k,
        reference=args.reference_picks,
    )


if __name__ == "__main__":
    main()
