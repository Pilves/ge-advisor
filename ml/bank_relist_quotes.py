"""Reconstruct neutral native issue terms from dated catalogues and recorded receipts."""

import argparse
from contextlib import closing
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from ml.ranker_refit_build import write_json
from ml.selloff_trial import digest


def reconstruct(source, start, catalogues, out):
    from research.engine_lab import account, market, path, speed
    from research.ticket_lab import menus

    day = 86400
    clocks = range(start + 30, start + day, 1800)
    params = path.session_params({})
    quotes = []
    with (
        TemporaryDirectory(dir=out.parent) as work,
        closing(
            market.Market(
                source,
                Path(work),
                clocks[0],
                clocks[-1],
                receipts="recorded",
                catalogues=tuple(catalogues),
                dated=True,
                until=start + day + 1,
                baseline_days=params.baseline_days,
            )
        ) as sim,
    ):
        for ts in clocks:
            if (ts - clocks[0]) % 3600 == 0:
                speed.uninstall()
                speed.install()
            if not sim.advance(ts):
                continue
            ranked, info = account.screen(menus.NEUTRAL, ts, params, sim.cfg)
            if info.get("stale"):
                continue
            for ticket in menus.menu(ranked, ts, params):
                quotes.append(
                    (
                        ts,
                        ticket["item_id"],
                        ticket["rank_v1"],
                        ticket["bid"],
                        ticket["ask"],
                        ticket["qty_S1"],
                    )
                )
    rows = pd.DataFrame(quotes, columns=["ts", "item_id", "rank_v1", "bid", "ask", "qty_S1"])
    rows.to_parquet(out, index=False)
    write_json(
        out.with_suffix(".json"),
        dict(
            rows=len(rows),
            clocks=rows.ts.nunique(),
            quote_sha256=digest(out),
            market_sha256=digest(source),
            catalogue_sha256=[digest(p) for p in catalogues],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", type=Path, required=True)
    parser.add_argument("--day", type=date.fromisoformat, required=True)
    parser.add_argument("--catalogue", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start = (args.day - date(1970, 1, 1)).days * 86400
    outputs = {args.out.resolve(), args.out.with_suffix(".json").resolve()}
    if len(outputs) != 2 or outputs.intersection(
        p.resolve() for p in (args.market, *args.catalogue)
    ):
        parser.error("Choose separate quote, manifest and market paths")
    reconstruct(args.market, start, args.catalogue, args.out)


if __name__ == "__main__":
    main()
