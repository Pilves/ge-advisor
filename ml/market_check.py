"""Frozen crossing backtest. Standard repository ML environment; output aggregate metrics only."""

import argparse
import gzip
import hashlib
import json
import sqlite3
import statistics
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from ge_advisor import quality
from ge_advisor.config import Config
from ge_advisor.engine import shadow
from ge_advisor.wiki_api import parse_bucket
from ml import policy_fill
from ml.build import MIN_TWO_SIDED, bid_positions
from ml.policy_fill.features import _window, frozen_model
from ml.policy_fill.metrics import adjust, metrics
from ml.policy_fill.study import read_model


def connect(path):
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def score_rows(rows):
    result = {
        "bid_rows": len(rows),
        "unique_items": len({r[0] for r in rows}),
        "item_times": len({r[:2] for r in rows}),
        "observed_rate": statistics.fmean(r[3] for r in rows),
    }
    for j, key in enumerate(("frozen", "adjusted", "constant"), 4):
        predictions = [r[j] for r in rows]
        result[key] = {
            "predicted_rate": statistics.fmean(predictions),
            **metrics([r[3] for r in rows], predictions),
        }
    return result


def evaluate(catalog_db, market_db, responses_dir):
    package = Path(policy_fill.__file__).resolve().parent
    study = read_model(package / "results/model.json")
    slot = json.loads((package.parent / "tables/ranker_points_a8.json").read_text())["slot_cash_gp"]
    table = frozen_model()
    sources = json.loads((responses_dir / "source.json").read_text())
    share = Config().suspect_share
    with closing(connect(catalog_db)) as c0:
        limits = dict(c0.execute("SELECT item_id,buy_limit FROM items WHERE buy_limit > 0"))
    data = []
    query = []
    summary = {}
    with closing(connect(market_db)) as c:
        archive_top = c.execute("SELECT MAX(ts) FROM bucket_5m").fetchone()[0]
        for source in sources:
            t = source["requested"]
            assert source["status"] == 200 and source["returned"] == t and source["n"] > 0
            payload = gzip.decompress((responses_dir / f"wiki-{t}.json.gz").read_bytes())
            if hashlib.sha256(payload).hexdigest() != source["sha256"]:
                raise ValueError(f"Response digest mismatch for bucket {t}")
            _, remote = parse_bucket(json.loads(payload), expected_ts=t)
            prices = {row.item_id: row for row in remote}
            local = {
                r[0]: r
                for r in c.execute(
                    "SELECT item_id,avg_high,high_vol,avg_low,low_vol FROM bucket_5m WHERE ts=?",
                    (t,),
                )
            }
            both = set(prices) & set(local)
            overlap = t <= archive_top
            stats = {
                "time": datetime.fromtimestamp(t, UTC).isoformat(),
                "external": len(prices),
                "archive": len(local),
                "common": len(both),
                "equal": sum(local[i] == prices[i] for i in both),
                "stored_bucket": overlap,
            }
            prior = c.execute(
                "SELECT ts,n_items FROM fetch_log WHERE endpoint='5m' AND ts<? AND fetched_at<? "
                "AND http_status=200 AND n_items>0 ORDER BY ts DESC LIMIT ?",
                (t, t, quality.TRAILING_N),
            ).fetchall()
            stats["feed_usable"] = t not in quality.flag_suspects(
                [*reversed(prior), (t, len(prices))], share
            )
            assert stats["feed_usable"]
            periods = {"5m": shadow.five_starts(t), "1h": shadow.hour_starts(t)}
            known = _window(c, "5m", periods["5m"], t, -1, share)[1].intersection(
                periods["5m"][-12:]
            )
            assert known and max(known) < t
            ids = c.execute(
                "SELECT item_id FROM bucket_5m WHERE ts IN ("
                + ",".join("?" * len(known))
                + ") AND avg_low IS NOT NULL AND avg_high IS NOT NULL "
                "GROUP BY item_id HAVING count(*)>=? ORDER BY item_id",
                (*sorted(known), MIN_TWO_SIDED),
            ).fetchall()
            subset = []
            for (i,) in ids:
                if i not in limits:
                    continue
                f = _window(c, "5m", periods["5m"], t, i, share)[0]
                h = _window(c, "1h", periods["1h"], t, i, share)[0]
                market = shadow.market_features(t, f, h)
                assert market["newest_low"] is not None and market["med_low"] is not None
                for position, bid in bid_positions(market["newest_low"], market["med_low"]).items():
                    quantity = max(1, min(limits[i], slot // bid))
                    features = shadow.bid_features(t, f, market, bid, quantity)
                    p = shadow.probability(table, market | features)
                    out = prices.get(i)
                    y = int(
                        out is not None
                        and (out.low_vol or 0) > 0
                        and out.avg_low is not None
                        and out.avg_low <= bid
                    )
                    subset.append(
                        (
                            i,
                            t,
                            position,
                            y,
                            p,
                            adjust(p, study["log_odds_offset"]),
                            study["overall_rate"],
                        )
                    )
            query.append(stats)
            data.extend(subset)

        overlap_times = {s["requested"] for s in sources if s["requested"] <= archive_top}
        for key, rows in [
            ("seven", [r for r in data if r[1] in overlap_times]),
            ("after_archive", [r for r in data if r[1] not in overlap_times]),
        ]:
            summary[key] = score_rows(rows)
            summary[key]["positions"] = {
                pos: score_rows([r for r in rows if r[2] == pos])
                for pos in sorted({r[2] for r in rows})
            }
            summary[key]["each_time"] = {
                str(t): score_rows([r for r in rows if r[1] == t])
                for t in sorted({r[1] for r in rows})
            }
    return {"source_checks": query, "metrics": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-db", type=Path, required=True)
    parser.add_argument("--market-db", type=Path, required=True)
    parser.add_argument("--responses", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(args.catalog_db, args.market_db, args.responses), indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
