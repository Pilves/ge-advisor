"""Compare overnight paper orders in a dated read-only snapshot or prepared archive."""

import argparse
import json
from pathlib import Path

from ge_advisor import quality
from ml.overnight.menu import CAPITALS, START, menu
from ml.overnight.model import ARMS, pick, score
from ml.roundtrip.market import DAY, EPOCH, HOUR, Grid, Market, _collect, digest, midnight

DEFAULT = Path(__file__).resolve().parents[1] / "artifacts" / "overnight-20261202.json"


class Evening(Market):
    """The native overnight rule needs one more day of baseline than the active trader."""

    def _snapshot(self, source, ts):
        self.start, self.stop = ts - 15 * DAY, ts
        if self.start < EPOCH:
            raise ValueError("Not enough post-epoch data")
        self.meta = {"start": self.start, "stop": ts, "reconstruct_before": 0}
        raw, logs = _collect([source], max(EPOCH, self.start - 2 * quality.TRAILING_N * HOUR), ts)
        self._catalogues(raw)
        self.catalogue(ts)
        self.hour = Grid.recent(source, "1h", self.index, logs["1h"], ts, 15 * DAY, defer=True)
        self._source, self._hour_log = source, logs["1h"]


def boards(market, at, capital, model):
    if at < market.meta["reconstruct_before"]:
        raise ValueError("Use recorded receipts for comparisons")
    frame, audit = menu(market, at, (capital,))
    if max(audit["catalogue"], audit["latest"]) >= at:
        raise ValueError("Late catalogue or hourly receipt")
    scored = score(model, frame)
    names = {i: name for i, name, _, _ in market.catalogue(at)[1]}
    fields = [
        "item_id",
        "name",
        "bid",
        "ask",
        "qty",
        "depth",
        "unit_profit",
        "purchase",
        "held",
        "markdown",
        "expected_gp",
    ]
    orders = {}
    for key in ARMS:
        b = pick(scored, key).copy()
        b["name"] = b.item_id.map(names)
        orders[key] = b[fields].to_dict("records")
    return dict(paper_only=True, at=at, capital=capital, audit=audit, picks=orders)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--evening", type=midnight, required=True, help="UTC date YYYY-MM-DD")
    parser.add_argument("--capital", type=int, choices=CAPITALS, default=100_000_000)
    parser.add_argument("--model", type=Path, default=DEFAULT)
    args = parser.parse_args()
    at = args.evening + START
    if args.snapshot.is_file():
        market = Evening(args.snapshot, as_of=at)
    else:
        market = Market(args.snapshot)
    result = boards(market, at, args.capital, json.loads(args.model.read_bytes()))
    result["model"] = digest(args.model)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
