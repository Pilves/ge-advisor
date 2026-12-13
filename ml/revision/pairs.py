"""Generate accept/cancel outcomes using only supported, isolated training offers."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.resale import labels
from ml.revision import decision
from ml.roundtrip.market import STEP, Market, digest
from ml.roundtrip.outcomes import HORIZON
from ml.roundtrip.selection import Offer, family

KEYS = (
    "ts",
    "item_id",
    "scale",
    "sequence",
    "at",
    "available",
    "accept_gp",
    "cancel_gp",
    "extra_hours",
)


class Choices:
    """Observe every raise on the accepted path. Optionally decline a specific one."""

    def __init__(self, market, stop):
        self.market = market
        self.make = decision.factory(market, stop, self.judge)
        self.paths = []

    def judge(self, old, new, at, params):
        self.position += 1
        if not self.reject:
            self.paths.append(
                (at, old.bought, decision.evidence(self.market, old, new, at, params))
            )
            return True
        if self.position != self.reject:
            return True
        if self.paths[self.position - 1] != (
            at,
            old.bought,
            decision.evidence(self.market, old, new, at, params),
        ):
            raise ValueError("Both choices must start from the same observation")
        return False

    def path(self, order, issue, edge, scale, reject=0):
        self.reject = reject
        self.position = 0
        if not reject:
            self.paths.clear()
        target = labels.one(self.make, self.market, order, issue, edge, scale)
        if reject and self.position != reject:
            raise ValueError("The declined proposal was never reached")
        return target

    def ticket(self, row):
        order = Offer(row.item_id, family(row.item_id), row.bid, row.ask, row.qty, row.qty)
        accepted = []
        rows = []
        for scale in labels.SCALES:
            original = self.path(order, row.ts, row.unit_profit, scale)
            accepted.append(original)
            if bool(self.paths) != bool(original[4]):
                raise ValueError("A proposed increase was missed")
            for seq, (at, bought, features) in enumerate(self.paths, 1):
                if bought:
                    other = self.path(order, row.ts, row.unit_profit, scale, seq)
                    cancel_gp = other[-1]
                    duration = other[2] + 0.25 * other[3]
                else:
                    # No trade and an immediately released empty slot.
                    cancel_gp = 0
                    duration = (at - row.ts) / 3600
                extra = original[2] + 0.25 * original[3] - duration
                rows.append(
                    (
                        row.ts,
                        row.item_id,
                        float(scale),
                        seq,
                        at,
                        row.available,
                        original[-1],
                        cancel_gp,
                        extra,
                        *features,
                    )
                )
        prior = np.array([getattr(row, k) for k in labels.TARGETS])
        if not np.allclose(prior, np.mean(accepted, axis=0), rtol=0, atol=1e-12):
            raise ValueError("Accepted path disagrees with the original training ticket")
        return rows


def generate(archive, root, reference, out, shard=0, parts=1):
    if not 0 <= shard < parts:
        raise ValueError("Invalid training shard")
    market = Market(archive)
    if reference["sources"]["market"] != digest(archive / "manifest.json"):
        raise ValueError("Unexpected market")
    cutoff = reference["fit"]["cutoff"]
    choices = Choices(market, cutoff)
    manifest = json.loads((root / "labels.json").read_bytes())
    columns = [*KEYS, *decision.FIELDS]
    out.mkdir(parents=True, exist_ok=True)
    for name in sorted(reference["sources"]["panels"])[shard::parts]:
        if digest(root / name) != manifest[name]:
            raise ValueError("Unexpected source labels")
        output = out / name
        if output.exists():
            raise FileExistsError(output)
        full = pd.read_parquet(root / name)
        frame = full.loc[full.lifted > 0]
        if (frame.ts + HORIZON >= cutoff).any() or (frame.available >= cutoff).any():
            raise ValueError("Late outcomes in the earlier fit")
        indices = market.five.index(frame.ts.to_numpy())[:, None] + np.arange(HORIZON // STEP)
        times = market.five.seen[indices]
        if (times <= 0).any() or not np.array_equal(times.max(axis=1), frame.available.to_numpy()):
            raise ValueError("Unsupported outcome window")
        rows = [p for r in frame.itertuples(index=False) for p in choices.ticket(r)]
        result = pd.DataFrame.from_records(rows, columns=columns)
        if (result.sequence == 1).sum() != int(frame.lifted.sum() * 2):
            raise ValueError("First revision is missing")
        result.to_parquet(output, index=False)
        print(name, len(frame), len(result), digest(output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parts", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    generate(
        args.archive,
        args.labels,
        json.loads(args.reference.read_bytes()),
        args.out,
        args.shard,
        args.parts,
    )


if __name__ == "__main__":
    main()
