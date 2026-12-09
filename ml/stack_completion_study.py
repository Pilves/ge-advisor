"""Out-of-time whole-stack sale and slot-clearance study on two authorized owner checkpoints."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from ge_advisor.config import Config
from ml import stack_completion_labels as labels
from ml import stack_completion_model as model
from ml.fill_time import paired_brier_bounds, statistics
from ml.policy_fill.study import TRAIN_FREEZE
from ml.selloff_trial import digest
from ml.snapshots import open_snapshot

HORIZON = 2 * 3600
GAP = HORIZON + 300
TEST_START = TRAIN_FREEZE + GAP
NOON = TRAIN_FREEZE // 86400 * 86400 + 12 * 3600
EARLY_SHA = "19bb9f53631eaeb049ef7f55244e594901a10878cfd0f27420a90d8e6ba2c6f5"
MARKET_SHA = "a26c9f8bd24032099b2273aef8fed982a0787aa1dc48518766de95387e98ee5d"
ACCOUNT_SHA = "5bd70ad1fce6d84b9b3f1d3e870bfad57acda19867bf67e0194cbff602790c6e"
POLICIES = ("model", "pace", "frequency")


@dataclass
class CompletionFit:
    models: object
    frequency: dict
    pooled: float
    diagnostics: dict

    def predict(self, conn, ts, item_id, ask, qty):
        if ts < TEST_START:
            raise ValueError("This frozen owner fit can score only after its two-hour embargo")
        x = model.features(conn, ts, item_id, ask, qty)
        return model.predict(self.models, x)

    def full_probability(self, conn, ts, item_id, ask, qty):
        prediction = self.predict(conn, ts, item_id, ask, qty)
        return prediction["model"] if prediction is not None else None


def covered_through(conn):
    cursor = conn.execute("SELECT covered_to FROM ge_bridge_event_cursor WHERE id=1").fetchone()
    if cursor is None or cursor[0] is None:
        raise ValueError("Owner checkpoint lacks its event coverage")
    return cursor[0]


def train(conn):
    bound = min(TRAIN_FREEZE, covered_through(conn))
    epoch = Config().model_epoch
    cases = []
    resolved = defaultdict(list)
    counts = Counter()
    for r in labels.offers(conn, horizon=HORIZON, as_of=TRAIN_FREEZE):
        if (
            r["placed_ms"] < epoch * 1000
            or r["placed_ms"] > (TRAIN_FREEZE - GAP) * 1000
            or r["placed_ms"] + HORIZON * 1000 > bound * 1000
        ):
            continue
        counts["placed"] += 1
        if r["label"] is None:
            counts["unknown"] += 1
            continue
        resolved[r["item_id"]].append(r["label"])
        x = model.features(conn, r["placed_ts"], r["item_id"], r["price"], r["total"])
        if x is not None:
            cases.append((r["offer_id"], x, r["label"]))
            counts["supported"] += 1
            counts["supported_successes"] += r["label"]
    if not resolved:
        raise ValueError("No earlier resolved sell placements")
    pooled = fmean(y for group in resolved.values() for y in group)
    rates = {i: (sum(ys) + 20 * pooled) / (len(ys) + 20) for i, ys in resolved.items()}
    counts["resolved"] = sum(map(len, resolved.values()))
    counts["successes"] = sum(map(sum, resolved.values()))
    return CompletionFit(model.fit(cases), rates, pooled, dict(counts))


def fit_early(early: Path):
    if digest(early) != EARLY_SHA:
        raise ValueError("Expected the registered early training copy")
    with open_snapshot(early) as conn:
        return train(conn)


def summarize(rows):
    known = [r for r in rows if r["label"] is not None]
    return {
        "placed": len(rows),
        "resolved": len(known),
        "unknown": len(rows) - len(known),
        "resolved_joint_success": sum(r["label"] for r in known),
        "full_sale": dict(Counter(str(r["completed"]) for r in rows)),
        "cleared": dict(Counter(str(r["cleared"]) for r in rows)),
        "reason": dict(Counter(r["reason"] for r in rows)),
        "probabilities": {
            arm: statistics([(r[arm], r["label"]) for r in known]) for arm in POLICIES
        },
        "paired_brier_difference": {
            arm: paired_brier_bounds([(r["model"], r[arm], r["label"]) for r in rows])
            for arm in ("pace", "frequency")
        },
    }


def probability_screen(summary):
    arms = summary["probabilities"]
    return bool(summary["resolved"]) and all(
        arms["model"]["brier"] < arms[arm]["brier"]
        and summary["paired_brier_difference"][arm]["upper"] < 0
        for arm in ("pace", "frequency")
    )


def study(early, market, account):
    if digest(market) != MARKET_SHA or digest(account) != ACCOUNT_SHA:
        raise ValueError("Expected the registered later owner and public market copies")
    fitted = fit_early(early)
    rows = []
    immature = 0
    with open_snapshot(market, account) as conn:
        covered = covered_through(conn)
        for row in labels.offers(conn, horizon=HORIZON):
            if row["placed_ms"] < TEST_START * 1000:
                continue
            if row["placed_ms"] + HORIZON * 1000 > covered * 1000:
                immature += 1
                continue
            p = None
            if row["placement_time_known"]:
                p = fitted.predict(
                    conn, row["placed_ts"], row["item_id"], row["price"], row["total"]
                )
            freq = fitted.frequency.get(row["item_id"], fitted.pooled)
            rows.append(
                {
                    "ts": row["placed_ts"],
                    "label": row["label"],
                    "completed": row["completed"],
                    "cleared": row["cleared"],
                    "reason": row["reason"],
                    "supported": p is not None,
                    "frequency": freq,
                    **(p if p is not None else {"model": freq, "pace": freq}),
                }
            )
    cohorts = {}
    for name, values in (
        ("all", rows),
        ("before_noon", [r for r in rows if r["ts"] < NOON]),
        ("from_noon", [r for r in rows if r["ts"] >= NOON]),
    ):
        cohorts[name] = {
            "supported": summarize([r for r in values if r["supported"]]),
            "with_frequency_fallback": summarize(values),
        }
    return {
        "study": "owner_full_stack_2h_20261119",
        "train_sha256": EARLY_SHA,
        "test_market_sha256": MARKET_SHA,
        "test_account_sha256": ACCOUNT_SHA,
        "training_freeze": TRAIN_FREEZE,
        "test_first_allowed": TEST_START,
        "training": fitted.diagnostics,
        "training_pooled_rate": fitted.pooled,
        "test_covered_to": covered,
        "excluded_immature": immature,
        "cohorts": cohorts,
        "probability_screen_passed": probability_screen(cohorts["all"]["supported"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("early", "market", "account", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    aggregate = study(args.early, args.market, args.account)
    args.output.write_text(json.dumps(aggregate, indent=2, allow_nan=False) + "\n")
