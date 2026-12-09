"""Grade one registered funded-slate arm at both fill settings with the frozen r49 scorer.

Run by filename with python -I -B. All four policies receive independent half and full
wallets, using the same native source, single-account cache and decision clock.
"""

import argparse
import fcntl
import hashlib
import importlib
import importlib.util
import json
import os
import resource
import sys
import tempfile
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

PHASE = "funded-slate-development"
PROTOCOL_SHA = "14fb36afbe9254f24318f18be00a2ba7a7846958d00c61b5b2ca77b1457fb9d0"
BASE_SHA = "d75a638210484300c913111865a9eb3d190dad69c35b9ef42c7d797a6cc9596a"
HERE = Path(__file__).resolve().parent
PROTOCOL = HERE.parent / "research/r35/funded-slate-protocol.md"
FIRST = int(datetime(2026, 10, 7, 8, tzinfo=UTC).timestamp())
START = int(datetime(2026, 10, 11, tzinfo=UTC).timestamp())
END = int(datetime(2026, 10, 15, tzinfo=UTC).timestamp())
CUTOFF = START - 7200
ARMS = ("engine", "frequency", "warm", "slate")


def file_sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def load_sibling(name):
    # Load by filename, keeping the current worktree off the scorer's module search path.
    path = HERE / (name + ".py")
    if name == "october_wallet_score" and file_sha(path) != BASE_SHA:
        raise ValueError("The archived scorer adapter changed")
    spec = importlib.util.spec_from_file_location("_funded_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_manifests(fit, market, base):
    if (
        (fit["phase"], fit["day"], fit["cutoff"], fit["protocol_sha256"])
        != (PHASE, START, CUTOFF, PROTOCOL_SHA)
        or (fit["first_issue"], fit["last_possible_issue"]) != (FIRST, START - 5 * 3600)
        or fit["frequency"]["cutoff_exclusive"] != START - 4 * 3600
        or fit["publication_lag"] != {"5m": 315, "1h": 4200}
    ):
        raise ValueError("Wrong study phase, dates or fit embargo")
    if (
        market["version"] != "october-wallet-source-v1"
        or (market["phase"], market["timing"], market["latest_rows"]) != ("score", "physical", 0)
        or (market["fit_day"], market["score_end_with_closing"]) != (START, END + 1800)
        or market["protocol_sha256"] != PROTOCOL_SHA
        or market["auto_scoring_lags"] != base.PUBLICATION_LAGS
    ):
        raise ValueError("Wrong scoring source")
    for key in ("train_market_sha256", "train_manifest_sha256", "catalogue_sha256"):
        if fit[key] != market[key]:
            raise ValueError(f"Market and fitted source differ on {key}")

    rows = fit["labels"]["per_menu_issue_queue_and_label_receipts"]
    issues = [r[0] for r in rows]
    if (
        len(rows) < 12
        or issues != sorted(set(issues))
        or any(
            not (
                FIRST <= issue <= START - 5 * 3600
                and issue % 3600 == 0
                and queue < issue < label < CUTOFF
            )
            for issue, queue, label in rows
        )
    ):
        raise ValueError("Training support or embargo failed")
    dates = sorted({datetime.fromtimestamp(t, UTC).date().isoformat() for t in issues})
    tr = fit["fits"]["warm"]["training"]
    if (
        len(dates) != 4
        or tr["training_dates"] != dates
        or tr["menus"] != len(rows)
        or tr["tickets"] < 500
        or tr["latest_label_receipt"] != max(r[2] for r in rows)
        or fit["fits"]["warm"]["score_parity"]
        != {"rows": tr["tickets"], "maximum_absolute_error": 0.0}
    ):
        raise ValueError("Warm training support, parity or last receipt differs")
    close = market["closing"]
    starts = list(range(END, END + 1800, 300))
    if (
        not close["all_six_qualified"]
        or close["starts"] != starts
        or not set(starts) <= set(close["qualified_starts"])
    ):
        raise ValueError("The common closing sale lacks qualified receipts")


def inputs(fit_dir, source, arm, base):
    if file_sha(PROTOCOL) != PROTOCOL_SHA:
        raise ValueError("Funded-slate protocol bytes differ")
    fit_data, source_data = ((p / "manifest.json").read_bytes() for p in (fit_dir, source))
    fit, market = json.loads(fit_data), json.loads(source_data)
    validate_manifests(fit, market, base)
    db = source / "market.db"
    if (
        file_sha(db) != market["market_sha256"]
        or file_sha(source / "real_receipts.jsonl") != market["receipt_bytes_sha256"]
    ):
        raise ValueError("Scoring market or physical request receipts changed")
    assets = {}
    wanted = "warm" if arm == "slate" else arm
    for name in ("frequency", "warm"):
        data = (fit_dir / (name + ".json")).read_bytes()
        if hashlib.sha256(data).hexdigest() != fit["sha256"][name + ".json"]:
            raise ValueError(f"Fitted {name} asset changed")
        if name == wanted:
            assets[name] = json.loads(data)
    identity = {
        "arm": arm,
        "phase": PHASE,
        "start": START,
        "end": END,
        "cutoff_exclusive": CUTOFF,
        "opening_gp": 100_000_000,
        "slots": 8,
        "offers": "engine",
        "schedule": "always",
        "participation": list(base.TOUCHES),
        "receipt_mode": "auto",
        "modeled_publication_seconds": base.PUBLICATION_LAGS,
        "market_sha256": market["market_sha256"],
        "source_manifest_sha256": hashlib.sha256(source_data).hexdigest(),
        "catalogue_sha256": market["catalogue_sha256"],
        "train_market_sha256": fit["train_market_sha256"],
        "train_manifest_sha256": fit["train_manifest_sha256"],
        "source_receipts_sha256": market["receipt_bytes_sha256"],
        "closing": market["closing"],
        "fit_manifest_sha256": hashlib.sha256(fit_data).hexdigest(),
        "asset_sha256": {name: fit["sha256"][name + ".json"] for name in ("warm", "frequency")},
        "protocol_sha256": PROTOCOL_SHA,
        "adapter_sha256": file_sha(Path(__file__)),
        "policy_sha256": file_sha(HERE / "funded_slate_policy.py"),
        "base_adapter_sha256": BASE_SHA,
        "scorer_revision": base.REVISION,
        "scorer_code_sha256": base.SCORER_CODE,
        "engine_tree_sha256": base.PINNED_TREES["src/ge_advisor"],
        "scorer_tree_sha256": base.PINNED_TREES["research/engine_lab"],
        "scorer_ml_tree_sha256": base.PINNED_TREES["ml"],
    }
    return identity, db, assets.get(wanted)


def diagnostics(arm, touch, evidence):
    decisions = touch["path"]["decisions"]
    eligible = [d for d in decisions if not d["stale"]]
    out = {
        "decisions": len(decisions),
        "multiple_free_slot_decisions": sum(d["free_slots"] > 1 for d in decisions),
        "policy_calls": len(eligible) if arm != "engine" else 0,
        "first_changed_ts": None,
    }
    if arm != "slate":
        if evidence:
            raise ValueError("Unexpected challenger evaluation on a control")
        return out
    for d, e in zip(eligible, evidence, strict=True):
        if (
            any(d[k] != e[k] for k in ("ts", "cash_gp", "free_slots"))
            or d["accepted"] != e["chosen_ids"]
        ):
            raise ValueError("Issue or selected terms differ from wallet record")
    changed = [e for e in evidence if e["changed_items"]]
    return {
        **out,
        "first_changed_ts": changed[0]["ts"] if changed else None,
        "strict_score_improvements": sum(e["chosen_score"] > e["base_score"] for e in evidence),
        "changed_item_sets": len(changed),
        "singleton_changed": sum(e["free_slots"] == 1 for e in changed),
        "identical_item_sets": len(evidence) - len(changed),
        "enlarged_baseline_plans": sum(e["enlarged_baseline"] for e in evidence),
        "enlarged_selected_plans": sum(e["enlarged_selected"] for e in evidence),
        "no_positive_solo": sum(e["no_positive_solo"] for e in evidence),
        "no_positive_post": sum(e["no_positive_post"] for e in evidence),
        "swap_opportunities": sum(e["evaluated_plans"] > 1 for e in evidence),
        "per_issue": evidence,
    }


def run_wallet(base, policy, native, pin, db, scratch, arm, ranker):
    touches, per_fill, meta = {}, {}, {}
    hooks = native.live.ml_hooks
    for label, participation in base.TOUCHES.items():
        evidence = []

        def select(model, ranked, params, cash, n, d, *, records=evidence):
            orders, detail = policy.choose(hooks, model, ranked, params, cash, n, d)
            records.append(detail)
            return orders

        with ExitStack() as stack:
            if arm == "slate":
                stack.enter_context(patch.object(hooks, "ranked_offers", select))
            result = base.play(
                native,
                pin,
                db,
                scratch,
                START,
                END,
                arm=arm,
                ranker=ranker,
                touches={label: participation},
            )
        if set(result["touches"]) != {label}:
            raise ValueError("Unexpected account in single-fill replay")
        touches[label], meta[label] = result["touches"][label], result["meta"]
        per_fill[label] = diagnostics(arm, touches[label], evidence)
    missing = meta["half"]["missing_or_suspect_buckets"]
    if missing != meta["full"]["missing_or_suspect_buckets"]:
        raise ValueError("Independent fill runs disagree on public coverage")
    return {
        "touches": touches,
        "diagnostics": per_fill,
        "meta": {
            "missing_or_suspect_buckets": missing,
            "per_fill_runs": meta,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    }


def publish(out, result, plain):
    seal = out.with_suffix(out.suffix + ".sha256")
    with tempfile.TemporaryDirectory(dir=out.parent, prefix="." + out.name + "-") as temp:
        data, digest = Path(temp) / "wallet", Path(temp) / "receipt"
        with data.open("w") as stream:
            json.dump(
                result,
                stream,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
                default=plain,
            )
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        with digest.open("w") as stream:
            stream.write(file_sha(data) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        digest.replace(seal)
        data.replace(out)
        fd = os.open(out.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def main(args):
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise ValueError("Run the adapter by filename in a fresh interpreter with -I -B")
    base = load_sibling("october_wallet_score")
    policy = load_sibling("funded_slate_policy")
    native = base.load_scorer(args.scorer)
    identity, db, asset = inputs(args.fit, args.source, args.arm, base)
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(out.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if out.exists():
            seal = out.with_suffix(out.suffix + ".sha256")
            if file_sha(out) != seal.read_text().strip():
                raise ValueError("Existing wallet lost its original receipt")
            prior = json.loads(out.read_bytes())
            if prior["identity"] != identity or any(
                set(prior[k]) != set(base.TOUCHES) for k in ("touches", "diagnostics")
            ):
                raise ValueError("Existing wallet differs from this registered run")
            return
        ranker = None
        if args.arm == "frequency":
            ranker = base.Frequency(asset)
        elif args.arm in ("warm", "slate"):
            ranker = importlib.import_module("ml.ranker_refit").Ranker(
                asset, {"phase": PHASE, "fit_day": START}
            )
        result = run_wallet(base, policy, native, args.scorer, db, args.scratch, args.arm, ranker)
        publish(out, {**result, "identity": identity}, native._plain)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=ARMS)
    for name in ("scorer", "source", "fit", "output", "scratch"):
        parser.add_argument("--" + name, type=Path, required=True)
    main(parser.parse_args())
