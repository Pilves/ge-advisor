"""Run one registered October arm in the pinned r49 scorer, in a fresh Python process.

python -I -B ml/october_wallet_score.py --scorer PIN --fit FIT --score-source SCORE \
    --protocol research/r35/october-wallet-protocol.md --arm warm --scratch TMP --output RESULT
"""

import argparse
import fcntl
import hashlib
import importlib
import json
import math
import os
import resource
import sys
import tempfile
from contextlib import ExitStack
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

REVISION = "53e67cfd35311a9b2c85102506d459d845eca15c"
PROTOCOL_SHA = "730f705aad7908786a3e407184a8ba1af2de58f333b542abe0aabe198dd7c3b1"
PINNED_TREES = {
    "src/ge_advisor": "1680caf0ebd04ee5796990d41568159089c5fc7da2059db0b0cc95f29aa24706",
    "research/engine_lab": "c4ddaa8f8a7c55db77ad17c4f401ac12bf573236f48489f6de61beca08b28a60",
    "ml": "5c447990f28972026e5acc43c97f5812874250f08454e39ef4349138d2ac78a9",
}
SCORER_CODE = "177732a36038be57594ac4f3f48c9e158820579b50ea200f30166a995f5384e6"
START = int(datetime(2026, 10, 18, tzinfo=UTC).timestamp())
END = int(datetime(2026, 10, 23, tzinfo=UTC).timestamp())
CUTOFF = START - 7200
PUBLICATION_LAGS = {"5m": 315, "1h": 3630}
ARMS = ("engine", "warm", "marked", "frequency")
TOUCHES = {"half": {"buy": 0.5, "sell": 0.5}, "full": {"buy": 1.0, "sell": 1.0}}


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tree_sha(directory):
    digest = hashlib.sha256()
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        relative = path.relative_to(directory)
        if "__pycache__" not in relative.parts:
            digest.update(str(relative).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def load_scorer(pin):
    """Verify the three source trees before importing any scorer or model code."""
    pin = pin.resolve(strict=True)
    for directory, expected in PINNED_TREES.items():
        if tree_sha(pin / directory) != expected:
            raise ValueError(f"Scorer {REVISION} content mismatch in {directory}")
    for name in ("ml", "ge_advisor", "research.engine_lab"):
        module = sys.modules.get(name)
        if module and not Path(module.__file__).resolve().is_relative_to(pin):
            raise RuntimeError("Run the adapter by filename in a fresh interpreter with -I -B")
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(pin / "src"), str(pin)]
    native = importlib.import_module("research.engine_lab.path")
    runner = importlib.import_module("research.engine_lab.run")
    if runner.LAB != pin or runner.code_hash() != SCORER_CODE:
        raise ValueError("Scorer import differs from its frozen source")
    return native


class Frequency:
    def __init__(self, asset):
        self.pooled = asset["pooled"]
        self.rates = {int(item): probability for item, probability in asset["rates"].items()}
        if not self.rates or not all(
            math.isfinite(p) and 0 <= p <= 1 for p in (self.pooled, *self.rates.values())
        ):
            raise ValueError("Invalid October frequency asset")

    def score(self, ticket):
        return self.rates.get(ticket["item_id"], self.pooled)


def bounded_cache(native_cache, load_seconds, max_chunks=192):
    """Cache bounded item/time ranges, filled by the original indexed loader and Bar constructor."""

    class Cache:
        def __init__(self, conn, until):
            self.conn = conn
            self.until = until
            self.first = {}
            self.chunk = lru_cache(maxsize=max_chunks)(self.load)

        def load(self, item, begin):
            # The native reader exposes nothing older than three days before this item's
            # very first access. Preserve that boundary even for out-of-order later reads.
            start = max(begin, self.first[item])
            stop = min(begin + load_seconds, self.until)
            native = native_cache(self.conn, stop)
            native.loaded[item] = start
            native.get(item, start)
            return native.bars

        def get(self, item, ts):
            if ts >= self.until or ts < self.first.setdefault(item, ts - 3 * 86400):
                return None
            begin = ts // load_seconds * load_seconds
            return self.chunk(item, begin).get((item, ts))

    return Cache


def inputs(fit, source, protocol, arm):
    def manifest(directory):
        data = (directory / "manifest.json").read_bytes()
        return json.loads(data), hashlib.sha256(data).hexdigest()

    models, model_manifest = manifest(fit)
    market, source_manifest = manifest(source)
    protocol_sha = file_sha(protocol)
    if protocol_sha != PROTOCOL_SHA or models["protocol_sha256"] != protocol_sha:
        raise ValueError("Wrong October protocol")
    if (models["phase"], models["day"], models["cutoff"]) != ("october-development", START, CUTOFF):
        raise ValueError("Wrong experimental phase or training embargo")
    if (
        market["phase"],
        market["timing"],
        market["fit_day"],
        market["score_end_with_closing"],
        market["protocol_sha256"],
        market["auto_scoring_lags"],
        market["latest_rows"],
    ) != ("score", "physical", START, END + 1800, protocol_sha, PUBLICATION_LAGS, 0):
        raise ValueError("Wrong October scoring source")
    for k in ("train_market_sha256", "train_manifest_sha256", "catalogue_sha256"):
        if models[k] != market[k]:
            raise ValueError(f"The scoring source and fitted assets disagree on {k}")
    if models["frequency"]["cutoff_exclusive"] != START - 4 * 3600:
        raise ValueError("Frequency control was fitted with the wrong embargo")
    receipts = models["labels"]["per_menu_issue_queue_and_label_receipts"]
    if not receipts or any(
        not (START - 7 * 86400 <= issue <= START - 5 * 3600 and queue < issue < label < CUTOFF)
        for issue, queue, label in receipts
    ):
        raise ValueError("An October training issue or receipt crosses the embargo")
    latest_label = max(r[2] for r in receipts)
    last_mark = models["labels"]["latest_mark_receipt"]
    if last_mark is not None and last_mark > latest_label:
        raise ValueError("Marked training used prices after its last eligible label")
    for policy in ("warm", "marked"):
        if models["fits"][policy]["training"]["latest_label_receipt"] != latest_label:
            raise ValueError("Fitted label receipt disagrees with the training clocks")
    closing = list(range(END, END + 1800, 300))
    coverage = market["closing"]
    missing = sorted(set(closing) - set(coverage["qualified_starts"]))
    if coverage["starts"] != closing or not coverage["all_six_qualified"] or missing:
        raise ValueError(f"Common closing-sale interval lacks verified evidence: {missing}")
    receipt_sha = file_sha(source / "real_receipts.jsonl")
    if receipt_sha != market["receipt_bytes_sha256"]:
        raise ValueError("Scoring source request receipts changed")
    db = source / "market.db"
    if file_sha(db) != market["market_sha256"]:
        raise ValueError("Scoring market changed")
    assets = {}
    for name in ARMS[1:]:
        filename = name + ".json"
        data = (fit / filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != models["sha256"][filename]:
            raise ValueError(f"Changed fitted asset: {filename}")
        if name == arm:
            assets[name] = json.loads(data)
    identity = {
        "arm": arm,
        "phase": "october-development",
        "start": START,
        "end": END,
        "cutoff_exclusive": CUTOFF,
        "opening_gp": 100_000_000,
        "slots": 8,
        "offers": "engine",
        "schedule": "always",
        "participation": list(TOUCHES),
        "receipt_mode": "auto",
        "modeled_publication_seconds": PUBLICATION_LAGS,
        "market_sha256": market["market_sha256"],
        "source_manifest_sha256": source_manifest,
        "catalogue_sha256": market["catalogue_sha256"],
        "train_market_sha256": models["train_market_sha256"],
        "train_manifest_sha256": models["train_manifest_sha256"],
        "source_receipts_sha256": receipt_sha,
        "closing": coverage,
        "fit_manifest_sha256": model_manifest,
        "asset_sha256": {name: models["sha256"][name + ".json"] for name in ARMS[1:]},
        "protocol_sha256": protocol_sha,
        "adapter_sha256": file_sha(Path(__file__)),
        "scorer_revision": REVISION,
        "scorer_code_sha256": SCORER_CODE,
        "engine_tree_sha256": PINNED_TREES["src/ge_advisor"],
        "scorer_tree_sha256": PINNED_TREES["research/engine_lab"],
        "scorer_ml_tree_sha256": PINNED_TREES["ml"],
    }
    return identity, db, assets.get(arm)


def play(native, pin, db, scratch, start, end, *, arm, ranker, touches=TOUCHES, bounded=True):
    """Use the r49 live path for a continuous independent wallet per fill assumption."""
    spec = {
        "source": str(db),
        "src": str(pin.resolve()),
        "scratch": str(scratch),
        "start": start,
        "end": end,
        "until": end + native.metrics.SALE_S,
        "settle": "engine",
        "offers": "engine",
        "receipts": "auto",
        "slots": 8,
        "capital": 100_000_000,
        "touches": touches,
        # The native memo optimization retains prior baseline tuples. The original uncached
        # engine avoids that footprint on a shared host.
        "memo": not bounded,
    }
    with ExitStack() as overrides:
        if bounded:
            cache = bounded_cache(native.live.BarCache, native.live.LOAD_S)
            overrides.enter_context(patch.object(native.live, "BarCache", cache))
        if arm != "engine":
            phase = "october-development-" + arm

            def load(requested, issue):
                if requested != phase or issue != start or ranker is None:
                    raise ValueError("Unrecognized dated experimental scoring request")
                return ranker

            spec["ranker"] = phase
            overrides.enter_context(patch.object(native.live.ml_hooks, "load_ranker", load))
        result = native.run(spec)
    missing = set(result["meta"]["missing_or_suspect_buckets"])
    closing_missing = sorted(missing.intersection(range(end, spec["until"], 300)))
    if closing_missing:
        raise ValueError(f"Missing or suspect common closing-sale evidence: {closing_missing}")
    return result


def main(args):
    native = load_scorer(args.scorer)
    identity, market, asset = inputs(args.fit, args.score_source, args.protocol, args.arm)
    ranker = None
    if args.arm == "frequency":
        ranker = Frequency(asset)
    elif args.arm != "engine":
        portable = importlib.import_module("ml.ranker_refit")
        ranker = portable.Ranker(asset, {"phase": "october-development", "fit_day": START})
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(out.suffix + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seal = out.with_suffix(out.suffix + ".sha256")
        if out.exists():
            if not seal.is_file() or file_sha(out) != seal.read_text().strip():
                raise ValueError(f"Existing wallet output fails its SHA256 receipt: {out}")
            old = json.loads(out.read_bytes())
            if old.get("identity") != identity or old.get("touches", {}).keys() != TOUCHES.keys():
                raise ValueError(f"Existing wallet output differs: {out}")
            return
        result = play(
            native, args.scorer, market, args.scratch, START, END, arm=args.arm, ranker=ranker
        )
        result["identity"] = identity
        result["meta"]["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with tempfile.NamedTemporaryFile(
            dir=out.parent, prefix=out.name + ".", delete=False
        ) as stream:
            tmp = Path(stream.name)
        try:
            with tmp.open("w") as stream:
                json.dump(
                    result,
                    stream,
                    allow_nan=False,
                    sort_keys=True,
                    separators=(",", ":"),
                    default=native._plain,
                )
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            # Publish the data last, so even a racing reader sees an already sealed file.
            with tempfile.NamedTemporaryFile(mode="w", dir=out.parent, delete=False) as fp:
                seal_tmp = Path(fp.name)
                fp.write(file_sha(tmp) + "\n")
                fp.flush()
                os.fsync(fp.fileno())
            try:
                seal_tmp.replace(seal)
                tmp.replace(out)
                fd = os.open(out.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            finally:
                seal_tmp.unlink(missing_ok=True)
        finally:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    for argument in ("scorer", "fit", "score-source", "protocol", "scratch", "output"):
        parser.add_argument("--" + argument, type=Path, required=True)
    main(parser.parse_args())
