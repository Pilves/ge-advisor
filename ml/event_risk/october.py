"""Replay the October incident. Invoke by filename with python -I -B in a fresh process."""

import argparse
import importlib
import json
import resource
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch


def run(root, arm, out):
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise ValueError("Run by filename with -I -B")
    here = Path(__file__).resolve().parent
    sys.path[:0] = [str(here), str(here.parent)]
    prior = importlib.import_module("october_wallet_score")
    rules = importlib.import_module("rules")
    pin = root / "scorer-53e67cf"
    native = prior.load_scorer(pin)
    if arm not in prior.ARMS:
        raise ValueError(arm)
    protocol = here.parents[1] / "research/r35/october-wallet-protocol.md"
    identity, db, asset = prior.inputs(root / "fit", root / "score", protocol, arm)
    original = root / f"{arm}.json"
    checksum = prior.file_sha(original)
    if checksum != original.with_suffix(".json.sha256").read_text().strip():
        raise ValueError("Invalid archive checksum")
    expected = json.loads(original.read_bytes())
    if identity != expected["identity"]:
        raise ValueError("Control identity changed")
    ranker = None
    if arm == "frequency":
        ranker = prior.Frequency(asset)
    elif arm != "engine":
        portable = importlib.import_module("ml.ranker_refit")
        ranker = portable.Ranker(asset, {"phase": "october-development", "fit_day": prior.START})
    touches = {
        f"{mode}-{fill}": setting
        for mode in rules.ARCHIVE
        for fill, setting in prior.TOUCHES.items()
    }
    labels = iter(touches)
    accounts = {}
    guarded = rules.guarded(native.live.Account)

    class Observed(guarded):
        def settle(self, d, *args):
            if self.tag == "unchanged-half" and (d - prior.START - 30) % 21600 == 0:
                print(arm, (d - prior.START - 30) // 3600, "hours", flush=True)
            return super().settle(d, *args)

    def account(*args):
        tag = next(labels)
        if args[2:4] != (touches[tag]["buy"], touches[tag]["sell"]):
            raise ValueError("Scorer constructed accounts out of order")
        wallet = Observed(*args)
        wallet.rule = rules.Rule(tag.split("-")[0])
        wallet.tag = tag
        accounts[tag] = wallet
        return wallet

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as stage:
        native.speed.install()
        try:
            with patch.object(native.live, "Account", account):
                result = prior.play(
                    native,
                    pin,
                    db,
                    Path(stage),
                    prior.START,
                    prior.END,
                    arm=arm,
                    ranker=ranker,
                    touches=touches,
                )
        finally:
            native.speed.uninstall()
    if accounts.keys() != touches.keys() or result["touches"].keys() != accounts.keys():
        raise ValueError("Incomplete wallet replay")
    counts = {key: rules.audit(book) for key, book in accounts.items()}
    # Serialize through the original codec to compare dictionary keys, ordered trade lists,
    # every decision, closing sales, daily marks and summary statistics.
    actual = json.loads(json.dumps(result["touches"], default=native._plain, allow_nan=False))
    for fill in prior.TOUCHES:
        if expected["touches"][fill] != actual[f"unchanged-{fill}"]:
            raise ValueError(f"{arm}-{fill} did not reproduce the archived account")
    result["meta"].pop("engine_tree")
    result["meta"]["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result.update(
        arm=arm,
        control_sha256=checksum,
        matched=list(prior.TOUCHES),
        counts=counts,
        sources={
            p.name: prior.file_sha(p)
            for p in (
                here / "rules.py",
                Path(__file__),
                protocol.with_name("merchant-event-protocol.md"),
            )
        },
    )
    part = out.with_suffix(".partial")
    part.write_text(json.dumps(result, sort_keys=True, default=native._plain, allow_nan=False))
    part.replace(out)
    print(arm, "matched", result["matched"], result["meta"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("arm", choices=("engine", "frequency", "warm", "marked"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.archive, args.arm, args.out)
