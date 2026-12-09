"""Generate the registered 12.5M training panel from the pinned historical market generator."""

import argparse
import csv
import fcntl
import json
import os
import pickle
import runpy
import tempfile
from pathlib import Path

import pandas as pd

from ml import native_candidates as native
from ml import native_forward_run as custody
from ml import native_vintages as storage
from ml import warm_start as warm
from ml.replay_session_engine import run as replay

CAPITAL = 12_500_000
GENERATOR = "1ab586b03b907c960dbea25660c8ab91ac1b93280e3602de1550089eb58de2f3"
SOURCE_CHECK = "ceeab90afa28866dcf682ec63510d0038164ae6f904afd58f3f3c7d001a49505"
PROTOCOL = "443c5331beef92ab385cb0236509bdf21462d4837cd16bd6680ea0c0e249470d"


def make_panel(destination, kind, clocks, market, catalogues, coverage):
    folder = destination / kind
    proxy = kind != "genuine"
    if folder.is_dir():
        manifest = custody.read_json(folder / "native-clocks.json")
        custody.check_file(folder / "native-candidates.csv", manifest["rows_sha256"])
        if (
            manifest["capital"] != CAPITAL
            or manifest["protocol_sha256"] != PROTOCOL
            or [r["ts"] for r in manifest["clocks"]] != clocks
        ):
            raise ValueError("Saved panel differs from the registered capital, protocol or clocks")
        return manifest
    with tempfile.TemporaryDirectory(dir=destination, prefix=kind + "-") as temp:
        stage = Path(temp)
        artifacts = stage / "output"
        artifacts.mkdir()
        counts = {}
        with (artifacts / "native-candidates.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=native.COLUMNS)
            writer.writeheader()

            def collect(row, ranked, params, ctx):
                if ctx.liquid != CAPITAL or ctx.bankroll != CAPITAL or ctx.slots != 1:
                    raise ValueError("Historical native screen received an incorrect account")
                menu = native.alternatives(row, ranked, params, ctx, None)
                for quote in menu:
                    if (
                        not 0 < quote["qty"] <= quote["limit_remaining"]
                        or quote["capital_tied"] != quote["qty"] * quote["bid"]
                        or quote["capital_tied"] > CAPITAL
                    ):
                        raise ValueError("Native order exceeds the available cash or buy limit")
                writer.writerows(menu)
                counts[row["ts"]] = len(menu)

            rows = replay(
                clocks,
                market,
                catalogues,
                stage,
                on_screen=collect,
                capital=CAPITAL,
                include_market_catalogue=not proxy,
            )
        for row in rows:
            row["exported"] = counts.get(row["ts"], 0)
            if kind == "proxy":
                row.update(coverage[row["ts"]])
            if proxy and row.get("latest_rows") != 0:
                raise ValueError("Training proxy received an undated latest price")
        manifest = {
            "clocks": rows,
            "rows": sum(counts.values()),
            "kind": kind,
            "capital": CAPITAL,
            "source_market_sha256": warm.MARKET_SHA,
            "catalogue_sha256": warm.MAP_SHA,
            "protocol_sha256": PROTOCOL,
            "generator_sha256": GENERATOR,
            "rows_sha256": warm.digest(artifacts / "native-candidates.csv"),
            "proxy_training_source_receipt_cutoff": warm.CUT if proxy else None,
        }
        storage.save_json(artifacts / "native-clocks.json", manifest)
        artifacts.rename(folder)
    return manifest


def menu_rows(directory):
    frame = pd.read_csv(directory / "native-candidates.csv").sort_values(["ts", "rank"])
    return {int(ts): rows.to_dict("records") for ts, rows in frame.groupby("ts")}


def build(output):
    # The frozen generator resolves its already-audited sources relative to this checkout.
    work = Path.cwd()
    root = work.parent
    source = root / "historical-menu-audit/generate.py"
    custody.check_file(source, GENERATOR)
    custody.check_file(root / "historical-menu-audit/independent-source-check.json", SOURCE_CHECK)
    custody.check_file(work / "research/r35/size-matched-training-protocol.md", PROTOCOL)
    original = root / "pick-study/native-clocks.json"
    custody.check_file(original, custody.BASELINE_SHA256)
    native_manifest = custody.read_json(original)
    source_spec = runpy.run_path(str(source))
    coverage = source_spec["coverage"]
    training = sorted(ts for ts in coverage if warm.START <= ts < warm.END)
    genuine = [
        row["ts"] for row in native_manifest["clocks"] if row["ts"] + 7200 < warm.FITS[-1] - 7200
    ]
    if len(training) != 148 or not set(warm.OVERLAP) <= set(genuine):
        raise ValueError("Authenticated training or fidelity clocks changed")
    catalogues = [work / name for name in native_manifest["catalogues"]]
    for path, key in zip(catalogues, native_manifest["catalogues"], strict=True):
        custody.check_file(path, native_manifest["source_sha256"][key])
    market = source_spec["RAW"]
    custody.check_file(market, warm.MARKET_SHA)
    custody.check_file(source_spec["MAPPING"], warm.MAP_SHA)
    with tempfile.TemporaryDirectory(dir=output, prefix="readonly-copies-") as temp:
        price_proxy, catalogue = source_spec["materialize"](Path(temp), warm.CUT)
        fidelity = make_panel(output, "fidelity", list(warm.OVERLAP), price_proxy, [catalogue], {})
        actual = make_panel(output, "genuine", genuine, market, catalogues, {})
        observed = menu_rows(output / "genuine")
        gate = warm.overlap_summary(menu_rows(output / "fidelity"), observed)
        storage.save_json(output / "fidelity.json", gate)
        if not gate["passed"]:
            raise ValueError("Scaled training menus failed the registered representation check")
        historical = make_panel(output, "proxy", training, price_proxy, [catalogue], coverage)

    proxy = menu_rows(output / "proxy")
    if min(observed) <= max(proxy):
        raise ValueError("Proxy and genuine training intervals overlap")
    fits, audit = warm.fit_days(
        proxy, observed, market, output / "proxy-labels.csv", historical["clocks"]
    )
    if audit["proxy_tickets"] != historical["rows"] or any(
        a["latest_label_receipt"] >= a["cutoff"] for a in audit["daily_fits"].values()
    ):
        raise ValueError("Training counts or label embargo failed")
    pending = output / "fit.pkl.part"
    with pending.open("wb") as stream:
        pickle.dump(fits, stream, protocol=4)
    os.replace(pending, output / "fit.pkl")
    result = {
        "status": "fitted_only",
        "capital": CAPITAL,
        "fidelity": gate,
        "audit": audit,
        "fit_sha256": warm.digest(output / "fit.pkl"),
        "rows_sha256": {p["kind"]: p["rows_sha256"] for p in (actual, historical, fidelity)},
        "labels_sha256": warm.digest(output / "proxy-labels.csv"),
        "generator_sha256": warm.digest(Path(__file__)),
        "engine_sha256": warm.digest(work / "ml/replay_session_engine.py"),
        "protocol_sha256": PROTOCOL,
    }
    storage.save_json(output / "input-result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "build.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(json.dumps(build(args.output), allow_nan=False))
