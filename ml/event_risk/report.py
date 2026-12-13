"""Reconcile both sets of simulations and export aggregate results for the calendar study."""

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
from datetime import UTC, datetime
from pathlib import Path

from ml.event_risk import october, replay, rules, signals
from ml.roundtrip import grade
from ml.roundtrip.market import DAY, digest, midnight

ARCHIVE_START = midnight("2026-10-18")
ARCHIVE_ARMS = ("engine", "frequency", "warm", "marked")
WEEKS = tuple(f"week{i}" for i in range(7))
COUNTS = (
    "proposed",
    "paused",
    "unaffordable",
    "young",
    "reduced",
    "protected",
    "placed",
    "max_protected_gp",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def date_at(t):
    return datetime.fromtimestamp(t, UTC).date().isoformat()


def counts(row, bids, mode):
    data = {k: row.get(k, 0) for k in COUNTS}
    require(data["placed"] == bids, "Ticket count")
    require(
        data["proposed"] == bids + data["paused"] + data["unaffordable"] + data["young"],
        "Admission counts",
    )
    require(0 <= data["reduced"] <= data["protected"] <= bids, "Protected counts")
    cap = replay.CAPITAL // (8 if mode == "eighth" else 10)
    require(0 <= data["max_protected_gp"] <= cap, "Exposure limit")
    require(bool(data["protected"]) == bool(data["max_protected_gp"]), "Unfunded protection")
    return data


def archive_record(row, mode, interventions):
    """Audit the original terminal sale and marked inventory, distinct from primary segment 2."""
    m = row["metrics"]
    orders = row["path"]["orders"]
    end = m["after_sale_cash_gp"]
    initial = replay.CAPITAL
    require(m["orders"] == len(orders), "Archive order count")
    require(m["cash_before_sale_gp"] == row["path"]["cash_gp"], "Cash before sale")
    require(m["cash_before_sale_gp"] + row["sale"]["net_proceeds_gp"] == end, "Sale proceeds")
    require(
        sum(o["net_cash_flow_gp"] for o in orders) + initial == row["path"]["cash_gp"], "Trades"
    )
    require(0 <= m["left_lower_of_cost_or_closing_gp"] <= m["left_cost_gp"], "Remainder")
    require(m["primary_gp"] == end + m["left_lower_of_cost_or_closing_gp"] - initial, "Closure")
    require(0 <= m["occupied_slot_hours"] <= m["available_slot_hours"] + 4, "Archive slot time")
    days = [m["daily"][str(ARCHIVE_START + i * DAY)]["primary_gain_gp"] for i in range(5)]
    require(sum(days) == m["primary_gp"], "Archive daily marks")
    worst = min(orders, key=lambda o: o["realized_matched_gp"], default=None)
    return {
        "gp": m["primary_gp"],
        "cash": end,
        "marked": m["left_lower_of_cost_or_closing_gp"],
        "basis": m["left_cost_gp"],
        "occupied_s": round(m["occupied_slot_hours"] * 3600),
        "per_occupied": m["primary_per_occupied_slot_hour"],
        "fills": m["orders"] - m["orders_without_fill"],
        "worst_matched_gp": worst["realized_matched_gp"] if worst else 0,
        "worst_item": worst["item_id"] if worst else "",
        "worst_time": datetime.fromtimestamp(worst["ts"], UTC).isoformat() if worst else "",
        **counts(interventions, len(orders), mode),
    }, days


def archive(folder, baseline, protocol, daily):
    out, inputs = [], {}
    for arm in ARCHIVE_ARMS:
        source = folder / "archive" / f"{arm}.json"
        original = baseline / f"{arm}.json"
        result, ref = replay.load(source), replay.load(original)
        ident = ref["identity"]
        require(result["arm"] == arm, "Archive arm")
        require(
            result["control_sha256"]
            == digest(original)
            == original.with_suffix(".json.sha256").read_text().strip(),
            "Archive integrity",
        )
        require(
            result["sources"]
            == {
                p.name: digest(p) for p in (Path(rules.__file__), Path(october.__file__), protocol)
            },
            "Archive sources",
        )
        require(
            ident["opening_gp"] == replay.CAPITAL
            and ident["slots"] == replay.SLOTS
            and ident["start"] == ARCHIVE_START
            and ident["end"] == ARCHIVE_START + 5 * DAY
            and ident["closing"]["all_six_qualified"],
            "Archive setup",
        )
        inputs[arm] = {"trial": digest(source), "reproduced": digest(original)}
        for fill, label in (("0.5", "half"), ("1.0", "full")):
            require(
                result["touches"]["unchanged-" + label] == ref["touches"][label], "Archive path"
            )
            for mode in rules.ARCHIVE:
                tag = f"{mode}-{label}"
                info = dict(period="archive", arm=arm, fill=fill, mode=mode)
                data, deltas = archive_record(result["touches"][tag], mode, result["counts"][tag])
                out.append(
                    {
                        **info,
                        **data,
                        "change_gp": data["gp"] - ref["touches"][label]["metrics"]["primary_gp"],
                    }
                )
                for i, delta in enumerate(deltas):
                    daily.append({**info, "date": date_at(ARCHIVE_START + i * DAY), "gp": delta})
    return out, inputs


def current_record(row, n):
    gp = row["gp"]
    require(len(row["daily_gp"]) == n, "Daily coverage")
    require(gp == sum(row["daily_gp"]) == sum(row["by_item"].values()), "Daily or item breakdown")
    require(gp == row["cash"] + row["escrow"] + row["marked"] - replay.CAPITAL, "Net equity")
    require(row["realized"] == gp - row["marked"] + row["basis"], "Matched profit")
    require(0 <= row["marked"] <= row["basis"], "Terminal inventory")
    require(row["available_hours"] == 24 * n * replay.SLOTS, "Calendar time")
    require(0 <= row["occupied_s"] <= row["available_hours"] * 3600, "Slot time")
    if row["occupied_s"]:
        require(math.isclose(row["per_occupied"], gp * 3600 / row["occupied_s"]), "Occupied rate")
    sale = row["closing_sale"]
    require(sale["gp"] == sale["cash_change"] + sale["marked"], "Extra sale")
    require(0 <= sale["extra_occupied_s"] <= replay.SLOTS * 1800, "Additional slot time")
    return {
        **{
            k: row[k]
            for k in (
                "gp",
                "cash",
                "escrow",
                "realized",
                "basis",
                "marked",
                "drawdown",
                "occupied_s",
                "per_occupied",
                "filled_bids",
                "raised",
                "bought_gp",
            )
        },
        **{"sale_" + k: v for k, v in sale.items()},
        **counts(row["control"], row["bids"], row["mode"]),
    }


def compare(trial, reference):
    """Keep marked results primary and express interval endpoints in GP per day."""
    delta = grade.contrast(trial, reference)
    require(delta["gp"] == trial["gp"] - reference["gp"], "Daily differences")
    hours = 24 * replay.SLOTS
    return {
        "change_gp": delta["gp"],
        "winning_dates": delta["wins"],
        "without_best_day_gp": delta["without_best_day_gp"],
        "without_best_item_gp": delta["without_best_item_gp"],
        "paired_95_low": delta["paired_95"][0] * hours,
        "paired_95_high": delta["paired_95"][1] * hours,
        "blocks_95_low": delta["two_day_block_95"][0] * hours,
        "blocks_95_high": delta["two_day_block_95"][1] * hours,
        "sale_change_gp": trial["closing_sale"]["gp"] - reference["closing_sale"]["gp"],
    }


def score_period(data, expected, daily, wallets, comparisons):
    label = data["label"]
    start, stop, launch, modes = replay.period(label)
    require(all(data[k] == v for k, v in expected.items()), "Inconsistent wallet inputs")
    require(
        (data["start"], data["stop"], data["launch"])
        == (date_at(start), date_at(stop), launch.isoformat()),
        "Experiment dates",
    )
    records = {(r["arm"], r["fill"], r["mode"]): r for r in data["wallets"]}
    keys = {(a, f, m) for a in replay.ARMS for f in replay.FILLS for m in modes}
    require(len(records) == len(data["wallets"]) and records.keys() == keys, "Wallet coverage")
    for arm, fill, mode in sorted(keys):
        trial = records[arm, fill, mode]
        info = dict(period=label, arm=arm, fill=fill, mode=mode)
        wallets.append({**info, **current_record(trial, (stop - start) // DAY)})
        for i, value in enumerate(trial["daily_gp"]):
            daily.append({**info, "date": date_at(start + i * DAY), "gp": value})
        if mode == "unchanged":
            continue
        references = ["unchanged"]
        if mode in ("dated_pause", "dated_young", "eighth", "short", "market"):
            references.append("dated")
        if mode == "calendar":
            references.append("wednesday")
        if mode == "dated" and label == "main":
            references.append("always")
        for ref in references:
            comparisons.append(
                {**info, "reference": ref, **compare(trial, records[arm, fill, ref])}
            )


def sensitivity(changes):
    """What fraction of flagged weeks would have to behave like this one?"""
    if len(changes) != 7:
        raise ValueError("Expected one launch and six otherwise identical weeks")
    benefit = changes[0]
    cost = -statistics.mean(changes[1:])
    return {
        "event_gp": benefit,
        "other_weeks_gp": changes[1:],
        "mean_cost_gp": cost,
        "break_even": cost / (cost + benefit) if cost > 0 and benefit > 0 else None,
    }


def export(out, name, content):
    path = out / ("merchant-event-" + name)
    if path.exists():
        require(path.read_bytes() == content.encode(), f"Prior output changed at {path.name}")
    else:
        with path.open("xb") as file:
            file.write(content.encode())
    return hashlib.sha256(content.encode()).hexdigest()


def table(out, label, rows):
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return export(out, label + ".csv", data.getvalue())


def report(folder, baseline, tape, out):
    protocol = Path(__file__).resolve().parents[2] / "research/r35/merchant-event-protocol.md"
    cfg, _, _ = replay.assets(tape, folder)
    evidence = replay.load(folder / "signals.json")
    require(evidence["code"] == digest(Path(signals.__file__)), "Signal code")
    require(evidence["market"] == cfg["market"], "Signal market")
    expected = dict(
        **cfg,
        queue=digest(folder / "queue.json"),
        signals=digest(folder / "signals.json"),
        rules=digest(Path(rules.__file__)),
        replay=digest(Path(replay.__file__)),
    )
    daily, wallets, comparisons = [], [], []
    archived, archives = archive(folder, baseline, protocol, daily)
    panels, trials = {}, {}
    for label in ("main", *WEEKS):
        src = folder / f"{label}.json"
        data = replay.load(src)
        trials[label] = digest(src)
        require(label == data["label"], "Wrong trial")
        first, stop, _, _ = replay.period(label)
        require(set(data["panels"]) == {date_at(d) for d in range(first, stop, DAY)}, "Panel dates")
        for d, h in data["panels"].items():
            path = folder / "scores" / f"{d}.json"
            require(panels.setdefault(d, h) == h == digest(path), "Reused panel")
            meta = replay.load(path)
            require(all(meta[k] == v for k, v in cfg.items()), "Scoring model")
            require(meta["scores"] == digest(path.with_suffix(".parquet")), "Order scores")
        score_period(data, expected, daily, wallets, comparisons)
    require(len(panels) == (replay.LAST - replay.START) // DAY, "Calendar coverage")
    by_week = {
        (row["period"], row["arm"], row["fill"]): row["change_gp"]
        for row in comparisons
        if row["mode"] == "dated_pause" and row["reference"] == "dated"
    }
    thresholds = {
        a: {f: sensitivity([by_week[w, a, f] for w in WEEKS]) for f in replay.FILLS}
        for a in replay.ARMS
    }
    out.mkdir(parents=True, exist_ok=True)
    exports = {
        k: table(out, k, v)
        for k, v in (
            ("archive", archived),
            ("wallets", wallets),
            ("comparisons", comparisons),
            ("daily", daily),
        )
    }
    result = dict(
        protocol=digest(protocol),
        trials=trials,
        inputs=expected,
        panels=panels,
        original_archive=archives,
        pause=thresholds,
        exports=exports,
    )
    export(out, "audit.json", json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(
        len(archived),
        "archived accounts,",
        len(wallets),
        "new accounts,",
        len(daily),
        "daily changes",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("tape", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.folder, args.archive, args.tape, args.out)
