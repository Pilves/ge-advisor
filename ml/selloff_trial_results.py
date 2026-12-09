"""Grade sealed paper forecasts after their prediction windows close."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ml.selloff import HORIZON, rate, utc
from ml.selloff_data import BUCKET_S
from ml.selloff_onset import onset_labels
from ml.split import DAY


def _json(path):
    return json.loads(path.read_bytes())


def _by_item(rows):
    by_id = {r["item_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate item in a decision window")
    return by_id


def _watch(rows, target):
    selected = rows[target]
    n, known = len(rows), int(selected.notna().sum())
    hits = int(selected.sum())
    return {
        "selected": n,
        "hits": hits,
        "false": known - hits,
        "unknown": n - known,
        "precision_known": rate(hits, known),
        "precision_bounds": [rate(hits, n), rate(hits + n - known, n)],
    }


def _paired(rows, target, model, baseline, *, price=False):
    paired = rows[[target, model, baseline, "reference_gp"]].dropna()
    if paired.empty:
        return {"matched": 0}
    observed = paired[target]
    losses = {}
    for label, column in (("model", model), ("baseline", baseline)):
        delta = paired[column] - observed
        loss = delta.abs() / paired.reference_gp * 10000 if price else delta**2
        losses[label] = float(loss.mean())
    return {"matched": len(paired), **losses, "gain": losses["baseline"] - losses["model"]}


def _metrics(rows):
    raw = rows[rows.alert]
    watches = rows[rows.onset_watch]
    # The first crossing is a five-minute average. Its bucket start gives a
    # conservative time-to-cross bound. The seal happens after the recorded integer
    # issue second and strictly before ts, so only a later bucket proves five minutes.
    full_lead = (
        raw.dumped.eq(1) & raw.blind_crossed.eq(0) & (raw.first_cross_ts - raw.ts >= BUCKET_S)
    )
    hits = raw[raw.dumped == 1]
    price = rows.dropna(subset=["realized_low_gp"])
    return {
        "candidate_rows": len(rows),
        "resolved_low_prices": len(price),
        "unknown_low_prices": len(rows) - len(price),
        "raw_alerts": {
            **_watch(raw, "dumped"),
            "hits_with_clear_blind_bar_and_5m_after_issue": int(full_lead.sum()),
            "of_those_with_clean_observed_history": int(
                (full_lead & raw.observed_history_clean).sum()
            ),
            "hits_with_unseen_blind_bar": int(hits.blind_crossed.isna().sum()),
            "hits_already_crossed_in_blind_bar": int(hits.blind_crossed.eq(1).sum()),
        },
        "onset_watches": _watch(watches, "onset"),
        "item_frequency_onset_watches": _watch(rows[rows.onset_baseline_watch], "onset"),
        "drop_brier_vs_item_frequency": _paired(
            rows, "dumped", "drop_probability", "item_frequency_probability"
        ),
        "onset_brier_vs_item_frequency": _paired(
            rows, "onset", "onset_probability", "onset_item_baseline"
        ),
        "median_price_mae_bps_vs_current": _paired(
            rows, "realized_low_gp", "low_p50_gp", "current_gp", price=True
        ),
        "median_price_mae_bps_vs_previous_low": _paired(
            rows, "realized_low_gp", "low_p50_gp", "prior_low_gp", price=True
        ),
        "p10_lower_price": {
            "known": len(price),
            "fraction_strictly_below": rate(
                (price.realized_low_gp < price.low_p10_gp).sum(), len(price)
            ),
            "fraction_at_or_below": rate(
                (price.realized_low_gp <= price.low_p10_gp).sum(), len(price)
            ),
        },
    }


def _numeric(item, key, *, probability=False):
    x = item[key]
    if not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"Invalid {key}")
    if (probability and not 0 <= x <= 1) or (not probability and x <= 0):
        raise ValueError(f"Invalid {key}")
    return x


def _decision_rows(record, labels, now):
    selected = _by_item(record["rows"])
    labels = _by_item(labels)
    if labels.keys() - selected.keys():
        raise ValueError("Outcome contains an item outside the sealed forecast")
    ts = record["as_of"]
    rows = []
    for item_id, f in selected.items():
        outcome = labels.get(item_id, {})
        r = {"ts": ts, "issued_at": record["issued_at"], "item_id": item_id}
        for key in ("low_p10_gp", "low_p50_gp", "reference_gp", "drop_probability"):
            r[key] = _numeric(f, key, probability=key == "drop_probability")
        if r["low_p10_gp"] > r["low_p50_gp"]:
            raise ValueError("Crossed forecast quantiles")
        for key in (
            "item_frequency_probability",
            "prior_low_gp",
            "onset_probability",
            "onset_item_baseline",
        ):
            r[key] = (
                _numeric(f, key, probability=key != "prior_low_gp")
                if f.get(key) is not None
                else np.nan
            )
        eligible = pd.notna(r["onset_probability"])
        if eligible != pd.notna(r["onset_item_baseline"]):
            raise ValueError("Onset probability and comparator must be issued together")
        r["observed_history_clean"] = eligible
        for key in ("alert", "onset_watch", "onset_baseline_watch"):
            flag = f.get(key, False)
            if type(flag) is not bool or (flag and key.startswith("onset") and not eligible):
                raise ValueError(f"Invalid {key}")
            r[key] = flag
        r["current_gp"] = r["reference_gp"]
        for key in (
            "realized_low_gp",
            "dumped",
            "first_cross_ts",
            "outcome_known_ts",
            "blind_crossed",
            "blind_known_ts",
        ):
            val = outcome.get(key)
            r[key] = val if val is not None else np.nan
        if pd.isna(r["outcome_known_ts"]) or r["outcome_known_ts"] > now:
            r.update(realized_low_gp=np.nan, dumped=np.nan, first_cross_ts=np.nan)
        if pd.isna(r["blind_known_ts"]) or r["blind_known_ts"] > now:
            r["blind_crossed"] = np.nan
        if pd.notna(r["dumped"]):
            if (
                r["dumped"] not in (0, 1)
                or not math.isfinite(r["realized_low_gp"])
                or r["realized_low_gp"] <= 0
            ):
                raise ValueError("Malformed outcome")
            if r["dumped"] == 1 and r["first_cross_ts"] not in range(ts, ts + HORIZON, BUCKET_S):
                raise ValueError("Crossing bucket outside the forecast window")
        if pd.notna(r["blind_crossed"]) and r["blind_crossed"] not in (0, 1):
            raise ValueError("Malformed blind-bar outcome")
        rows.append(r)
    for key in ("alert", "onset_watch", "onset_baseline_watch"):
        if sum(r[key] for r in rows) > 1:
            raise ValueError(f"Multiple {key} flags in one window")
    return rows


def results(root, *, market=None, now=None):
    now = int(time.time()) if now is None else int(now)
    root = Path(root)
    spec = _json(root / "trial.json")
    start, end = spec["start"], spec["end"]
    if start % HORIZON or end % HORIZON or end <= start or spec["cutoff"] >= start:
        raise ValueError("Invalid trial dates or training cutoff")
    scheduled = set(range(start, end, HORIZON))
    due = {t for t in scheduled if t <= now}
    sealed, mature, labeled = set(), set(), set()
    items = []
    sealed_rows = pending_rows = pending_raw = pending_onset = 0
    for path in sorted((root / "forecasts").glob("*.json")):
        f = _json(path)
        ts = f["as_of"]
        if ts not in scheduled or ts in sealed or path.name != f"{ts}.json":
            raise ValueError("Duplicate, misplaced or out-of-trial forecast")
        if f["revision"] != spec["revision"] or f["horizon_end"] != ts + HORIZON:
            raise ValueError("Mixed revision or inconsistent forecast horizon")
        if not ts - BUCKET_S <= f["issued_at"] < ts or f["issued_at"] < spec["cutoff"]:
            raise ValueError("Forecast outside the allowed pre-window issuance interval")
        _by_item(f["rows"])
        if f["issued_at"] > now:
            continue
        sealed.add(ts)
        sealed_rows += len(f["rows"])
        if ts + HORIZON > now:
            pending_rows += len(f["rows"])
            pending_raw += sum(r.get("alert") is True for r in f["rows"])
            pending_onset += sum(r.get("onset_watch") is True for r in f["rows"])
            continue
        mature.add(ts)
        observation = root / "outcomes" / path.name
        if market is not None:
            from ml.selloff_trial import grade

            labels = grade(market, f)
            labeled.add(ts)
        elif observation.is_file():
            outcome = _json(observation)
            if outcome["as_of"] != ts or outcome.get("revision", spec["revision"]) != f["revision"]:
                raise ValueError("Outcome does not match the sealed window and revision")
            labels = outcome["rows"]
            labeled.add(ts)
        else:
            labels = []
        items.extend(_decision_rows(f, labels, now))
    summary = {
        "revision": spec["revision"],
        "start_utc": utc(start),
        "end_utc_exclusive": utc(end),
        "graded_at_utc": utc(now),
        "scheduled_clocks": len(scheduled),
        "due_clocks": len(due),
        "valid_sealed_clocks": len(sealed),
        "missing_due_clocks": len(due - sealed),
        "mature_sealed_clocks": len(mature),
        "sealed_candidate_rows": sealed_rows,
        "pending_candidate_rows": pending_rows,
        "pending_raw_alerts": pending_raw,
        "pending_onset_watches": pending_onset,
        "mature_unsealed_clocks": sum(t + HORIZON <= now for t in due - sealed),
        "mature_sealed_clocks_with_outcome_source": len(labeled),
        "utc_dates_with_mature_seals": len({t // DAY for t in mature}),
        "outcomes_source": "explicit_market_checkpoint" if market else "sealed_outcome_files",
    }
    if not items:
        return summary | {"candidate_rows": 0, "by_utc_date": {}}
    rows = pd.DataFrame(items)
    rows["onset"] = onset_labels(rows)
    return (
        summary
        | _metrics(rows)
        | {
            "by_utc_date": {
                utc(day * DAY)[:10]: {
                    "mature_clocks_with_candidates": group.ts.nunique(),
                    **_metrics(group),
                }
                for day, group in rows.groupby(rows.ts // DAY)
            }
        }
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--market", type=Path, help="Re-grade sealed references on a checkpointed market snapshot"
    )
    args = parser.parse_args(argv)
    print(json.dumps(results(args.directory, market=args.market), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
