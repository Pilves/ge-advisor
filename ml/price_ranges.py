"""Frozen post-epoch hourly price-quantile experiment. No order fills are inferred here."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from ge_advisor.config import Config
from ge_advisor.engine.shadow import HOUR_KNOWN_S
from ge_advisor.ingest import flag_suspects
from ml.hourly_regime import BASE, DAY, HOUR, read_tape
from ml.snapshots import open_snapshot

FITS = (1794960000, 1795046400)  # 2026-11-18 and 19 at 00:00 UTC
HORIZONS = (2, 6)
QS = np.array([0.25, 0.5, 0.75])


def availability(ts, fetched, counts, as_of):
    usable = (counts > 0) & (ts + HOUR <= fetched) & (fetched < as_of)
    flags = flag_suspects(zip(ts[usable], counts[usable], strict=True), Config().suspect_share)
    return usable & ~np.isin(ts, list(flags))


def universe(ids, tape, ts, valid, cutoff):
    low, sell, high, buy = tape
    known = valid & (ts >= cutoff - 7 * DAY) & (ts + HOUR_KNOWN_S < cutoff)
    sold = sell[known].sum(axis=0)
    bought = buy[known].sum(axis=0)
    units = np.minimum(sold, bought)
    gp = np.minimum(
        np.nansum(low[known] * sell[known], axis=0), np.nansum(high[known] * buy[known], axis=0)
    )
    members = set()
    for scores in (units, gp):
        order = np.lexsort((ids, -scores))
        members.update(int(i) for i in order[scores[order] > 0][:128])
    return sorted(members)


def at_hour(history, valid, ids, t):
    low, sell, high, buy = (np.where(valid[:, None], x, np.nan) for x in history)
    both = np.isfinite(low) & np.isfinite(high)
    keep = (both.sum(axis=0) >= 8) & both[-3:].all(axis=0)
    if not keep.any():
        return None
    low, sell, high, buy = (v[:, keep] for v in (low, sell, high, buy))
    sell, buy = np.nan_to_num(sell), np.nan_to_num(buy)
    rs, rb = sell[-3:].sum(0), buy[-3:].sum(0)
    ns, nb = sell.sum(0), buy.sum(0)
    pressure = rs / (rs + rb)
    day = 2 * np.pi * (t % DAY) / DAY
    week = 2 * np.pi * (t % (7 * DAY)) / (7 * DAY)
    frame = pd.DataFrame(
        dict(
            ts=t,
            item_id=ids[keep],
            ref_low=low[-1],
            ref_high=high[-1],
            log_price=np.log(low[-1]),
            sell_pressure=pressure,
            pressure_change=pressure - ns / (ns + nb),
            momentum=np.log(low[-1] / np.nanmedian(low[:6], axis=0)),
            spread=np.nanmedian(np.log(high / low), axis=0),
            volatility=np.nanmedian(np.abs(np.diff(np.log(low), axis=0)), axis=0),
            log_sell_volume=np.log1p(ns),
            sell_volume_change=np.log1p(rs / 3) - np.log1p((ns - rs) / 9),
            past_low_ratio=np.nanmin(low[-6:], axis=0) / low[-1],
            day_sin=np.sin(day),
            day_cos=np.cos(day),
            week_sin=np.sin(week),
            week_cos=np.cos(week),
        )
    )
    return frame, keep


def targets(prices, valid, i, horizon, side):
    width = prices.shape[1]
    if i + horizon > len(prices) or not valid[i : i + horizon].all():
        return np.full(width, np.nan)
    window = prices[i : i + horizon]
    return (np.min if side == "low" else np.max)(window, axis=0)


def fit_eligible(t, horizon, fit):
    # Calendar publication lag and actual receipt time are tested separately.
    return t + (horizon - 1) * HOUR + HOUR_KNOWN_S < fit - 6 * HOUR


def dataset(ids, tape, ts, fetched, counts, fit, observed, *, train):
    cutoff = fit - 6 * HOUR
    known = availability(ts, fetched, counts, cutoff)
    selected = universe(ids, tape, ts, known, cutoff)
    ids = ids[selected]
    tape = [a[:, selected] for a in tape]
    target_valid = known if train else availability(ts, fetched, counts, observed + 1)
    frames = []
    stop = cutoff if train else min(fit + DAY - 1, observed)
    start = ts[0] + 13 * HOUR if train else fit
    for t in range(start, stop + 1, HOUR):
        i = (t - ts[0]) // HOUR
        # With an hourly publication allowance the t-1h bar is unavailable at exact t.
        end = (t - HOUR_KNOWN_S - ts[0]) // HOUR + 1
        first = end - 12
        if first < 0 or end > len(ts):
            continue
        valid = known if train else availability(ts, fetched, counts, t)
        result = at_hour([a[first:end] for a in tape], valid[first:end], ids, t)
        if result is None:
            continue
        frame, keep = result
        for h in HORIZONS:
            elapsed = fit_eligible(t, h, fit) if train else t + h * HOUR <= observed
            frame[f"elapsed{h}"] = elapsed
            for side, prices in (("low", tape[0]), ("high", tape[2])):
                frame[f"{side}{h}"] = (
                    targets(prices, target_valid, i, h, side)[keep] if elapsed else np.nan
                )
        frames.append(frame)
    if not frames:
        raise ValueError("No eligible market clocks")
    return pd.concat(frames, ignore_index=True), ids


def raw_prices(ratios, reference):
    return np.exp(ratios) * np.asarray(reference)[:, None]


def monotone(raw):
    return np.sort(raw, axis=1), int(np.any(np.diff(raw, axis=1) < 0, axis=1).sum())


def predictions(train, test, side, h):
    ycol = f"{side}{h}"
    ref = f"ref_{side}"
    known = train.loc[train[ycol].notna()]
    # Relative targets use each training observation's own latest funded side.
    y = np.log(known[ycol] / known[ref])
    model = []
    for q in QS:
        reg = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_iter=40,
            max_leaf_nodes=7,
            learning_rate=0.1,
            min_samples_leaf=40,
            early_stopping=False,
            random_state=28,
        )
        reg.fit(known[BASE], y)
        model.append(reg.predict(test[BASE]))
    estimate, crossed = monotone(raw_prices(np.column_stack(model), test[ref]))
    group = y.groupby(known.item_id)
    empirical = group.quantile(QS).unstack().loc[group.size() >= 60]
    historical = empirical.reindex(test.item_id).to_numpy()
    historical = np.where(np.isnan(historical), np.quantile(y, QS), historical)
    return (
        {
            "model": estimate,
            "item": raw_prices(historical, test[ref]),
            "persistence": np.broadcast_to(test[ref].to_numpy()[:, None], estimate.shape),
        },
        crossed,
        len(known),
    )


def scores(predicted, target, reference):
    ok = np.isfinite(target)
    if not np.any(ok):
        return {"n": 0}
    y = target[ok, None]
    p = predicted[ok]
    loss = np.maximum(QS * (y - p), (QS - 1) * (y - p)) * 10000 / reference[ok, None]
    return dict(
        n=int(ok.sum()),
        pinball_bps=loss.mean(0).tolist(),
        mean_pinball_bps=float(loss.mean()),
        cdf=(y <= p).mean(0).tolist(),
        cover_25_75=float(((p[:, 0] <= y[:, 0]) & (y[:, 0] <= p[:, 2])).mean()),
        mean_width_bps=float(np.mean((p[:, 2] - p[:, 0]) * 10000 / reference[ok])),
    )


def run(market, output):
    (ids, low, sell, high, buy, _), meta = read_tape(market, pilot=False)
    tape = (low, sell, high, buy)
    ts = np.arange(meta["first"], meta["last"] + HOUR, HOUR)
    fetched, counts = np.zeros_like(ts), np.zeros_like(ts)
    with open_snapshot(market, market_only=True) as c:
        for t, f, n in c.execute(
            "SELECT ts,fetched_at,n_items FROM fetch_log WHERE endpoint='1h' "
            "AND http_status=200 AND ts BETWEEN ? AND ?",
            (ts[0].item(), ts[-1].item()),
        ):
            j = (t - meta["first"]) // HOUR
            fetched[j] = f
            counts[j] = n
    records = []
    artifacts = []
    for fit in FITS:
        train, members = dataset(
            ids, tape, ts, fetched, counts, fit, meta["last_fetched"], train=True
        )
        test, _ = dataset(ids, tape, ts, fetched, counts, fit, meta["last_fetched"], train=False)
        print(f"Fit {fit}, {len(members)} items, {len(train)} train, {len(test)} test", flush=True)
        for h in HORIZONS:
            out = test[["ts", "item_id"]].copy()
            out["exit_h"] = h
            elapsed = test[f"elapsed{h}"].to_numpy()
            for side in ("low", "high"):
                arms, crossed, training = predictions(train, test, side, h)
                for j, q in enumerate((25, 50, 75)):
                    out[f"q{q}_{side}"] = arms["model"][:, j]
                target = test[f"{side}{h}"].to_numpy()
                ref = test[f"ref_{side}"].to_numpy()
                records.append(
                    dict(
                        fit=fit,
                        side=side,
                        h=h,
                        members=len(members),
                        training=training,
                        issued=len(test),
                        open_horizon=int((~elapsed).sum()),
                        missing=int((elapsed & ~np.isfinite(target)).sum()),
                        crossed=crossed,
                        scores={key: scores(p, target, ref) for key, p in arms.items()},
                    )
                )
            artifacts.append(out)
    frame = pd.concat(artifacts, ignore_index=True)
    if frame.duplicated(["ts", "item_id", "exit_h"]).any():
        raise ValueError("Duplicate issued forecast")
    output.mkdir(parents=True, exist_ok=True)
    temp = output / "forecasts.partial.parquet"
    frame.to_parquet(temp, index=False)
    os.replace(temp, output / "forecasts.parquet")
    (output / "metrics.json").write_text(
        json.dumps({"market": meta, "results": records}, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.market, args.output)


if __name__ == "__main__":
    main()
