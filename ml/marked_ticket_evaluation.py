"""Compare picks from the same native menus using marked GP and occupied slot-hours.

Each half-hour is an independent opportunity. Overlapping tickets do not share
a bankroll or slots, so these rates measure selection quality at the given size.
"""

from collections import Counter
from datetime import UTC, datetime
from numbers import Integral

import numpy as np

from ml.split import DAY

SCORES = ("hurdle", "direct", "frequency")
ARMS = ("native", *SCORES)
WIDTH = 8
COLUMNS = ("ts", "rank", "item_id", "menu_n", "ok_half", "g_half", "t_half", *SCORES)


def _choose(menu):
    if menu["rank"].duplicated().any() or menu["item_id"].duplicated().any():
        raise ValueError("Duplicate native rank or item within a clock")
    size = int(menu["menu_n"].iloc[0])
    if not menu["menu_n"].eq(size).all() or menu["rank"].max() > size:
        raise ValueError("Inconsistent native menu size")
    shortlist = menu[menu["rank"] <= WIDTH].sort_values("rank")
    scores = shortlist[list(SCORES)].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(scores).all():
        raise ValueError("Every shortlisted ticket requires finite scores for every arm")
    if len(shortlist) != min(WIDTH, size):
        return "incomplete_menu"
    outcomes = shortlist[["g_half", "t_half"]].to_numpy(dtype=float, na_value=np.nan)
    if (
        not shortlist["ok_half"].isin([True]).all()
        or not np.isfinite(outcomes).all()
        or (outcomes[:, 1] <= 0).any()
        or (outcomes[:, 1] > 24).any()
    ):
        return "unsupported_outcome"
    # Native rank order breaks every tie, including ties on negative scores.
    indices = [0, *scores.argmax(axis=0)]
    return {
        arm: (float(outcomes[i, 0]), float(outcomes[i, 1]), int(i))
        for arm, i in zip(ARMS, indices, strict=True)
    }


def _summarize(clocks):
    ungraded = Counter(clock for clock in clocks if isinstance(clock, str))
    picks = [clock for clock in clocks if isinstance(clock, dict)]
    arms = {}
    for arm in ARMS:
        gp = sum(pick[arm][0] for pick in picks)
        hours = sum(pick[arm][1] for pick in picks)
        arms[arm] = {
            "picks": len(picks),
            "changed_vs_native": sum(pick[arm][2] != pick["native"][2] for pick in picks),
            "changed_vs_direct": sum(pick[arm][2] != pick["direct"][2] for pick in picks),
            "marked_gp": gp,
            "occupied_hours": hours,
            "gp_per_occupied_hour": gp / hours if hours else None,
        }
    return {
        "scheduled_clocks": len(clocks),
        "observed_clocks": len(clocks) - ungraded["absent"],
        "graded_clocks": len(picks),
        "coverage": len(picks) / len(clocks),
        "ungraded_clocks": {
            reason: ungraded[reason]
            for reason in ("absent", "incomplete_menu", "unsupported_outcome")
        },
        "arms": arms,
    }


def evaluate(frame, start_ts, stop_ts):
    """Grade all 00:30 and 30:30 minute/second clocks in [start_ts, stop_ts), UTC midnights.

    Lower-ranked candidates beyond the first eight cannot affect selection or
    label coverage. A single missing shortlisted rank or unknown outcome costs
    every arm that clock. All calendar clocks count towards coverage.
    """
    if any(not isinstance(ts, Integral) or ts % DAY for ts in (start_ts, stop_ts)):
        raise ValueError("Start and stop must be UTC midnight Unix seconds")
    start_ts, stop_ts = int(start_ts), int(stop_ts)
    if stop_ts <= start_ts:
        raise ValueError("Stop must follow start")
    if missing := set(COLUMNS) - set(frame.columns):
        raise ValueError(f"Missing evaluation columns: {sorted(missing)}")
    times = frame["ts"].to_numpy(dtype=float, na_value=np.nan)
    if not (np.isfinite(times) & (times == np.floor(times))).all():
        raise ValueError("Expected integer decision timestamps")
    rows = frame.loc[(times >= start_ts) & (times < stop_ts), list(COLUMNS)].copy()
    if not (rows["ts"] % 1800 == 30).all():
        raise ValueError("Decision timestamp is off the registered half-hour calendar")
    for key in ("menu_n", "rank", "item_id"):
        values = rows[key].to_numpy(dtype=float, na_value=np.nan)
        if not (np.isfinite(values) & (values == np.floor(values)) & (values > 0)).all():
            raise ValueError(f"Expected positive integers for {key}")
        rows[key] = values.astype("int64")
    observed = {ts: _choose(menu) for ts, menu in rows.groupby("ts", sort=False)}
    calendar = [observed.get(ts, "absent") for ts in range(start_ts + 30, stop_ts, 1800)]
    daily = {
        datetime.fromtimestamp(day, UTC).date().isoformat(): _summarize(
            calendar[i * 48 : (i + 1) * 48]
        )
        for i, day in enumerate(range(start_ts, stop_ts, DAY))
    }
    return {
        "start_ts": start_ts,
        "stop_ts": stop_ts,
        "menu_width": WIDTH,
        "pooled": _summarize(calendar),
        "daily": daily,
    }
