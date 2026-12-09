"""Calibration from observed GE Bridge offer exposure, per liquidity band.

Bucket averages do not reveal queue position or the conditional probability of a fill. Fills are
lumpy (research r1: most observed intervals fill nothing, and a filling offer often takes all the
crossing volume), so capture is pooled per band and side (total fills / total crossing volume)
and shrunk toward a prior until enough offers support it. These are shrunk observations, not
confidence bounds or evidence of a trading edge.
"""

import sqlite3
from collections.abc import Sequence

from ge_advisor import db, offer_ledger, quality
from ge_advisor.config import Config
from ge_advisor.engine.model import Params

# Liquidity bands by the thinner side's mean volume per observed hour: thin, mid, deep.
BANDS = ("thin", "mid", "deep")
BAND_EDGES = (1_000, 20_000)
# Capture departs from its prior only with this many eligible offers per band and side, and the
# prior weighs as this many offers.
CAPTURE_MIN_OFFERS = 10
CAPTURE_PRIOR_STRENGTH = 20
OVERNIGHT_PRIOR_STRENGTH = 20
SIDES = ("buy", "sell")
# liquidity_tiers' last result, keyed by exactly what it read; replaced as a whole, like the
# screener's hour caches.
_tiers: tuple[tuple, dict[int, int]] | None = None


def tier_priors(params: Params) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Per-band (capture, kappa) priors for capture_estimates; a kappa prior of 0 uses kappa."""
    return (
        tuple(getattr(params, f"capture_prior_{band}") for band in BANDS),
        tuple(getattr(params, f"kappa_prior_{band}") or params.kappa for band in BANDS),
    )


def liquidity_tiers(conn: sqlite3.Connection, now: int, cfg: Config) -> dict[int, int]:
    """Item -> band index into BANDS by the thinner side's mean volume per observed hour, over
    the last 7 days of non-suspect hourly buckets.

    Every item is divided by the same number of observed hours, so an hour in which it did not
    trade counts as zero volume rather than being skipped. Items with no row get no band.

    The bands read only closed hourly buckets, so they stay fixed between hour boundaries until
    an hourly fetch changes fetch_log; the last result is kept for that long. Treat it as
    read-only.
    """
    global _tiers
    hour_start = max(cfg.model_epoch, now - 7 * 86400)
    suspects_h = quality.suspect_buckets(conn, "1h", hour_start, now, share=cfg.suspect_share)
    excluded = sorted(suspects_h)
    # The hour starts the query below can read, and what fetch_log says about them.
    first, last = -(-hour_start // 3600) * 3600, (now - 3600) // 3600 * 3600
    fetched = conn.execute(
        "SELECT max(fetched_at), count(*), sum(n_items), sum(revised) FROM fetch_log"
        " WHERE endpoint = '1h' AND ts >= ? AND ts <= ?",
        (first, last),
    ).fetchone()
    key = (
        first,
        last,
        tuple(ts for ts in excluded if ts <= last),
        tuple(fetched),
        db.market_cache_identity(conn),
    )
    hit = _tiers
    if hit is not None and hit[0] == key:
        return hit[1]
    omit = f" AND ts NOT IN ({','.join('?' * len(excluded))})" if excluded else ""
    window = (hour_start, now - 3600, *excluded)
    hours = conn.execute(
        f"SELECT count(DISTINCT ts) FROM bucket_1h WHERE ts >= ? AND ts <= ?{omit}", window
    ).fetchone()[0]
    tiers = {}
    for item_id, high, low in conn.execute(
        "SELECT item_id, sum(high_vol), sum(low_vol) FROM bucket_1h "
        f"WHERE ts >= ? AND ts <= ?{omit} GROUP BY item_id",
        window,
    ):
        side = min(high, low)
        tiers[item_id] = sum(side >= edge * hours for edge in BAND_EDGES)
    _tiers = (key, tiers)
    return tiers


def capture_estimates(
    conn: sqlite3.Connection,
    now: int,
    cfg: Config,
    prior: float | Sequence[float],
    kappa_prior: float | Sequence[float] = 1.0,
) -> tuple:
    """Return item bands and one summary per band (see tier_priors for per-band priors).

    Capture comes from resting GE Bridge offers; learned capture may exceed
    its prior, up to 1. The profit multiplier never rises above its prior or 1. Open offers
    contribute exposure through the last closed bucket, so slow unsold offers do not vanish just
    because they are still open. Buy and sell samples remain separate; the model's shared capture
    uses the slower side. Imported offers are never calibration data.
    """
    n_bands = len(BANDS)
    priors = (prior,) * n_bands if isinstance(prior, (int, float)) else tuple(prior)
    kappa_priors = (
        (kappa_prior,) * n_bands if isinstance(kappa_prior, (int, float)) else tuple(kappa_prior)
    )
    since = max(cfg.model_epoch, now - cfg.retention_5m_days * 86400)
    tiers = liquidity_tiers(conn, now, cfg)

    def band(sample: dict) -> int | None:
        tier = sample["tier"]
        return tiers.get(sample["item_id"]) if tier is None else tier

    overnight_groups = [[] for _ in range(n_bands)]
    for sample in offer_ledger.overnight_capture_samples(conn, cfg, now=now):
        if (tier := band(sample)) is not None and 0 <= tier < n_bands:
            overnight_groups[tier].append(sample)
    speed_by_tier = [0] * n_bands
    for sample in offer_ledger.fill_speed_samples(conn, since_ts=since):
        tier = tiers.get(sample["item_id"])
        if tier is not None:
            speed_by_tier[tier] += 1
    groups = [{side: [] for side in SIDES} for _ in range(n_bands)]
    unexplained = [{side: 0 for side in SIDES} for _ in range(n_bands)]
    bridge_offers = [{side: 0 for side in SIDES} for _ in range(n_bands)]
    for sample in offer_ledger.resting_capture_samples(conn, cfg, now=now):
        if (tier := band(sample)) is None or not 0 <= tier < n_bands:
            continue
        if sample["filled"] > sample["crossing"]:
            unexplained[tier][sample["side"]] += 1
        elif sample["crossing"]:
            groups[tier][sample["side"]].append(
                (sample["filled"], sample["crossing"], sample["open"])
            )
            bridge_offers[tier][sample["side"]] += 1
    summaries = []
    for tier, samples in enumerate(groups):
        prior = priors[tier]
        side_stats = {}
        for side in SIDES:
            observations = samples[side]
            filled = sum(s[0] for s in observations)
            crossing = sum(s[1] for s in observations)
            n = len(observations)
            # Pooled over offers: per-offer ratios of lumpy fills are mostly 0 or everything.
            raw = filled / crossing if crossing else None
            # Contradictory samples are already excluded above and remain visible. They must
            # not erase valid slowdown evidence by switching the whole side back to its prior.
            calibrated = n >= CAPTURE_MIN_OFFERS
            shrunk = (
                (raw * n + CAPTURE_PRIOR_STRENGTH * prior) / (n + CAPTURE_PRIOR_STRENGTH)
                if calibrated
                else prior
            )
            side_stats[side] = {
                "offers": n,
                "bridge_offers": bridge_offers[tier][side],
                "filled": filled,
                "crossing": crossing,
                "observed": raw,
                "estimate": min(1.0, shrunk),
                "calibrated": calibrated,
                "open_offers": sum(s[2] for s in observations),
                "unexplained": unexplained[tier][side],
            }
        n = sum(s["offers"] for s in side_stats.values())
        filled = sum(s["filled"] for s in side_stats.values())
        crossing = sum(s["crossing"] for s in side_stats.values())
        bridge = overnight_groups[tier]
        bridge_filled = sum(s["filled"] for s in bridge)
        bridge_crossing = sum(s["crossing"] for s in bridge)
        bridge_n = len(bridge)
        bridge_observed = bridge_filled / bridge_crossing if bridge_crossing else None
        bridge_estimate = (
            (bridge_observed * bridge_n + OVERNIGHT_PRIOR_STRENGTH * prior)
            / (bridge_n + OVERNIGHT_PRIOR_STRENGTH)
            if bridge_n >= CAPTURE_MIN_OFFERS
            else prior
        )
        bridge_summary = {
            "offers": bridge_n,
            "filled": bridge_filled,
            "crossing": bridge_crossing,
            "observed": bridge_observed,
            "estimate": min(1.0, max(0.0, bridge_estimate)),
            "calibrated": bridge_n >= CAPTURE_MIN_OFFERS,
            "exact": _bridge_observation([s for s in bridge if s["match"] == "EXACT"]),
            "modified": _bridge_observation([s for s in bridge if s["match"] == "MODIFIED"]),
            "price_overrides": _bridge_observation([s for s in bridge if s["price_override"]]),
            "quantity_overrides": _bridge_observation(
                [s for s in bridge if s["quantity_override"]]
            ),
        }
        # Keep the configured prior until completed GE Bridge round trips supply a profit sample.
        kappa = min(1.0, kappa_priors[tier])
        slower = min(SIDES, key=lambda side: side_stats[side]["estimate"])
        summaries.append(
            {
                "tier": tier + 1,
                "band": BANDS[tier],
                "prior": prior,
                "kappa_prior": kappa,
                "offers": n,
                "filled": filled,
                "crossing": crossing,
                "observed": filled / crossing if crossing else None,
                "estimate": side_stats[slower]["estimate"],
                "estimate_side": slower,
                "estimate_offers": side_stats[slower]["offers"],
                "calibrated": any(s["calibrated"] for s in side_stats.values()),
                "unexplained": sum(s["unexplained"] for s in side_stats.values()),
                "sides": side_stats,
                "overnight_capture": bridge_summary,
                "flip_fill_speed_samples": speed_by_tier[tier],
                "open_offers": sum(s["open_offers"] for s in side_stats.values()),
                "profit_offers": 0,
                "observed_kappa": None,
                "kappa": kappa,
                "incomplete_profit": 0,
                "unknown_price_profit": 0,
            }
        )
    return tiers, summaries


def _bridge_observation(samples: list[dict]) -> dict:
    filled = sum(sample["filled"] for sample in samples)
    crossing = sum(sample["crossing"] for sample in samples)
    return {
        "offers": len(samples),
        "observed": filled / crossing if crossing else None,
    }
