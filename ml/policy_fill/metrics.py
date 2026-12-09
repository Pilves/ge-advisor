"""Offline binary prediction diagnostics. Differences always mean candidate minus baseline."""

import math
import random
from bisect import bisect_right
from dataclasses import dataclass
from itertools import groupby
from operator import itemgetter

# Logarithmic calculations need finite odds even for a reported probability of zero or one.
# The study's Brier score and AUC use the original probabilities.
EPS = 1e-6


def _prob(p):
    if not 0 <= p <= 1:
        raise ValueError("probability must be in [0, 1]")
    return float(p)


def _label(y):
    if y not in (0, 1):
        raise ValueError("expected a known binary label")
    return int(y)


def _clipped(p):
    return min(1 - EPS, max(EPS, _prob(p)))


def _log_loss(y, p):
    q = _clipped(p)
    return -math.log(q) if y else -math.log1p(-q)


def _logit(p):
    q = _clipped(p)
    return math.log(q) - math.log1p(-q)


def _sigmoid(x):
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1 + exp_x)


def _quantile(sorted_values, q):
    index = q * (len(sorted_values) - 1)
    lo, hi = math.floor(index), math.ceil(index)
    return sorted_values[lo] + (index - lo) * (sorted_values[hi] - sorted_values[lo])


def _ranks(y, p, cluster):
    """Pre-sort once so bootstrap draws only change the weights on tied score groups."""
    rows = sorted(zip(p, y, cluster, strict=True), key=itemgetter(0))
    return [[(label, item) for _, label, item in tied] for _, tied in groupby(rows, itemgetter(0))]


def _auc(ranks, weights):
    positives = negatives = twice_wins = 0
    for tied in ranks:
        pos = neg = 0
        for label, item in tied:
            if label:
                pos += weights[item]
            else:
                neg += weights[item]
        twice_wins += pos * (2 * negatives + neg)
        positives += pos
        negatives += neg
    return twice_wins / (2 * positives * negatives) if positives and negatives else None


def metrics(y, p):
    """Mean Brier score, mean natural-log loss and tie-adjusted AUC for known outcomes."""
    pairs = [(_label(label), _prob(pred)) for label, pred in zip(y, p, strict=True)]
    if not pairs:
        return {"brier": None, "log_loss": None, "auc": None}
    ys, ps = zip(*pairs, strict=True)
    return {
        "brier": math.fsum((label - pred) ** 2 for label, pred in pairs) / len(pairs),
        "log_loss": math.fsum(_log_loss(label, pred) for label, pred in pairs) / len(pairs),
        "auc": _auc(_ranks(ys, ps, [0] * len(pairs)), [1]),
    }


def adjust(p, offset):
    """Apply the fitted intercept shift to a single prediction's clipped log odds."""
    return _sigmoid(_logit(p) + offset)


def fit_offset(y, p):
    """Minimize summed logistic loss plus offset²/2 (unit-normal prior, slope fixed at one)."""
    pairs = [(_label(label), _logit(pred)) for label, pred in zip(y, p, strict=True)]
    logits = [odds for _, odds in pairs]
    positives = sum(label for label, _ in pairs)
    # The strictly increasing derivative b + sum(sigmoid(logit(p_i) + b) - y_i)
    # crosses zero in [-n, n], including all-positive or all-negative samples.
    lo, hi = -len(pairs), len(pairs)
    for _ in range(64):
        b = (lo + hi) / 2
        derivative = b + math.fsum(_sigmoid(z + b) for z in logits) - positives
        if derivative == 0:
            return b
        if derivative < 0:
            lo = b
        else:
            hi = b
    return (lo + hi) / 2


@dataclass(frozen=True)
class PaceRates:
    """Smoothed empirical-rate model; an empty cut list uses the pooled rate for all cases."""

    cuts: tuple[float, ...]
    rates: tuple[float, ...]
    pooled: float

    def __call__(self, pace):
        if not self.cuts or pace is None or not math.isfinite(pace):
            return self.pooled
        return self.rates[bisect_right(self.cuts, pace)]

    def as_dict(self):
        return {"cuts": list(self.cuts), "rates": list(self.rates), "pooled": self.pooled}

    @classmethod
    def from_dict(cls, data):
        cuts = tuple(float(v) for v in data["cuts"])
        rates = tuple(_prob(p) for p in data["rates"])
        if (len(cuts), len(rates)) not in ((0, 0), (2, 3)):
            raise ValueError("expected two pace cutoffs and three rates, or neither")
        if cuts and (not all(map(math.isfinite, cuts)) or cuts[0] >= cuts[1]):
            raise ValueError("pace cutoffs must be finite and strictly increasing")
        return cls(cuts, rates, _prob(data["pooled"]))


def fit_pace(y, paces):
    """Fit pace thirds to finite training paces and Beta(1,1) rates to known training labels.

    Use the training-wide smoothed rate for a missing pace, coincident cutoffs or a cell with
    fewer than 20 rows. Each cutoff belongs to the upper cell, as in fill_record._third.
    """
    pairs = [(_label(label), pace) for label, pace in zip(y, paces, strict=True)]
    pooled = (1 + sum(label for label, _ in pairs)) / (len(pairs) + 2)
    finite = [(label, pace) for label, pace in pairs if pace is not None and math.isfinite(pace)]
    if not finite:
        return PaceRates((), (), pooled)
    values = sorted(pace for _, pace in finite)
    cuts = (_quantile(values, 1 / 3), _quantile(values, 2 / 3))
    if cuts[0] == cuts[1]:
        return PaceRates((), (), pooled)
    cells = [[], [], []]
    for label, pace in finite:
        cells[bisect_right(cuts, pace)].append(label)
    rates = tuple(
        (1 + sum(cell)) / (len(cell) + 2) if len(cell) >= 20 else pooled for cell in cells
    )
    return PaceRates(cuts, rates, pooled)


def paired_intervals(y, p, baseline, items, draws=2000, seed=28):
    """Paired order-weighted differences and two-sided 95% item-cluster percentile intervals.

    Resample as many whole items as observed with replacement. Single-class draws contribute
    to both losses. AUC intervals use only draws containing both classes. With fewer than two
    items, or fewer than ten defined replicates for a metric, leave its endpoints unknown.
    """
    rows = [
        (_label(a), _prob(b), _prob(c), item)
        for a, b, c, item in zip(y, p, baseline, items, strict=True)
    ]
    if draws < 0:
        raise ValueError("draws must be nonnegative")
    ys = [r[0] for r in rows]
    ps = [r[1] for r in rows]
    bs = [r[2] for r in rows]
    index = {item: i for i, item in enumerate(dict.fromkeys(row[3] for row in rows))}
    ids = [index[row[3]] for row in rows]
    candidate = metrics(ys, ps)
    control = metrics(ys, bs)
    distributions = {key: [] for key in candidate}
    # Cache each item's additive loss differences and both models' immutable score orderings.
    sizes = [0] * len(index)
    brier = [0.0] * len(index)
    logs = [0.0] * len(index)
    for (label, pred, ref, _), i in zip(rows, ids, strict=True):
        sizes[i] += 1
        brier[i] += (pred - label) ** 2 - (ref - label) ** 2
        logs[i] += _log_loss(label, pred) - _log_loss(label, ref)
    ranks = _ranks(ys, ps, ids)
    reference_ranks = _ranks(ys, bs, ids)
    rng = random.Random(seed)
    if len(index) > 1:
        for _ in range(draws):
            weights = [0] * len(index)
            for i in rng.choices(range(len(index)), k=len(index)):
                weights[i] += 1
            n = sum(a * b for a, b in zip(weights, sizes, strict=True))
            distributions["brier"].append(
                sum(a * b for a, b in zip(weights, brier, strict=True)) / n
            )
            distributions["log_loss"].append(
                sum(a * b for a, b in zip(weights, logs, strict=True)) / n
            )
            auc = _auc(ranks, weights)
            if auc is not None:
                distributions["auc"].append(auc - _auc(reference_ranks, weights))
    result = {}
    for key, values in distributions.items():
        delta = None if candidate[key] is None else candidate[key] - control[key]
        values.sort()
        sufficient = len(values) >= 10
        result[key] = {
            "delta": delta,
            "low": _quantile(values, 0.025) if sufficient else None,
            "high": _quantile(values, 0.975) if sufficient else None,
            "valid_draws": len(values),
        }
    return result


def brier_bounds(y, p, baseline):
    """Sharp lower/upper candidate-minus-baseline Brier differences over every placed order.

    A None label can be 0 or 1. Its two losses move together across models because both predict
    the same unknown outcome. These are identification bounds, with no sampling uncertainty.
    """
    lows, highs = [], []
    for label, pred, ref in zip(y, p, baseline, strict=True):
        pred, ref = _prob(pred), _prob(ref)
        possibilities = (0, 1) if label is None else (_label(label),)
        diffs = [(pred - value) ** 2 - (ref - value) ** 2 for value in possibilities]
        lows.append(min(diffs))
        highs.append(max(diffs))
    return (math.fsum(lows) / len(lows), math.fsum(highs) / len(highs)) if lows else (None, None)
