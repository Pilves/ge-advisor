"""Price a selected residual stack with receipt-known buyer flow or a dated volume model."""

import math

from ge_advisor.engine.shadow import FIVE_KNOWN_S
from ge_advisor.engine.tax import net_proceeds
from ml import bank_relist_model as timing

FEATURES = (*timing.FEATURES, "log_candidate_to_original")
SCHEMA = "banked-ask-fill-fraction-v1"


def price_menu(ts, item_id, original_ask, records, receipts):
    newest = (ts - FIVE_KNOWN_S - 1) // timing.BUCKET * timing.BUCKET
    prices = []
    for t in range(newest - 23 * timing.BUCKET, newest + 1, timing.BUCKET):
        receipt = receipts.get(t)
        if receipt is None or not t + timing.BUCKET <= receipt < ts:
            return [original_ask]
        bar = records.get((item_id, t))
        if bar and bar.high and bar.high.volume > 0 and bar.high.price > 0:
            prices.append(bar.high.price)
    if len(prices) < 3:
        return [original_ask]
    prices.sort()
    candidates = {original_ask}
    for numerator in (1, 3):
        i, remainder = divmod((len(prices) - 1) * numerator, 4)
        other = min(i + 1, len(prices) - 1)
        value = math.floor(((4 - remainder) * prices[i] + remainder * prices[other]) / 4)
        if value > 0:
            candidates.add(value)
    return sorted(candidates)


def observations(ts, item_id, bid, original_ask, qty, records, receipts, exempt):
    menu = price_menu(ts, item_id, original_ask, records, receipts)
    rows = []
    for ask in menu:
        entry = timing.lot_features(ts, item_id, bid, ask, qty, records, receipts, exempt)
        if entry is None:
            return []
        values, mark = entry
        vector = tuple(values[key] for key in timing.FEATURES) + (math.log(ask / original_ask),)
        rows.append((ask, vector, net_proceeds(ask, exempt) - mark))
    return rows


def predict(model, vector):
    score = model["base"]
    for tree in model["trees"]:
        index = 0
        while len(node := tree[index]) != 1:
            feature, threshold, left, right = node
            index = left if vector[feature] <= threshold else right
        score += node[0]
    return min(1.0, max(0.0, score))


def nonincreasing(fractions):
    """Least-squares projection onto descending fills at ascending asks (unit weights)."""
    blocks = []
    for value in fractions:
        blocks.append((value, 1))
        while len(blocks) > 1:
            left, n = blocks[-2]
            right, m = blocks[-1]
            if left / n >= right / m:
                break
            blocks[-2:] = [(left + right, n + m)]
    return [total / count for total, count in blocks for _ in range(count)]


def best_price(asks, fractions, margins, original_ask, qty):
    return max(
        zip(asks, fractions, margins, strict=True),
        key=lambda row: (
            row[1] * qty * row[2],
            row[0] == original_ask,
            -abs(row[0] - original_ask),
            -row[0],
        ),
    )[0]


def validate(model, ts):
    if (
        model is None
        or model["schema"] != SCHEMA
        or model["features"] != list(FEATURES)
        or ts < model["cutoff"]
    ):
        raise ValueError("A compatible model trained before this decision is required")


def choose_price(mode, model, ts, item_id, bid, original_ask, qty, records, receipts, exempt=False):
    """Return a whole-GP ask. Missing price or mark evidence retains the original ask."""
    if mode == "original":
        return original_ask
    if mode == "learned_price":
        validate(model, ts)
    elif mode != "flow_price":
        raise ValueError(f"Unknown relist price mode {mode!r}")
    rows = observations(ts, item_id, bid, original_ask, qty, records, receipts, exempt)
    if len(rows) < 2:
        return original_ask
    asks, vectors, margins = zip(*rows, strict=True)
    if mode == "learned_price":
        fractions = nonincreasing([predict(model, v) for v in vectors])
    else:
        fractions = [v[0] for v in vectors]
    return best_price(asks, fractions, margins, original_ask, qty)
