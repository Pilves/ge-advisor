"""Choose a listing from the account and public data known by this visit."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ml.checkin_exit import book, execution
from ml.checkin_study.charts import OFFSET
from ml.roundtrip.market import DAY, HOUR
from ml.roundtrip.wallet import EXEMPT

DAYS = 14
SIMPLE = (*book.FIXED, "history")


@dataclass(frozen=True)
class Decision:
    quotes: dict[str, int]
    ladder: tuple[int, ...]
    last: int
    fallback: bool


def validate(model):
    fit = model["fit"]
    if (
        model.get("schema") != "checkin-sale-v1"
        or model["features"] != list(book.FEATURES)
        or fit["directions"] != list(book.DIRECTION)
        or not 0 < fit["last_input"] < fit["last_target"] < fit["cutoff"]
        or set(model["heads"]) != {"sold", "loss"}
        or any(len(head["trees"]) != 160 for head in model["heads"].values())
    ):
        raise ValueError("Incompatible exit model")


def prior_windows(tape, t, hours, item, prices):
    """Only fully closed, same-hour previous selling periods can enter the rule."""
    if not 1 <= hours < 24 or t % HOUR:
        raise ValueError("A prior window would not be known")
    volumes = []
    marks = []
    for n in range(1, DAYS + 1):
        start = t - n * DAY
        end = start + hours * HOUR
        if end + OFFSET >= t:
            raise ValueError("A previous outcome crosses this visit")
        rows, good = execution.rows_for(tape, start, end, item)
        volumes.append(execution.interest(rows, good, prices))
        marks.append(tape.mark(end, item))
    return np.array(volumes).transpose(1, 0, 2), np.array(marks)[:, None]


def history(panel, qty, bid, volumes, marks):
    """Maximize mean net GP less a standard error, keeping the old quote on a tie."""
    sold = execution.absorb(volumes, qty, execution.MAIN)
    losses = (qty - sold) * np.maximum(0, bid - marks)
    net = sold * panel.returns - losses
    if net.shape != (DAYS, len(panel.prices)):
        raise ValueError("Missing complete history")
    score = net.mean(axis=0) - net.std(axis=0, ddof=1) / np.sqrt(DAYS)
    best = int(score.argmax())
    base = panel.prices.index(panel.choices[book.BASE])
    return panel.prices[base] if score[base] == score[best] else panel.prices[best]


def predict(head, features):
    """Walk one exported head for one row, in tree order.

    visit_rank.predict belongs to the visit-return model, and the native engine
    rejects heads outside that schema, so the sale model keeps its own walker.
    """
    score = head["base"]
    for tree in head["trees"]:
        node = tree[0]
        while len(node) != 1:
            k, cut, left, right = node
            node = tree[left if features[k] <= cut else right]
        score += node[0]
    return score


def scores(model, panel):
    x = panel.features.tolist()
    return tuple(
        [predict(model["heads"][name], features) for features in x] for name in ("sold", "loss")
    )


class Listings:
    """One cache per timestamp. No order identity, future volume or fill rate as inputs."""

    def __init__(self, tape, model, t, hours):
        if t % HOUR or t < model["fit"]["cutoff"] or not 1 <= hours < 24:
            raise ValueError("Invalid prediction time")
        self.tape = tape
        self.model = model
        self.t = t
        self.hours = hours
        self.prior = lru_cache(1024)(self.prior)
        self.quote = lru_cache(8192)(self.quote)

    def prior(self, item, prices):
        return prior_windows(self.tape, self.t, self.hours, item, prices)

    def quote(self, item, bid, qty, listed=0):
        """Price the holding once for all policies, keeping an old order if data are absent."""
        if min(bid, qty) < 1 or listed < 0:
            raise ValueError("Expected a positive position at the visit")
        t = self.t
        current = self.tape.prices(t, item)
        original = current.get(book.BASE) or listed
        bars, last = book.readings(self.tape.market, t, item, t + OFFSET)
        panel = book.make(
            bars,
            base=current.get(book.BASE),
            middle=current.get("middle"),
            hours=self.hours,
            hour=t // HOUR % 24,
            bid=bid,
            qty=qty,
            exempt=item in EXEMPT,
        )
        if panel is None:
            return Decision(dict.fromkeys(book.PROFILES, original), (original,), last, True)
        fixed = history(panel, qty, bid, *self.prior(item, panel.prices))
        sold, loss = scores(self.model, panel)
        choices = {**panel.choices, "history": fixed, **book.pick(panel, sold, loss, bid)}
        if (
            panel.choices[book.BASE] != original
            or not 0 < last < t + OFFSET
            or set(choices) != set(book.PROFILES)
            or not set(choices.values()) <= set(panel.prices)
        ):
            raise ValueError("Incomplete price ladder or a late input")
        return Decision(choices, panel.prices, last, False)
