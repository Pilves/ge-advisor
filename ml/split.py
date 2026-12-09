"""Walk-forward folds by UTC day with an embargo. Pure Python, so its guarantees are tested
without the ml dependency group.

A fold tests one UTC day and trains on every row whose outcome window closed before that day
started: t + embargo <= day start. The embargo must be at least the outcome window (60 min for
the fill labels, 6 h for profit at 6 h), plus a little for the newest bucket's fetch delay.
"""

from collections.abc import Sequence
from dataclasses import dataclass

DAY = 86_400
EMBARGO_FILL_S = 65 * 60  # labels up to 60 min after the decision, as R22 T2
EMBARGO_PROFIT_S = 6 * 3600 + 5 * 60  # profit at 6 h, as R22 T1


@dataclass(frozen=True)
class Fold:
    day: int  # UTC midnight of the test day
    train: tuple[int, ...]  # row positions
    test: tuple[int, ...]


def folds(
    times: Sequence[int], *, embargo: int, min_train: int = 1, first_day: int | None = None
) -> list[Fold]:
    """One fold per UTC day that has rows (from `first_day` on, if given) and at least
    `min_train` training rows: train = rows with t + embargo <= the day's start."""
    if embargo < 0:
        raise ValueError("embargo must be >= 0")
    days = sorted({t // DAY * DAY for t in times})
    out = []
    for day in days:
        if first_day is not None and day < first_day:
            continue
        train = tuple(i for i, t in enumerate(times) if t + embargo <= day)
        test = tuple(i for i, t in enumerate(times) if day <= t < day + DAY)
        if len(train) >= min_train and test:
            out.append(Fold(day, train, test))
    return out
