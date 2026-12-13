"""Vary the number of boosting rounds independently from the age of training orders."""

ROUNDS = (55, 110, 220, 440)
WINDOWS = (7, 14, 28, 0)  # 0 denotes all registered training dates.


def key(window, iterations):
    if window not in WINDOWS or iterations not in ROUNDS:
        raise ValueError("Unregistered sample size or boosting length")
    return f"{window or 'all'}d_{iterations}"


POLICIES = tuple(key(days, n) for days in WINDOWS for n in ROUNDS)
REFERENCE = key(0, 110)
PRIMARY = key(0, 220)
