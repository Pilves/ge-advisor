"""A single purchase from available GP. All calculations use whole coins."""

POLICIES = ("due", "earned", "cushion", "last_four")
CHECKS = (3, 7, 10)
HALF_DAYS = 28


def payment(policy, visit, paid, cash, gains, price):
    """Return the debit now, without knowing the future price or final wallet."""
    if (
        policy not in POLICIES
        or any(type(v) is not int for v in (visit, paid, cash, gains, price))
        or not 0 <= visit <= HALF_DAYS
        or min(paid, cash) < 0
        or price < 1
    ):
        raise ValueError("Check visit, policy, balance and price")
    if paid or min(cash, gains) < price:
        return 0
    if visit == HALF_DAYS:
        return price
    if policy == "due" or policy == "last_four" and visit < 20:
        return 0
    if policy == "cushion" and 100 * gains < 105 * price:
        return 0
    return price


def progress(days, gains, realized, price):
    """Measure whole-day earnings against today's quote at a known return time."""
    if (
        days not in CHECKS
        or any(type(v) is not int for v in (days, gains, realized, price))
        or price < 1
        or gains > realized
    ):
        raise ValueError("Check day, valuation and price")
    return {
        "marked": 14 * gains >= days * price,
        "buffer": 1400 * gains >= 105 * days * price,
        "realized": 14 * realized >= days * price,
    }


def check_fill(at, trial):
    if trial["at"] is None or trial["at"] > at:
        return None
    if (
        trial["count"] != 10
        or not 0 <= trial["sold"] <= trial["requested"]
        or trial["requested"] < 1
    ):
        raise ValueError("Incomplete trial")
    return 5 * trial["sold"] >= trial["requested"]


def remaining(initial, cash, marked, paid):
    """A spent bond has no sale value in the flipping wallet."""
    if min(cash, marked, paid) < 0 or initial <= 0:
        raise ValueError("Check starting capital, stock and cash")
    kept = cash + marked - initial
    return dict(remaining=kept, sustainable=bool(paid and kept >= 0))
