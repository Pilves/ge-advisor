"""Use the evening study's UTC clocks, with a stricter deadline for public prices."""

from ml.overnight.menu import SLOTS as SLOTS
from ml.overnight.menu import START as START
from ml.overnight.outcomes import BARS as BARS
from ml.overnight.outcomes import BUY, HORIZON
from ml.overnight.outcomes import TRAIN as TRAIN_CAPTURES
from ml.roundtrip.market import DAY as DAY
from ml.roundtrip.market import STEP

DECIDE = BUY * STEP
FIRST_SALE = BUY + 1
GRACE = 30
SETTLE = HORIZON + GRACE
HISTORY_DAYS = 7
PRIMARY = (100_000_000, 10)

__all__ = ["TRAIN_CAPTURES"]


def visible(starts, receipts, at):
    """A public bar that closes at 04:00 cannot guide the 04:00 price."""
    closed = starts + STEP
    return (receipts >= closed) & (receipts > 0) & (receipts < at + DECIDE)
