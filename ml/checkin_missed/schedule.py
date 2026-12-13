"""Plan changes to an ordinary fortnight without telling the order selector in advance."""

from dataclasses import dataclass

from ml.roundtrip.market import DAY, HOUR

HALF = 12 * HOUR
LUNCH = 4 * HOUR
WINDOWS = 28


@dataclass(frozen=True)
class Calendar:
    kind: str
    offset: int
    changes: tuple
    delay: int = 0

    def times(self, at):
        if at % DAY != 8 * HOUR or any(not 0 < x < WINDOWS for x in self.changes):
            raise ValueError("Bad start or endpoint")
        if self.delay not in (0, LUNCH) or (self.delay and any(k % 2 for k in self.changes)):
            raise ValueError("Catch-up must replace a morning check")
        return tuple(
            at + i * HALF + (self.delay if i in self.changes else 0)
            for i in range(WINDOWS + 1)
            if self.delay or i not in self.changes
        )


def patterns():
    yield Calendar("regular", 0, ())
    for i in range(1, WINDOWS):
        yield Calendar("evening" if i % 2 else "morning", i, (i,))
        if not i % 2:
            yield Calendar("lunch", i, (i,), LUNCH)
            yield Calendar("day", i, (i, i + 1))
        if i + 14 < WINDOWS:
            yield Calendar("weekly_evening" if i % 2 else "weekly_morning", i, (i, i + 14))
            if not i % 2:
                yield Calendar("weekly_lunch", i, (i, i + 14), LUNCH)


def length(t):
    if t % DAY == 12 * HOUR:
        return 8
    if t % DAY in (8 * HOUR, 20 * HOUR):
        return 12
    raise ValueError("Unknown visit")
