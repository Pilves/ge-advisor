"""The status strip's empty-slot line (R18 §9 C): GE slots left empty while logged in with coins on
hand, from the GE Bridge event log the app already stores. Pure: events and `now` come in."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

# R18 s05: of the owner's 101 empty-slot gaps with 3M+ on hand while logged in, the median lasted
# 2 min (p75 4 min) and only 5 reached 10 min, so a slot empty this long is a pause, not a slot
# about to be refilled. Those 5 held 6.6 slot-hours over two days.
EMPTY_SLOT_S = 600


@dataclass(frozen=True)
class IdleLine:
    slots: int  # empty slots counted (at most the slots Buy now plans for)
    empty_s: int  # how long the most recently emptied of them has been empty while logged in
    cash: int  # carried coins


def empty_for(
    events: Iterable[tuple[int, str, int | None]], empty: Iterable[int], now: int
) -> dict[int, int]:
    """Seconds each slot in `empty` (empty in a fresh snapshot) has been empty while logged in,
    from the event log's (t seconds, type, slot) rows in order. A slot is empty from its offer's
    'cleared' event, or from a plugin 'start' that listed no offer in it (a 'baseline'); time
    before the latest login does not count. A slot whose emptying the log does not show (the log
    lags the snapshot) is left out. A 'start' counts as a login: its baselines are read from a
    logged-in client, and a plugin restart mid-session logs no login."""
    since: dict[int, int | None] = {}
    login = None
    for t, kind, slot in events:
        if kind == "start":
            since, login = dict.fromkeys(range(8), t), t
        elif kind in ("baseline", "placed") and slot is not None:
            since[slot] = None
        elif kind == "cleared" and slot is not None:
            since[slot] = t
        elif kind == "login":
            login = t
        elif kind == "logout":
            login = None
    out = {}
    for slot in empty:
        t = since.get(slot)
        if t is not None and login is not None and t <= now:
            out[slot] = now - max(t, login)
    return out


def idle_line(
    empty: Mapping[int, int], buy_slots: int, cash: int, cheapest: int | None
) -> IdleLine | None:
    """The line, or None: slots empty EMPTY_SLOT_S or more, no more of them than Buy now plans
    for (slots kept for listing held stock are explained by those rows), and the carried coins
    cover the cheapest Buy now pick (`cheapest`: its bid x quantity; None without a pick)."""
    long = sorted((s for s in empty.values() if s >= EMPTY_SLOT_S), reverse=True)[
        : max(0, buy_slots)
    ]
    if not long or cheapest is None or cash < cheapest:
        return None
    return IdleLine(len(long), long[-1], cash)
