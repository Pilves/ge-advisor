"""Verify partial allowances, blocked slots and the score assigned to extensions."""

from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("ge_advisor.engine.visit_sizes")

from ge_advisor.engine import checkins, visit_rank
from ml.checkin_allocation.funding import POLICIES, extra_score, fund


def market(*, supply=500, limit=10):
    rows = (checkins.Passage(2, 3, supply, 500, 0),) * 14
    return checkins.Market(1, -1, limit, False, 2, 3, "quartile", 1, 1, limit, rows, (0.0,) * 16)


def board(available=10, *, limited=False):
    offer = market()
    tickets = []
    for qty in (10, 5):
        x = checkins.Ticket(1, -1, 2, 3, qty, "quartile", 0, 0.0, 0.0, 0, 0, ())
        tickets.append(visit_rank.Choice(x, float(qty), None))
    return SimpleNamespace(
        tables={240: tickets},
        listings={1: offer},
        limits={} if limited else {1: available},
        seconds=12 * 3600,
    )


@pytest.mark.parametrize("policy", POLICIES)
def test_funding_never_grants_a_reset_after_partial_allowance_or_on_a_blocked_family(policy):
    def qty(data, *, cash=240, free=1, blocked=()):
        bids, _ = fund(data, 240, cash, free, set(blocked), policy)
        return [o.qty for o in bids]

    assert qty(board()) == [30]
    assert qty(board(), cash=27) == [13]
    assert qty(board(available=8)) == [5]
    assert qty(board(available=4)) == []
    assert qty(board(limited=True)) == []
    assert qty(board(), free=0) == []
    assert qty(board(), blocked=(-1,)) == []
    assert qty(board(), cash=0) == []


def test_extra_value_cannot_exceed_available_historical_units():
    assert extra_score(market(supply=0), 30, 8.0) == 8.0
    assert extra_score(market(supply=106), 30, 8.0) == 8.0
    assert extra_score(market(supply=150), 30, 8.0) == 12.0
    assert extra_score(market(supply=500), 30, 8.0) == 24.0
    with pytest.raises(ValueError):
        extra_score(market(), 31, 8.0)
