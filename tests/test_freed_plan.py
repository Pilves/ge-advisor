"""Buy now counts the bids the slot board calls to cancel: their unspent gp joins the carried coins
and, when they bought nothing, their slot is free. The plan never uses more gp or slots than that
(across a grid of GE Bridge states, as test_end_of_session does for Done for today)."""

from test_end_of_session import NOW, A, B, save  # noqa: F401 (setup: a fixture)

from ge_advisor.engine import end_of_session
from ge_advisor.engine.verdict import Call

# --- the pure rule ----------------------------------------------------------------------------


def test_the_plan_takes_carried_coins_plus_what_each_cancel_returns_and_its_empty_slot():
    money = end_of_session.session_budget(7_400_000, 1, [(A, 5_000_000, 0)])
    assert money == end_of_session.SessionBudget(7_400_000, 5_000_000, 1, 12_400_000, 2)
    # A bid that bought 100 for 200K returns the rest; its slot goes to listing what it bought.
    part = end_of_session.session_budget(0, 0, [(A, 1_800_000, 100)])
    assert (part.freed, part.amount, part.slots, part.bids) == (1_800_000, 1_800_000, 0, 1)
    # Nothing to cancel: exactly the coins and the empty slots.
    assert end_of_session.session_budget(352_000, 3, []) == end_of_session.SessionBudget(
        352_000, 0, 0, 352_000, 3
    )
    # Never negative.
    odd = end_of_session.session_budget(-5, -1, [(A, -10_000, 0)])
    assert (odd.amount, odd.slots) == (0, 1)


# --- the cockpit, across bridge states ----------------------------------------------------------

DEAD = Call("dead", "cancel", reasons=("No fill in 20 min.",))
NO_MARGIN = Call("no_margin", "cancel", 2_011, 900, -5, reasons=("cancel rather than chase",))
WINDOW_OVER = Call("window_over", "cancel", reasons=("This overnight pick's buy window ended.",))
LIFE_OVER = Call(
    "life_over", "cancel", collect_gp=5_000_000, idle_s=600, reasons=("Placed 10 min ago.",)
)
TEST_HOLD = Call("hold", note="the placement test has 9 min left")
RAISE = Call("behind", "reprice", 5_001, 1_000, 40)

# name: (slots {i: (state, item, price, qty, filled, spent)}, carried, calls by bid price)
GRID = {
    "one dead bid, little cash": (
        {0: ("BUYING", A, 5_000, 1_000, 0, 0)}, 352_000, {5_000: DEAD},
    ),
    "a part-filled no-margin bid and a sell": (
        {0: ("BUYING", A, 2_000, 1_000, 100, 200_000), 1: ("SELLING", B, 900, 1_000, 0, 0)},
        1_000_000, {2_000: NO_MARGIN},
    ),
    "every slot taken, one dead": (
        {i: ("BUYING", A + i, 1_000 + i, 1_000, 0, 0) for i in range(8)}, 50_000,
        {1_003: DEAD},
    ),
    "overnight picks whose window is over": (
        {i: ("BUYING", A + i, 3_000 + i, 2_000, 10 if i == 0 else 0, 30_000 if i == 0 else 0)
         for i in range(8)}, 352_000, {3_000 + i: WINDOW_OVER for i in range(8)},
    ),
    "a timed-out bid and a sell": (
        {0: ("BUYING", A, 5_000, 1_000, 0, 0), 1: ("SELLING", B, 900, 1_000, 0, 0)}, 352_000,
        {5_000: LIFE_OVER},
    ),
    "a test bid held and a raise": (
        {0: ("BUYING", A, 4_000, 500, 0, 0), 1: ("BUYING", B, 5_000, 1_000, 0, 0)}, 2_000_000,
        {4_000: TEST_HOLD, 5_000: RAISE},
    ),
    "healthy buys": (
        {0: ("BUYING", A, 4_000, 500, 50, 200_000), 1: ("BUYING", B, 6_000, 300, 0, 0)},
        9_000_000, {},
    ),
}  # fmt: skip
