"""GE tax: 2% per item, floored, capped per item (PLAN.md §5.1, recon/WIKI_FINDINGS.md §2).

All gp values are int. Integer arithmetic throughout, so there is no float drift on prices that
exceed int32 or on the floor at each multiple of 50.
"""

TAX_RATE_PERCENT = 2
TAX_CAP = 5_000_000  # per item


def _check_gp(value: int, name: str) -> None:
    # bool is an int subclass, so without the explicit check True would pass as 1 gp.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int gp, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")


def tax(price: int, exempt: bool = False) -> int:
    _check_gp(price, "price")
    if exempt:
        return 0
    # Prices below 50 floor to 0 here, which is the whole "<50 gp is untaxed" rule.
    return min(price * TAX_RATE_PERCENT // 100, TAX_CAP)


def net_proceeds(price: int, exempt: bool = False) -> int:
    return price - tax(price, exempt)


def break_even_ask(cost: int, exempt: bool = False) -> int:
    """Smallest ask `a` with net_proceeds(a) >= cost."""
    _check_gp(cost, "cost")
    if exempt:
        return cost
    # net(a) = max(a - a*2//100, a - TAX_CAP), so invert each branch and take the cheaper one.
    # The uncapped inverse is only approximate because of the floor, hence the walk below.
    a = min(cost * 100 // (100 - TAX_RATE_PERCENT), cost + TAX_CAP)
    # The walk is valid because net_proceeds is non-decreasing: raising the price by 1 gp raises
    # floor(2a/100) by at most 1 (the rate is below 100%), and the cap only flattens tax further.
    # So {a : net(a) >= cost} is a ray [answer, inf), and stepping finds its start in a few steps.
    while net_proceeds(a) < cost:
        a += 1
    while a > 0 and net_proceeds(a - 1) >= cost:
        a -= 1
    return a


def unit_profit(bid: int, ask: int, exempt: bool = False) -> int:
    _check_gp(bid, "bid")
    return net_proceeds(ask, exempt) - bid


# Below the cap tax(50n) = n and tax(50n - 1) = n - 1, so an ask 1 gp under a multiple of 50 nets
# exactly what the multiple nets. From 50n = TAX_CAP x 50 + 50 on, both pay the capped tax and
# the identity breaks.
ROUND_ASK_MAX = TAX_CAP * 100 // TAX_RATE_PERCENT  # 250,000,000 gp


def off_round_ask(ask: int, exempt: bool = False) -> int:
    """`ask` 1 gp lower when it is a multiple of 50 that nets the same 1 gp lower: a taxed item,
    at least 50 gp and at most ROUND_ASK_MAX. Sellers list on round prices (R19 Q1 (b): a multiple
    of 50 carries about twice the instant-buy volume of 1 gp under it), so the lower ask stands
    ahead of that queue for nothing. Never under break-even when `ask` is not: the net is equal."""
    _check_gp(ask, "ask")
    if exempt or ask < 50 or ask > ROUND_ASK_MAX or ask % 50:
        return ask
    return ask - 1
