"""Six-hour diagnostic of bids resting through the hourly regime forecast's target.

The original half-hour trials continue to use their own matching function. This
matcher reuses its queue, available volume, fees, missing-bar and terminal-sale
rules. Passing 30 minutes reproduces the original tickets and measures slot time.
"""

from ge_advisor.engine.tax import net_proceeds


def replay_hourly(
    bid, ask, qty, exempt, history, future, touch, bid_minutes, *, smooth_resale=False
):
    # Checking an embargo or rejecting a missing bar needs no optional dataframe stack.
    from ml.selloff_execution import _queue, _take

    if len(history) != 12 or len(future) not in (24, 48, 72):
        raise ValueError(
            "Expected twelve five-minute history bars and a two-, four- or six-hour exit"
        )
    if bid_minutes not in (30, 180) or bid_minutes >= len(future) * 5:
        raise ValueError("Expected a 30- or 180-minute buy window before exit")
    if min(bid, ask, qty) <= 0 or touch not in (0.5, 1):
        raise ValueError("Expected a positive executable order and a frozen touch setting")

    end_buy = bid_minutes // 5
    sell_start = end_buy + 1
    large_tick = bid < 1000
    resale_large_tick = large_tick and not smooth_resale
    buy_queue, buy_history = _queue(bid, history, True) if large_tick else (0, True)
    sell_queue, sell_history = _queue(ask, history, False) if resale_large_tick else (0, True)
    bought = sold = terminal_units = proceeds = unknown = 0
    first_buy = first_sale = None
    occupied = bid_minutes
    for index, bar in enumerate(future[1:], start=1):
        if index < end_buy and bought < qty:
            side = bar.low if bar else None
            unknown += int(side is None or not buy_history)
            available, buy_queue = _take(bid, side, True, large_tick, touch, buy_queue)
            fill = min(qty - bought, available)
            if fill and not bought:
                first_buy = index * 5
            bought += fill
            if bought == qty:
                sell_start = index + 2
        elif index >= sell_start and bought > sold:
            if index == len(future) - 1:
                side = bar.low if bar else None
                unknown += int(side is None)
                if side:
                    terminal_units = min(bought - sold, int(touch * 0.5 * side.volume))
                    proceeds += terminal_units * net_proceeds(min(ask, int(side.price)), exempt)
                fill = terminal_units
            else:
                side = bar.high if bar else None
                unknown += int(side is None or not sell_history)
                available, sell_queue = _take(
                    ask, side, False, resale_large_tick, touch, sell_queue
                )
                fill = min(bought - sold, available)
                sold += fill
                proceeds += fill * net_proceeds(ask, exempt)
            if fill:
                if first_sale is None:
                    first_sale = index * 5
                occupied = (index + 1) * 5

    inventory = bought - sold - terminal_units
    if inventory:
        occupied = len(future) * 5
    net_ask = net_proceeds(ask, exempt)
    cash = proceeds - bought * bid
    low = -qty * bid if unknown else cash
    high = qty * max(0, net_ask - bid) if unknown else cash + inventory * net_ask
    return {
        "bought": bought,
        "sold_at_ask": sold,
        "liquidated": terminal_units,
        "inventory": inventory,
        "realized_matched_gp": cash + inventory * bid,
        "net_cash_flow_gp": cash,
        "first_buy_minute": first_buy,
        "first_sale_minute": first_sale,
        "uncertain_active_buckets": unknown,
        "strict_pnl_gp": low if low == high else None,
        "pnl_lower_gp": low,
        "pnl_upper_gp": high,
        "occupied_minutes": occupied,
    }
