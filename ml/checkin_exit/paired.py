"""Counterfactual single sale windows on the original holdings only. Never fund an order."""

from ge_advisor.engine.tax import net_proceeds
from ml.checkin_exit import book
from ml.roundtrip.wallet import EXEMPT


def score_position(qty, bid, item, ask, available, mark):
    sold = min(qty, available) if ask else 0
    revenue = sold * net_proceeds(ask, item in EXEMPT)
    realized = revenue - sold * bid
    markdown = (qty - sold) * max(0, bid - mark)
    return dict(ask=ask, sold=sold, gp=realized - markdown, realized=realized, markdown=markdown)


def observe(holdings, choices, trades, t, end, rate):
    for stock in holdings.values():
        o = stock.order
        item = o.item_id
        choice = choices[item]
        mark = trades.tape.mark(end, item)
        grades = {}
        for price in choice.ladder:
            sold = trades.sell(t, end, item, price, rate) if price else 0
            grades[price] = score_position(stock.units, o.bid, item, price, sold, mark)
        oracle = max(grades.values(), key=lambda row: row["gp"])
        if any(grades[p]["gp"] > oracle["gp"] for p in choice.quotes.values()):
            raise ValueError("A quote exceeded the hindsight ceiling")
        yield dict(
            at=t,
            end=end,
            item=item,
            age=stock.age,
            units=stock.units,
            bid=o.bid,
            previous=stock.listed,
            mark=mark,
            last=choice.last,
            fallback=choice.fallback,
            quotes={**choice.quotes, "oracle": oracle["ask"]},
            grades=list(grades.values()),
        )


def summary(positions):
    output = {}
    for name in (*book.PROFILES, "oracle"):
        lots = units = sold = cost = sold_cost = gp = realized = markdown = switches = 0
        for x in positions:
            price = x["quotes"][name]
            outcome = next(v for v in x["grades"] if v["ask"] == price)
            switches += int(price != x["quotes"][book.BASE])
            lots += 1
            cost += x["units"] * x["bid"]
            units += x["units"]
            sold += outcome["sold"]
            sold_cost += outcome["sold"] * x["bid"]
            gp += outcome["gp"]
            realized += outcome["realized"]
            markdown += outcome["markdown"]
        if gp != realized - markdown or cost < sold_cost:
            raise ValueError("Isolated sale accounting error")
        output[name] = dict(
            listings=lots,
            switches=switches,
            gp=gp,
            realized=realized,
            markdown=markdown,
            units=units,
            sold=sold,
            cost=cost,
            sold_cost=sold_cost,
            left=cost - sold_cost,
        )
    return output
