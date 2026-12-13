"""Rebuild choices and the two extension passes independently on the logged wallet."""

from math import fsum

from ml.checkin_allocation.packing import Option
from ml.checkin_allocation.proof import independent
from ml.checkin_cycle.audit import require


def verify(board, menu, tick, policy, gate, trace):
    funds, capital, free = tick["cash"], tick["capital"], tick["free"]
    blocked = {o[0] for o in tick["orders"] if o[6] is not None}
    tickets = board.tables[capital]
    candidates = []
    details = []
    regular = []
    committed = 0
    families = set()
    for row in tickets:
        ticket = row.ticket
        i, n, b = ticket.item_id, ticket.qty, ticket.bid
        family, limit, bid, ask, cap, depth = menu[i]
        if family in blocked or (gate and b < 50) or n * b > funds:
            continue
        require(
            (b, ticket.family, ticket.ask) == (bid, family, ask)
            and n in {min(cap, capital // (d * b)) for d in (4, 8, 32)}
            and 0 < n <= cap <= limit,
            "Missing or ineligible base ticket",
        )
        maximum = min(3 * limit, capital // (4 * b), depth // 10) if n == limit else n
        require(n <= maximum, "Bad capacity")
        if len(regular) < free and family not in families and committed + n * b <= funds:
            regular.append(len(details))
            committed += n * b
            families.add(family)
        details.append((i, b, n, maximum))
        candidates.append(Option(family, b * n, row.score))
        if policy != "resets" or maximum == n:
            continue
        historical = board.listings[i].passages

        def filled(size, prior=historical):
            return sum(min(size, p.demand // 10, p.supply // 10) for p in prior)

        first = filled(limit)
        for size in ([2 * limit] if 2 * limit < maximum else []) + [maximum]:
            score = row.score * (filled(size) / first) if first else row.score
            details.append((i, b, size, maximum))
            candidates.append(Option(family, b * size, score))

    def expand(chosen):
        extra = funds - sum(candidates[k].cost for k in chosen)
        amounts = {}
        for k in chosen:
            item, price, qty, ceiling = details[k]
            addition = min(extra // price, ceiling - qty)
            amounts[item] = qty + addition
            extra -= addition * price
        require(extra >= 0 and len(amounts) == len(chosen), "Unfunded or duplicated item")
        return amounts, funds - extra

    before, initial = expand(regular)
    if policy == "resets":
        for j, k in enumerate(regular):
            while k + 1 < len(details):
                item, price, qty, maximum = details[k]
                other, _, size, _ = details[k + 1]
                if maximum == qty or item != other or size > before[item]:
                    break
                k += 1
                if candidates[k].score > candidates[regular[j]].score:
                    regular[j] = k
    ids = tuple(regular) if policy == "greedy" else independent(candidates, funds, free)
    after, paid = expand(ids)
    observed = [(o[1], o[4]) for o in tick["orders"] if o[6] is None]
    require(list(after.items()) == observed, "Different optimized offers")
    check = dict(
        revised=tuple(regular) != ids,
        different=before != after,
        items=before.keys() != after.keys(),
        resized=any(before[i] != after[i] for i in before.keys() & after.keys()),
        paid=paid,
        greedy=initial,
        score=fsum(candidates[k].score for k in ids),
        available=fsum(candidates[k].score for k in regular),
    )
    require(check == trace, "Funding trace or rating")
