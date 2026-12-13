"""Verify exact boards by branch and bound without pruning individual candidates."""


def independent(options, cash, free):
    eligible = [i for i, v in enumerate(options) if 0 < v.cost <= cash]
    if not eligible or not free:
        return ()
    # Encode the exact rational value of each binary float in the same integer unit.
    denominator = max(options[i].score.as_integer_ratio()[1] for i in eligible)
    ratings = {}
    for i in eligible:
        numerator, unit = options[i].score.as_integer_ratio()
        ratings[i] = numerator * denominator // unit
    order = sorted(eligible, key=lambda i: (-ratings[i], options[i].cost, i))
    best = (0, 0, ())
    used = set()
    chosen = []

    def search(first, spent, score):
        nonlocal best
        best = min(best, (-score, spent, tuple(sorted(chosen))))
        slots = free - len(chosen)
        if slots == 0:
            return
        # Bound by the top remaining scores, ignoring their combined cost.
        upper = score
        available = set()
        for n in range(first, len(order)):
            i = order[n]
            row = options[i]
            if row.family in used or row.family in available or spent + row.cost > cash:
                continue
            available.add(row.family)
            upper += ratings[i]
            if len(available) == slots:
                break
        if upper < -best[0]:
            return
        for n in range(first, len(order)):
            i = order[n]
            if score + slots * ratings[i] < -best[0]:
                break
            row = options[i]
            if row.family in used or spent + row.cost > cash:
                continue
            chosen.append(i)
            used.add(row.family)
            search(n + 1, spent + row.cost, score + ratings[i])
            used.remove(row.family)
            chosen.pop()

    search(0, 0, 0)
    return best[2]
