"""Choose one funded slate from the warm selector's original one-swap neighborhood."""

import math


def choose(hooks, ranker, ranked, params, cash, n, issue):
    """Use the supplied scorer's Context, native planner and ticket constructor at this issue."""
    if cash <= 0 or n < 1:
        raise ValueError("Funded slate selection requires positive cash and a free slot")
    own = hooks.Context(now=issue, bankroll=cash, liquid=cash, slots=n)
    plan = hooks.max_order.plan
    ticket = hooks.account.ticket
    pool, solo = [], {}

    def score(row):
        value = ranker.score(row)
        if value is not None and not math.isfinite(value):
            raise ValueError("Non-finite warm score")
        return max(0.0, value or 0.0)

    # Match the benchmark's one-slot sizing in the actual n-slot context.
    for candidate in hooks.max_order.top_offers(ranked, n + 4):
        (sized,), _ = plan([candidate], params, own, slots=1)
        if sized.qty:
            row = ticket(sized, issue)
            pool.append(candidate)
            solo[candidate.item_id] = row
    solo_scores = {item: score(row) for item, row in solo.items()}
    warm = sorted(range(len(pool)), key=lambda j: -solo_scores[pool[j].item_id])[:n]
    # Preserve the native tick, flow and ranking fields for each candidate across every sizing.
    cache = {(i, t["qty"]): solo_scores[i] for i, t in solo.items()}
    any_enlarged = False
    max_score = 0.0
    plans = 0

    def funded(indices):
        nonlocal any_enlarged, max_score, plans
        plans += 1
        choices = [pool[j] for j in indices]
        planned, _ = plan(choices, params, own, slots=n)
        orders = [ticket(c, issue) for c in planned if c.selected]
        if (
            len(orders) != len(indices)
            or {q["item_id"] for q in orders} != {c.item_id for c in choices}
            or len({tuple(q["family"]) for q in orders}) != len(orders)
            or sum(q["bid"] * q["qty"] for q in orders) > cash
        ):
            raise ValueError("Native plan changed the intended items, families or cash reservation")
        enlarged = False
        scores = []
        for row in orders:
            i, qty = row["item_id"], row["qty"]
            initial = solo[i]
            if not 0 < qty <= row["limit_remaining"] or any(
                initial[k] != row[k]
                for k in (
                    "bid",
                    "ask",
                    "unit_profit",
                    "rank_ep",
                    "e_buy_rank",
                    "e_sell_rank",
                    "touch_rate_buy",
                    "touch_rate_sell",
                    "margin_fraction",
                    "vol_ratio",
                )
            ):
                raise ValueError(
                    "Native plan changed a dated quote input or exceeded its allowance"
                )
            enlarged |= qty > initial["qty"]
            key = i, qty
            if key not in cache:
                cache[key] = score(row)
            scores.append(cache[key])
        any_enlarged |= enlarged
        max_score = max([max_score, *scores])
        return math.fsum(scores), orders, enlarged

    base_score, base_orders, base_enlarged = funded(warm)
    best, orders, enlarged = base_score, base_orders, base_enlarged
    others = [j for j in range(len(pool)) if j not in warm]
    if n > 1 and others:
        for k in range(len(warm)):
            for j in others:
                changed = warm.copy()
                changed[k] = j
                value, planned, larger = funded(changed)
                # Original slate comes first, then original-slate and native pool order.
                if value > best:
                    best, orders, enlarged = value, planned, larger
    original_ids = [q["item_id"] for q in base_orders]
    chosen_ids = [q["item_id"] for q in orders]
    changed = set(original_ids) != set(chosen_ids)
    if changed != (best > base_score) or (changed and (n == 1 or not any_enlarged)):
        raise ValueError("A swap changed the benchmark without a funded score improvement")
    evidence = {
        "ts": issue,
        "cash_gp": cash,
        "free_slots": n,
        "pool_size": len(pool),
        "evaluated_plans": plans,
        "base_ids": original_ids,
        "chosen_ids": chosen_ids,
        "base_score": base_score,
        "chosen_score": best,
        "enlarged_baseline": base_enlarged,
        "enlarged_selected": enlarged,
        "any_plan_enlarged": any_enlarged,
        "no_positive_solo": not any(solo_scores.values()),
        "no_positive_post": max_score == 0,
        "changed_items": changed,
    }
    return orders, evidence
