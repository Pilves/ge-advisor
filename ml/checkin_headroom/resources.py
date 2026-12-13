"""Upper limit on working capital by a given visit using only occupied slots."""

from heapq import nlargest


def bound(pairs, count, slots):
    """Price a slot at each interval by solving a small interval packing problem.

    Only the largest 'slots' payouts on each identical interval can fit.
    Use augmenting paths for candidate prices. Regardless of their optimality
    the returned bound charges all slots and every positive residual exactly.
    """
    if count < 0 or slots < 1:
        raise ValueError("Check number of visits and slots")
    groups = {
        (s, e): nlargest(slots, gains) for (s, e), gains in pairs.items() if e <= count and gains
    }
    if not groups:
        return 0
    for i in range(count):
        groups[i, i + 1] = [0] * (slots + 1)
    used = {k: 0 for k in groups}
    total = 0
    for _ in range(slots):
        graph = []
        for (s, e), values in groups.items():
            n = used[s, e]
            if n < len(values):
                graph.append((s, e, values[n]))
            if n:
                graph.append((e, s, -values[n - 1]))
        # Idle arcs connect all dates. A source at every date also reaches
        # exactly the nodes reachable from date zero at zero initial cost.
        dist = [0] * (count + 1)
        prev = [None] * (count + 1)
        for _pass in range(count + 1):
            changed = False
            for s, e, w in graph:
                if dist[s] + w > dist[e]:
                    dist[e] = dist[s] + w
                    prev[e] = s
                    changed = True
            if not changed:
                break
        else:
            raise ValueError("Positive cycle in time allocation")
        total += dist[-1]
        e = count
        for _hop in range(count + 1):
            if not e:
                break
            s = prev[e]
            if s is None:
                s = e - 1
            if s < e:
                used[s, e] += 1
            else:
                used[e, s] -= 1
            e = s
        else:
            raise ValueError("Invalid augmenting path")

    if dist[0] or dist != sorted(dist):
        raise ValueError("Negative slot prices")
    # dist[e]-dist[s] is the cumulative slot price of a position [s,e).
    certificate = slots * dist[-1] + sum(
        max(0, v + dist[s] - dist[e]) for (s, e), group in groups.items() for v in group
    )
    if certificate != total:
        raise ValueError("Slot prices did not certify the relaxation")
    return certificate
