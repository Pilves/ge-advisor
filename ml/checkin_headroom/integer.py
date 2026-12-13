"""A feasible schedule allowing partial quantities in the final sale interval."""

import warnings
from collections import defaultdict
from dataclasses import replace

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from ml.checkin_headroom.curves import GAP


def select(program, include):
    # A binary choice reserves the whole slot until a chosen sale date.
    # An optional integer column varies the size sold on that last date.
    jobs = [program.offers[i] for i in include]
    count = len(jobs)
    objective = [0] * count
    maxima = [1] * count
    slots = defaultdict(list)
    families = defaultdict(list)
    cash = defaultdict(list)
    income = defaultdict(list)
    flexible = {}
    row = []
    col = []
    values = []
    rhs = []

    def add(entries, b):
        for j, a in entries:
            if a:
                row.append(len(rhs))
                col.append(j)
                values.append(a)
        rhs.append(b)

    at = {}
    for t, cap in program.capital.items():
        at[t] = len(maxima)
        maxima.append(cap)
        objective.append(0)
        cash[t].append((at[t], -1))
        income[t].append((at[t], 1))
        if t - GAP in at:
            income[t].append((at[t - GAP], -1))

    for j, o in enumerate(jobs):
        c = o.curve
        last = o.sales[-1]
        k = None
        if last.qty > 1:
            k = flexible[j] = len(maxima)
            objective.append(-last.margin)
            maxima.append(last.qty)
            add([(k, 1), (j, -last.qty)], 0)
            add([(j, 1), (k, -1)], 0)
        left = o.qty - (last.qty if k is not None else 0)
        exposure = [(at[c.start], -1), (j, c.bid * left * 4)]
        if k is not None:
            exposure.append((k, c.bid * 4))
        add(exposure, 0)
        posted = c.start
        for sale in o.sales:
            if k is not None and sale.end == last.end:
                income[sale.end].append((k, -last.margin))
            else:
                gain = sale.qty * sale.margin
                objective[j] -= gain
                income[sale.end].append((j, -gain))
            for t in range(posted, sale.end, GAP):
                slots[t].append((j, 1))
                families[t, c.family].append((j, 1))
                cash[t].append((j, c.bid * left))
                if k is not None:
                    cash[t].append((k, c.bid))
            posted = sale.end
            left -= sale.qty
    for t, cap in program.capital.items():
        add(slots[t], 8)
        add(income[t], cap if t - GAP not in at else 0)
        add(cash[t], 0)
    for group in families.values():
        if len(group) > 1:
            add(group, 1)

    m = coo_matrix((values, (row, col)), shape=(len(rhs), len(objective)), dtype=float).tocsc()
    integers = np.ones(len(objective))
    integers[list(at.values())] = 0
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*", category=RuntimeWarning
        )
        solved = milp(
            objective,
            integrality=integers,
            bounds=Bounds(0, maxima),
            constraints=LinearConstraint(m, -np.inf, rhs),
            options={"threads": 1, "mip_rel_gap": 0.0005, "node_limit": 300},
        )
    if solved.x is None:
        raise ValueError(solved.message)
    chosen = []
    for j, o in enumerate(jobs):
        if solved.x[j] < 0.5:
            continue
        if j in flexible:
            last = o.sales[-1]
            qty = round(float(solved.x[flexible[j]]))
            if not 1 <= qty <= last.qty:
                raise ValueError("Invalid partial sale")
            removed = last.qty - qty
            o = replace(
                o,
                sales=(*o.sales[:-1], replace(last, qty=qty)),
                qty=o.qty - removed,
                profit=o.profit - removed * last.margin,
            )
        chosen.append(o)
    return chosen
