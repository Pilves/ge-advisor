"""Find nonnegative upper multipliers and a feasible integer schedule separately."""

import argparse
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import coo_matrix

from ml.checkin_headroom.integer import select
from ml.checkin_headroom.packing import DENOMINATOR, SCALE, formulate
from ml.checkin_headroom.panel import CASES, HORIZON, STARTS, filename, load, stakes
from ml.ranker_refit_build import write_json
from ml.roundtrip.market import digest


def arrays(program):
    m = len(program.rows)
    n = len(program.coeff)
    r = []
    c = []
    v = []
    for i, (row, denom) in enumerate(zip(program.rows, program.weights, strict=True)):
        for j, a in row:
            r.append(i)
            c.append(j)
            v.append(a / denom)
    matrix = coo_matrix((v, (r, c)), shape=(m, n), dtype=np.float64).tocsc()
    rhs = np.divide(program.rhs, program.weights)
    return -np.asarray(program.coeff, dtype=float) / SCALE, matrix, rhs


def schedule(program, positions):
    jobs = [program.offers[i] for i in sorted(positions)]
    return check(jobs, program.capital)


def check(jobs, caps):
    # Independently check integer spending and family restrictions with no tolerances.
    capital = next(iter(caps.values()))
    for t in caps:
        active = [o for o in jobs if o.curve.start <= t < o.end]
        capital += sum(s.qty * s.margin for o in jobs for s in o.sales if s.end == t)
        stock = sum(o.curve.bid * sum(s.qty for s in o.sales if s.end > t) for o in active)
        if (
            len(active) > 8
            or len({o.curve.family for o in active}) != len(active)
            or stock > capital
            or capital > caps[t]
            or any(4 * o.cost > capital for o in active if o.curve.start == t)
        ):
            raise ValueError("Infeasible integer schedule", t)
    return (sum(o.profit for o in jobs), [[o.curve.start, o.curve.item, o.qty] for o in jobs])


def optimize(program):
    objective, mat, rhs = arrays(program)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*", category=OptimizeWarning
        )
        lp = linprog(
            objective, A_ub=mat, b_ub=rhs, bounds=(0, 1), method="highs", options={"threads": 1}
        )
    if not lp.success:
        raise ValueError(lp.message)
    multipliers = [
        max(0, round(-float(a) * SCALE * DENOMINATOR / w))
        for a, w in zip(lp.ineqlin.marginals, program.weights, strict=True)
    ]
    upper = program.certificate(multipliers)
    n = len(program.offers)
    # Restrict the integer search to columns most competitive at the LP prices.
    # This cannot influence the upper certificate. We need only one feasible schedule.
    best = np.argsort(lp.lower.marginals[:n], kind="stable")[:280]
    include = np.union1d(best, np.flatnonzero(lp.x[:n] > 1e-10))
    if n == 0:
        actual, plan = 0, []
    elif np.all(np.abs(lp.x[:n] - np.rint(lp.x[:n])) < 1e-7):
        actual, plan = schedule(program, np.flatnonzero(lp.x[:n] > 0.5))
    else:
        actual, plan = check(select(program, include), program.capital)
    if not 0 <= actual <= upper:
        raise ValueError("Upper certificate fails integer schedule")
    return dict(
        upper=upper,
        planned=actual,
        orders=plan,
        columns=n,
        rows=len(program.rows),
        restricted=len(include),
        multipliers=[[j, v] for j, v in enumerate(multipliers) if v],
    )


def bounds_file(folder, key, capital, at):
    return folder / f"bounds-{key}-{capital}-{at}.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("keys", nargs="+", choices=CASES)
    parser.add_argument("--index", type=int, choices=range(len(STARTS)))
    parser.add_argument("--capital", type=int)
    args = parser.parse_args()
    for key in args.keys:
        panels, _ = load(args.folder, key)
        source = digest(filename(args.folder, key))
        for capital in stakes(key):
            if args.capital is not None and args.capital != capital:
                continue
            for j, at in enumerate(STARTS):
                if args.index is not None and args.index != j:
                    continue
                out = bounds_file(args.folder, key, capital, at)
                if out.exists():
                    continue
                p = formulate(panels, at, at + HORIZON, capital)
                z = optimize(p)
                write_json(out, dict(source=source, key=key, capital=capital, at=at, **z))
                print(
                    key,
                    capital,
                    j,
                    z["columns"],
                    z["rows"],
                    z["upper"],
                    z["planned"],
                    z["upper"] - z["planned"],
                    flush=True,
                )
                del p


if __name__ == "__main__":
    main()
