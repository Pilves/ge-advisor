"""Generate dated, read-only paper boards for the standalone results viewer."""

import argparse
import json
import time
from pathlib import Path

from ge_advisor.engine.tax import break_even_ask, unit_profit
from ml import flip_plan
from ml.roundtrip import advise, selection
from ml.roundtrip.__main__ import instant
from ml.roundtrip.market import Market, midnight
from ml.roundtrip.wallet import EXEMPT

CAPITALS = (14_000_000, 100_000_000, 250_000_000)
PICK = (
    "name",
    "item_id",
    "qty",
    "bid",
    "ask",
    "cost",
    "unit_profit",
    "break_even_ask",
    "full_sale_gp",
    "expected_marked_gp",
)
TAG = '<script id="plans" type="application/json">'
TEMPLATE = Path(__file__).resolve().parents[1] / "research/r35/merchant-planner.html"


def compact(board, at, style, gp, count):
    """Only public item terms and the model's estimates belong in an export."""
    picks = board["picks"]
    if (
        not board["paper_only"]
        or board["style"] != style
        or board["policy"] != flip_plan.POLICIES[style]
        or instant(board["at"]) != at
        or max(board["market_receipt"], board["catalogue_receipt"], board["training_cutoff"]) > at
        or board["cash"] != gp
        or board["capital"] != gp
        or board["free_slots"] != count
        or not 1 <= count <= 8
        or len(picks) > count
        or (style == "overnight" and count != 8)
        or sum(p["cost"] for p in picks) != board["committed"]
        or not 0 <= board["committed"] == gp - board["uncommitted"] <= gp
        or len({selection.family(p["item_id"]) for p in picks}) != len(picks)
    ):
        raise ValueError("Check the dated paper wallet before publishing")
    rows = []
    for p in picks:
        exempt = p["item_id"] in EXEMPT
        if (
            not 0 < p["qty"] <= p.get("remaining_limit", p["qty"])
            or p["bid"] * p["qty"] != p["cost"]
            or p["unit_profit"] != unit_profit(p["bid"], p["ask"], exempt)
            or p["break_even_ask"] != break_even_ask(p["bid"], exempt)
            or p["unit_profit"] * p["qty"] != p["full_sale_gp"]
            or p["unit_profit"] <= 0
        ):
            raise ValueError("Invalid terms, tax or stack size in the paper board")
        row = {field: p[field] for field in PICK}
        if style != "overnight":
            row["expected_occupied_minutes"] = p["expected_occupied_minutes"]
        rows.append(row)
    return dict(
        style=style,
        capital=gp,
        free=count,
        at=at,
        receipt=board["market_receipt"],
        committed=board["committed"],
        picks=rows,
    )


def export(source, at, evening_source, evening):
    """Recompute every slot restriction with the same model and available budget."""
    night = evening + flip_plan.START
    if max(at, night) > int(time.time()):
        raise ValueError("Both decisions must be in the past")
    regular = Market(source, as_of=at if source.is_file() else None)
    if evening_source.is_file():
        overnight = flip_plan.overnight.Evening(evening_source, as_of=night)
    else:
        overnight = Market(evening_source)
    boards = []
    for style in flip_plan.POLICIES:
        market, clock = (overnight, night) if style == "overnight" else (regular, at)
        for gp in CAPITALS:
            for count in (8,) if style == "overnight" else range(1, 9):
                budget = advise.Budget(gp, gp, free=count)
                board = flip_plan.plan(market, clock, budget, style)
                boards.append(compact(board, clock, style, gp, count))
            print(style, gp, len(boards), flush=True)
    return boards


def populate(template, boards):
    """Refuse partial snapshots and keep item names out of executable markup."""
    expected = {
        (style, gp, n)
        for style in flip_plan.POLICIES
        for gp in CAPITALS
        for n in range(1, 9)
        if style != "overnight" or n == 8
    }
    if (
        len(boards) != len(expected)
        or {(v["style"], v["capital"], v["free"]) for v in boards} != expected
    ):
        raise ValueError("Expected complete coverage of the four schedules")
    head, rest = template.split(TAG)
    _, tail = rest.split("</script>", 1)
    data = json.dumps(boards, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return head + TAG + data + "</script>" + tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("--at", type=instant, required=True)
    parser.add_argument("--evening-source", type=Path, required=True)
    parser.add_argument("--evening", type=midnight, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix != ".html":
        parser.error("Choose a new HTML path")
    boards = export(args.market, args.at, args.evening_source, args.evening)
    page = populate(TEMPLATE.read_text(), boards)
    with args.out.open("x") as f:
        f.write(page)


if __name__ == "__main__":
    main()
