"""Generate src/ge_advisor/data/item_families.json: items that are cheap conversions of each other.

    python3 -I scripts/build_item_families.py <db copy> [out.json]

Stdlib only; reads the `items` table of a database copy read-only and never calls the API. The
output is reviewed and committed like buy_limit_groups.json; rerun it only to pick up new ids.

Families are found by name pattern and limited to the ones R10 tested (research r10 §8): potion
dose families with every (1)-(4) variant, and herbs with their grimy and unfinished forms. `pairs`
are the exact pairs R10's relative-value test used (dose (n) against (4) where both legs were
liquid, grimy against clean, clean against unfinished), oriented (leg, partner). Members without a
pair (illiquid doses, Marrentill potion (unf)) are listed so a family is complete, but carry no
tag. Huasca is left out: R10 did not test it.

Conversions: decanting is free and works both ways (Bob Barter at the Grand Exchange), so dose
variants are one stock counted in doses. Cleaning a grimy herb is free but one-way and needs the
herb's Herblore level; making an unfinished potion takes a vial of water and is one-way.
"""

import json
import re
import sqlite3
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "src/ge_advisor/data/item_families.json"

# R10 s10/s13b: dose -> the doses tested against (4) (both legs in the liquid universe >= 30% of
# hours). Every family's (1)-(4) variants are still listed.
DOSE_PAIRS = {
    "Prayer potion": (3, 2, 1),
    "Super attack": (3,),
    "Super strength": (3,),
    "Super defence": (3,),
    "Ranging potion": (3,),
    "Antifire potion": (3,),
    "Super energy": (3,),
    "Super restore": (3,),
    "Antidote++": (3,),
    "Saradomin brew": (3,),
    "Stamina potion": (3, 1),
    "Super combat potion": (3, 2, 1),
    "Anti-venom+": (3, 1),
    "Extended super antifire": (3,),
    "Bastion potion": (3,),
    "Divine super combat potion": (3, 2, 1),
    "Divine ranging potion": (3, 1),
    "Extended anti-venom+": (3, 1),
    "Prayer regeneration potion": (1,),
}
HERBS = (
    "Guam leaf",
    "Marrentill",
    "Tarromin",
    "Harralander",
    "Ranarr weed",
    "Toadflax",
    "Irit leaf",
    "Avantoe",
    "Kwuarm",
    "Snapdragon",
    "Cadantine",
    "Lantadyme",
    "Dwarf weed",
    "Torstol",
)
UNF_UNTESTED = {"Marrentill"}  # R10 left Marrentill's unfinished potion out of the test
DECANT = {
    "from": "any dose",
    "to": "any dose",
    "free": True,
    "reversible": True,
    "how": "decanting (Bob Barter at the Grand Exchange)",
}
CLEAN = {
    "from": "grimy",
    "to": "clean",
    "free": True,
    "reversible": False,
    "how": "cleaning; needs the herb's Herblore level",
}
UNF = {
    "from": "clean",
    "to": "unf",
    "free": False,
    "reversible": False,
    "how": "adding a vial of water",
}


def unf_name(herb: str) -> str:
    """Ranarr weed -> Ranarr potion (unf); Dwarf weed -> Dwarf weed potion (unf)."""
    stem = herb if herb == "Dwarf weed" else re.sub(r" (leaf|weed)$", "", herb)
    return f"{stem} potion (unf)"


def dump(families: list[dict]) -> str:
    """JSON with one line per item and conversion, so a review diff reads item by item."""

    def line(value: object) -> str:
        return json.dumps(value, ensure_ascii=False)

    blocks = []
    for f in families:
        rows = [f'    "name": {line(f["name"])},', f'    "kind": {line(f["kind"])},']
        for key in ("conversions", "items"):
            inner = ",\n".join(f"      {line(x)}" for x in f[key])
            rows.append(f'    "{key}": [\n{inner}\n    ],')
        rows.append(f'    "pairs": {line(f["pairs"])}')
        blocks.append("  {\n" + "\n".join(rows) + "\n  }")
    return "[\n" + ",\n".join(blocks) + "\n]\n"


def main() -> None:
    db = sys.argv[1]
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    ids: dict[str, list[int]] = {}
    for item_id, name in conn.execute("SELECT item_id, name FROM items ORDER BY item_id"):
        ids.setdefault(name, []).append(item_id)

    def one(name: str) -> int:
        found = ids.get(name, [])
        if len(found) != 1:
            raise SystemExit(f"{name!r}: {len(found)} items with this exact name")
        return found[0]

    families = []
    for family, tested in DOSE_PAIRS.items():
        variants = {
            int(m[1]): one(name)
            for name in ids
            if (m := re.fullmatch(re.escape(family) + r"\((\d)\)", name))
        }
        if sorted(variants) != [1, 2, 3, 4]:
            raise SystemExit(f"{family}: doses {sorted(variants)}, expected 1-4")
        families.append(
            {
                "name": family,
                "kind": "dose",
                "conversions": [DECANT],
                "items": [
                    {"id": variants[d], "name": f"{family}({d})", "variant": f"({d})", "doses": d}
                    for d in (4, 3, 2, 1)
                ],
                "pairs": [[variants[d], variants[4]] for d in tested],
            }
        )
    for herb in HERBS:
        grimy, clean, unf = one(f"Grimy {herb.lower()}"), one(herb), one(unf_name(herb))
        pairs = [[grimy, clean]] + ([] if herb in UNF_UNTESTED else [[clean, unf]])
        families.append(
            {
                "name": herb,
                "kind": "herb",
                "conversions": [CLEAN, UNF],
                "items": [
                    {"id": grimy, "name": f"Grimy {herb.lower()}", "variant": "grimy"},
                    {"id": clean, "name": herb, "variant": "clean"},
                    {"id": unf, "name": unf_name(herb), "variant": "unf"},
                ],
                "pairs": pairs,
            }
        )
    out.write_text(dump(families), encoding="utf-8")
    n_items = sum(len(f["items"]) for f in families)
    n_pairs = sum(len(f["pairs"]) for f in families)
    print(f"{len(families)} families, {n_items} items, {n_pairs} pairs -> {out}")


if __name__ == "__main__":
    main()
