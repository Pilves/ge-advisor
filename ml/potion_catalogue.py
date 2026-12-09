"""Classify the finished potion variants present in a market catalogue."""

import re
from collections import defaultdict


def finished_potion_ids(names):
    families = defaultdict(dict)
    for item, name in names.items():
        match = re.fullmatch(r"(.+?)\s*\((\d+)\)", name)
        if match:
            families[match[1]][int(match[2])] = item
    excludes = {"Olive oil", "Sacred oil", "Guthix rest", "Haemostatic dressing"}
    ids = {
        i
        for base, doses in families.items()
        if set(doses) == {1, 2, 3, 4} and base not in excludes
        for i in doses.values()
    }
    ids.update(i for i, name in names.items() if name == "Blighted super restore(4)")
    return ids
