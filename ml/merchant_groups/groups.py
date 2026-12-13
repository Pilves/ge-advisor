"""Five independent switches for the additional columns in the repricing study."""

from math import comb
from numbers import Integral

import numpy as np

from ml.merchant import memory, signals
from ml.resale import model
from ml.roundtrip import features

GROUPS = {
    "direction": signals.CHART[1:10],
    "exit_support": signals.CHART[:1] + signals.CHART[10:23],
    "calendar": signals.CHART[23:],
    "stack": signals.SIZE,
    "history": memory.FIELDS,
}
COUNT = 1 << len(GROUPS)
ALL = COUNT - 1
MASKS = range(COUNT)


def included(mask):
    if not isinstance(mask, Integral) or mask not in MASKS:
        raise ValueError("Invalid feature subset")
    return [name for i, name in enumerate(GROUPS) if mask & (1 << i)]


def fields(mask):
    keep = set(features.FIELDS)
    for name in included(mask):
        keep.update(GROUPS[name])
    # Original column order also determines how tied splits are resolved.
    return tuple(k for k in model.FIELDS if k in keep)


def key(mask):
    included(mask)
    return f"set_{mask:02}"


def contributions(matrix):
    """Exact mean effect over the 120 possible orders of adding the groups."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim < 1 or len(matrix) != COUNT or not np.isfinite(matrix).all():
        raise ValueError("One finite value per subset and observation is required")
    result = {}
    n = len(GROUPS)
    for i, name in enumerate(GROUPS):
        bit = 1 << i
        result[name] = sum(
            (matrix[mask | bit] - matrix[mask]) / (n * comb(n - 1, mask.bit_count()))
            for mask in MASKS
            if not (mask & bit)
        )
    np.testing.assert_allclose(sum(result.values()), matrix[ALL] - matrix[0], atol=1e-6, rtol=1e-12)
    return result


def choose(daily_gp):
    """Select using six earlier days only, before seeing the later grade."""
    table = np.asarray(daily_gp)
    if table.shape != (COUNT, 6) or table.dtype.kind != "i":
        raise ValueError("Expected one signed integer GP value per earlier day and subset")
    diff = table - table[ALL]
    total = diff.sum(axis=1)
    adjusted = total - np.maximum(0, diff.max(axis=1))
    return max(MASKS, key=lambda m: (adjusted[m], total[m], -m.bit_count(), -m))
