"""Matrix scoring for the offline, JSON-encoded gradient boosting models."""

import numpy as np


def raw_score(head, x):
    """Evaluate the archived base-plus-trees format on a matrix, in export order."""
    scores = np.full(len(x), head["base"], dtype=float)
    for tree in head["trees"]:
        pending = [(0, np.arange(len(x)))]
        while pending:
            index, rows = pending.pop()
            node = tree[index]
            if len(node) == 1:
                scores[rows] += node[0]
                continue
            feature, threshold, left, right = node
            if not (
                0 <= feature < x.shape[1] and index < left < len(tree) and index < right < len(tree)
            ):
                raise ValueError("Invalid exported split")
            match = x[rows, feature] <= threshold
            if match.any():
                pending.append((left, rows[match]))
            if not match.all():
                pending.append((right, rows[~match]))
    return scores
