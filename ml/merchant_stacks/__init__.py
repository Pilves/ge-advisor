"""Fit the repricing ranker on the funded planner's actual size choices."""

POLICIES = ("original", "capped", "exact", "nearest", "all_sizes")
SLOTS = 8
CAPITAL = 100_000_000
LIMIT = 2 * (CAPITAL // SLOTS)
