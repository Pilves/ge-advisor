"""Non-fitted Grand Exchange rankings and the separate comparisons with learned scores."""

RULES = ("same_sizes", "flow", "all_paths", "repeat")
POLICIES = ("native", "frequency", *RULES, "public", "repriced", "filtered")
CAPITAL = 100_000_000
SLOTS = 8
