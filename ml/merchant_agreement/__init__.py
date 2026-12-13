"""Use the full trajectory of the original repricing fit to rank each feasible order."""

from ml.merchant_training import REFERENCE, ROUNDS, key

LENGTHS = tuple(key(0, n) for n in ROUNDS)
PRIMARY = "minimum"
POLICIES = (*LENGTHS, PRIMARY, "mean")

__all__ = ["LENGTHS", "POLICIES", "PRIMARY", "REFERENCE"]
