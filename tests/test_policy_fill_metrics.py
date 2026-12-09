"""Small counterexamples for the R35 offline score and uncertainty calculations."""

import itertools
import json
import math
import random
import unittest

from ml.policy_fill.metrics import (
    PaceRates,
    adjust,
    brier_bounds,
    fit_offset,
    fit_pace,
    metrics,
    paired_intervals,
)


class MetricsTests(unittest.TestCase):
    def test_raw_probabilities_ties_and_single_class(self):
        y = [0, 1, 0, 1]
        p = [0.2, 0.4, 0.4, 0.9]
        out = metrics(y, p)
        self.assertEqual(out["auc"], 0.875)
        self.assertAlmostEqual(out["brier"], (0.04 + 0.36 + 0.16 + 0.01) / 4)
        self.assertAlmostEqual(out["log_loss"], -math.log(0.8 * 0.4 * 0.6 * 0.9) / 4)
        self.assertEqual(metrics(y, [0.5] * 4)["auc"], 0.5)
        self.assertIsNone(metrics([1, 1], [0.2, 0.4])["auc"])
        self.assertEqual(metrics([0, 1], [0, 1])["brier"], 0)
        self.assertAlmostEqual(metrics([0, 1], [1, 0])["log_loss"], -math.log(1e-6))
        self.assertTrue(all(v is None for v in metrics([], []).values()))
        with self.assertRaises(ValueError):
            metrics([0], [math.nan])
        with self.assertRaises(ValueError):
            metrics([1], [])

    def test_intercept_only_penalized_fit_and_holdout_rank(self):
        y, p = [1, 1, 1, 0], [0.15, 0.25, 0.4, 0.3]
        b = fit_offset(y, p)
        self.assertGreater(b, 0)
        self.assertAlmostEqual(sum(adjust(x, b) for x in p) + b, sum(y))
        future = [0.7, 0.2, 0.2, 0.95]
        self.assertEqual(
            metrics(y, future)["auc"], metrics(y, [adjust(v, b) for v in future])["auc"]
        )
        self.assertLess(fit_offset([0] * 10, [0.5] * 10), 0)
        self.assertGreater(fit_offset([1] * 10, [0.5] * 10), 0)
        self.assertEqual(fit_offset([], []), 0)
        self.assertTrue(math.isfinite(fit_offset([0, 1], [1.0, 0.0])))
        self.assertEqual(adjust(0.5, -1000), 0)
        self.assertEqual(adjust(0.5, 1000), 1)

    def test_training_pace_cuts_sparse_and_missing_cells_and_round_trip(self):
        # The three equally populated cells meet the minimum. Two missing paces are pooled.
        y = [0] * 20 + [1] * 20 + [0, 1] * 10 + [1, 1]
        fn = fit_pace(y, [*range(60), None, math.inf])
        self.assertAlmostEqual(fn(0), 1 / 22)
        self.assertAlmostEqual(fn(30), 21 / 22)
        self.assertAlmostEqual(fn(90), 0.5)
        self.assertAlmostEqual(fn(fn.cuts[0]), 21 / 22)
        self.assertAlmostEqual(fn(None), 33 / 64)
        self.assertEqual(fn(math.nan), fn(math.inf))
        self.assertEqual(PaceRates.from_dict(json.loads(json.dumps(fn.as_dict()))), fn)
        self.assertEqual(fit_pace(y[:57], range(57))(1), (1 + sum(y[:57])) / 59)
        tied = fit_pace([0] * 30 + [1] * 30, [1] * 60)
        self.assertEqual(tied.cuts, ())
        self.assertEqual(tied(10), 0.5)
        self.assertEqual(fit_pace([], [])(None), 0.5)
        with self.assertRaises(ValueError):
            PaceRates.from_dict({"cuts": [1, 1], "rates": [0, 0.5, 1], "pooled": 0.5})

    def test_paired_cluster_intervals_match_direct_block_resampling_for_two_baselines(self):
        y, p = [1, 1, 0, 0, 1], [0.6, 0.7, 0.2, 0.1, 0.5]
        items = ["A", "A", "B", "C", "C"]
        for baseline in ([0.5] * 5, [0.4, 0.7, 0.6, 0.8, 0.4]):
            out = paired_intervals(y, p, baseline, items, draws=150, seed=17)
            # Independent direct bootstrap. A draws both its orders every time that item is drawn.
            rng = random.Random(17)
            draws = {name: [] for name in out}
            for _ in range(150):
                ii = [
                    i
                    for item in rng.choices(["A", "B", "C"], k=3)
                    for i, observed in enumerate(items)
                    if observed == item
                ]
                labels = [y[i] for i in ii]
                a = metrics(labels, [p[i] for i in ii])
                b = metrics(labels, [baseline[i] for i in ii])
                for name in draws:
                    if a[name] is not None:
                        draws[name].append(a[name] - b[name])
            for name, values in draws.items():
                result = out[name]
                self.assertAlmostEqual(
                    result["delta"], metrics(y, p)[name] - metrics(y, baseline)[name]
                )
                self.assertEqual(result["valid_draws"], len(values))
                values.sort()
                for key, frac in [("low", 0.025), ("high", 0.975)]:
                    i = (len(values) - 1) * frac
                    value = values[int(i)] * (1 - i % 1) + values[math.ceil(i)] * (i % 1)
                    self.assertAlmostEqual(result[key], value)
            self.assertEqual(out["log_loss"]["valid_draws"], 150)
            self.assertLess(out["auc"]["valid_draws"], 150)

    def test_degenerate_paired_samples_do_not_claim_auc_or_single_item_intervals(self):
        out = paired_intervals([1, 1], [0.3, 0.4], [0.5, 0.5], ["A", "B"], 50)
        self.assertIsNone(out["auc"]["delta"])
        self.assertIsNone(out["auc"]["low"])
        self.assertEqual(out["log_loss"]["valid_draws"], 50)
        same = paired_intervals([0, 1], [0.3, 0.4], [0.3, 0.4], ["A", "A"], 50)
        self.assertTrue(all(v["delta"] == 0 and v["low"] is None for v in same.values()))

    def test_missing_bounds_equal_all_joint_label_completions_for_two_baselines(self):
        p = [0.7, 0.2, 0.5]
        for base in ([0.1, 0.8, 0.25], [0.9, 0.1, 0.9]):
            differences = []
            for a, b in itertools.product((0, 1), repeat=2):
                y = [a, 1, b]
                differences.append(metrics(y, p)["brier"] - metrics(y, base)["brier"])
            lo, hi = brier_bounds([None, 1, None], p, base)
            self.assertAlmostEqual(lo, min(differences))
            self.assertAlmostEqual(hi, max(differences))
        self.assertEqual(brier_bounds([None], [0.3], [0.3]), (0, 0))
        self.assertEqual(brier_bounds([], [], []), (None, None))


if __name__ == "__main__":
    unittest.main()
