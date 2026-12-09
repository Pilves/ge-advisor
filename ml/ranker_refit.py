"""Load either registered warm-ranker cut and score original native candidate dictionaries."""

import hashlib
import json
import math
from collections.abc import Mapping
from numbers import Integral
from pathlib import Path

DEFAULT_DIR = Path.home() / ".local/share/ge-advisor/dev/research/r35/ranker-refit/artifacts"
BUNDLED = Path(__file__).resolve().with_name("ranker_refit_assets")
SEALED_MANIFEST = "b38d1490f086e02018c8cbbf187b02d67adb010dc8cd64df71c065c9f8e221cb"
SEALED_WEIGHTS = "6b4032099fb74c6b16afbd52e37dc44d34e7b0bb02564bb0e7b7162101eb1480"
# First immutable local-branch witness of BOTH files in the shared checkout. Their tree plus
# publication reflog at 738b3cb7dafe2db9216c13d54cf4a523f6a967b4 agree at 03:19:03 UTC.
# A validation pin authenticates content but has no independently witnessed availability time.
LOCAL_PUBLICATIONS = {(SEALED_MANIFEST, SEALED_WEIGHTS): 1795144743}
FORMAT = "native-warm-ten-v1"
DAYS = {"validation": 1794355200, "sealed": 1795132800}


def features(row):
    """Original ten features in training order, using only the issued native ticket."""
    qty = row["qty"]
    return (
        math.log1p(row["bid"]),
        math.log1p(qty * row["bid"]),
        math.log1p(qty * max(0, row["unit_profit"])),
        math.log1p(max(0, row["rank_ep"])),
        math.log1p(row["e_buy_rank"] / qty),
        math.log1p(row["e_sell_rank"] / qty),
        math.log1p(row["touch_rate_buy"] / qty),
        math.log1p(row["touch_rate_sell"] / qty),
        row["margin_fraction"],
        math.log1p(row["vol_ratio"]),
    )


class Ranker:
    def __init__(self, weights, manifest):
        self.manifest = manifest
        self._published_at = None
        self.base = weights["base"]
        self.trees = weights["trees"]
        if len(self.trees) != 40 or not math.isfinite(self.base):
            raise ValueError("Unexpected warm tree count or baseline")

    def prediction(self, vector):
        if len(vector) != 10 or not all(map(math.isfinite, vector)):
            raise ValueError("Expected ten finite issued features")
        score = self.base
        for tree in self.trees:
            index = 0
            while len(node := tree[index]) != 1:
                feature, threshold, left, right = node
                index = left if vector[feature] <= threshold else right
            score += node[0]
        return score

    def predict(self, vectors):
        """Compatibility with the registered first-five selector."""
        return [self.prediction(v) for v in vectors]

    def score(self, candidate):
        """Expected after-tax GP per occupied hour; missing or invalid inputs abstain."""
        try:
            required = (
                "qty",
                "bid",
                "unit_profit",
                "rank_ep",
                "e_buy_rank",
                "e_sell_rank",
                "touch_rate_buy",
                "touch_rate_sell",
                "margin_fraction",
                "vol_ratio",
            )
            if not all(math.isfinite(candidate[k]) for k in required):
                return None
            if candidate["qty"] <= 0 or candidate["bid"] <= 0:
                return None
            return self.prediction(features(candidate))
        except (KeyError, TypeError, ValueError, ArithmeticError):
            return None

    def score_at(self, candidate, decision_ts, *, allow_retrospective=False):
        """Return a score for an issued ticket. Strict mode requires prior local asset publication.

        An explicit historical reconstruction can use the phase's nominal start. A dated ticket
        must still match the supplied issue. Input rejection and numeric scoring match score().
        """
        start = DAYS.get(self.manifest.get("phase"))
        if (
            not isinstance(decision_ts, Integral)
            or isinstance(decision_ts, bool)
            or start is None
            or decision_ts < start
            or not isinstance(candidate, Mapping)
            or candidate.get("ts", decision_ts) != decision_ts
        ):
            return None
        if allow_retrospective is not True and (
            self._published_at is None or self._published_at >= decision_ts
        ):
            return None
        return self.score(candidate)


def load_ranker(phase, artifact_dir=None, *, allow_reconstructed=False, expected_sha256=None):
    """Return None for an unavailable fit or a retrospective fit without explicit opt-in."""
    if phase not in DAYS:
        raise ValueError("phase must be validation or sealed")
    if artifact_dir is None:
        artifact_dir = BUNDLED if phase == "sealed" else DEFAULT_DIR
    folder = Path(artifact_dir) / phase
    manifest_file = folder / "manifest.json"
    if not manifest_file.exists():
        return None
    data = manifest_file.read_bytes()
    if phase == "validation":
        if not allow_reconstructed:
            return None
        pin = folder / "pin.json"
        if not pin.is_file():
            return None
        frozen = json.loads(pin.read_bytes())
        pinned_manifest = frozen["manifest_sha256"]
        pinned_weights = frozen["ranker_sha256"]
    else:
        pinned_manifest, pinned_weights = SEALED_MANIFEST, SEALED_WEIGHTS
    if hashlib.sha256(data).hexdigest() != pinned_manifest:
        raise ValueError("Refit manifest digest mismatch")
    manifest = json.loads(data)
    if (
        manifest["format"] != FORMAT
        or manifest["phase"] != phase
        or manifest["fit_day"] != DAYS[phase]
        or manifest["label_cutoff_exclusive"] != DAYS[phase] - 7200
        or manifest["observations_retrieved_after_cutoff"] != (phase == "validation")
    ):
        raise ValueError("Refit manifest differs from the registered cohort")
    if manifest["ranker_sha256"] != pinned_weights or (
        expected_sha256 is not None and manifest["ranker_sha256"] != expected_sha256
    ):
        raise ValueError("Unexpected frozen ranker")
    data = (folder / "ranker.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["ranker_sha256"]:
        raise ValueError("Refit weight digest mismatch")
    model = Ranker(json.loads(data), manifest)
    model._published_at = LOCAL_PUBLICATIONS.get((pinned_manifest, pinned_weights))
    return model
