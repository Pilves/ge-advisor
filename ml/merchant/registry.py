"""Content-pinned merchant refits for offline use."""

import hashlib
import json

from ml.merchant import model, recent
from ml.resale import model as resale
from ml.roundtrip import advise

ROOT = advise.ASSETS / "merchant-20261202"
RESALE = "207c81eb9ccc90160a86806fc346a9f1db18db1b7022ae8fadc3c3fd750f59e4"
RECENT = "1930fe9d1836bb4d5cca5b65c27f7db267fc034045e539dd885658ce81eadcb7"
PINS = {
    "charts": "c4e486e01deb734e8b9340d1f6bbe23ca05e500d84aab426388626a85706ebd7",
    "memory": "2a3ef349d99ccf581f6b7f8411e51b66e0a02f29ae9d83607f44747a33533812",
    "combined": "f081639be23c3a106d6c8bb8858fde1cc8558078a2c3c422dc62b4870541dcf5",
}


def load(variant="combined", *, market_only=False, as_of=None):
    if variant in resale.POLICIES:
        raw = (ROOT / "resale.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != RESALE:
            raise ValueError("Unexpected direct-value weights")
        refit = json.loads(raw)
        resale.validate(refit)
        return {**refit, "variant": variant}, None
    if variant == "recent":
        if as_of is None:
            raise ValueError("A daily history update requires a decision time")
        raw = (ROOT / "recent.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != RECENT:
            raise ValueError("Unexpected history update")
        window = recent.select(json.loads(raw), as_of)
        estimator, fills = load("memory", market_only=market_only)
        return {**estimator, "table_as_of": window["as_of"], "memory": window["memory"]}, fills
    if variant not in PINS:
        raise ValueError("Unknown merchant variant")
    raw = (ROOT / f"{variant}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS[variant]:
        raise ValueError("Merchant weights differ from tested version")
    refit = json.loads(raw)
    model.validate(refit)
    reference, owner = advise.load(market_only=market_only)
    if refit["variant"] != variant or refit["fit"] != reference["fit"]:
        raise ValueError("Unexpected merchant training sample")
    return refit, owner
