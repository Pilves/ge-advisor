"""Load only group fits retained before the forward period."""

from ml.merchant import registry
from ml.merchant_groups import groups, model
from ml.roundtrip.advise import ASSETS

ROOT = ASSETS / "merchant-groups-20261202"
SELECTED = 23
VARIANTS = {"base": 0, "selected": SELECTED, "all": groups.ALL}
PINS = {
    "set_00": "a91c0c32cc0b4e01c86f5dada5f6d85dbc57c4c7733a7c4339dac9662e85aefe",
    "set_23": "b075ab028f293b93cc5dff33d39912ed3d6eb7a2641298ed6a2ff56d4a3c56fd",
    "set_31": "4599bfb17e2909b36112bdb84a4b56d5eff06ac12ebeb439dc9c289a4a2b0483",
}


def load(variant="selected"):
    if variant not in VARIANTS:
        raise ValueError("Choose base, selected or all")
    mask = VARIANTS[variant]
    original, fits, checks = model.load(registry.ROOT / "resale.json", ROOT, [mask])
    key = groups.key(mask)
    if checks != {"reference": registry.RESALE, key: PINS[key]}:
        raise ValueError("Unexpected group weights")
    return model.as_estimator(original, fits[mask]), groups.included(mask)
