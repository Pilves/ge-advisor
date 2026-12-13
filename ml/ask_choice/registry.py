"""The paired pricing model is valid only with the original passive reference."""

import hashlib
import json

from ml.ask_choice import response
from ml.roundtrip import advise

PIN = "958b61d80c0415d9a1df5b18dfda00f4735d3cc460a117196c78a606ff51bd18"
PATH = advise.ASSETS / "ask-choice-20261202.json"


def load():
    raw = PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("Unexpected paired pricing model")
    model = json.loads(raw)
    response.validate(model)
    original, _ = advise.load(passive=True)
    if model["sources"] != original["sources"] or any(
        model["fit"][k] != original["fit"][k]
        for k in ("tickets", "cutoff", "iterations", "execution")
    ):
        raise ValueError("Different training evidence for the original quote")
    return model
