"""Translate the immutable research records at the native engine boundary."""

from dataclasses import fields, is_dataclass
from fractions import Fraction

from ge_advisor import _ge
from ge_advisor.engine.model import Bucket, Candidate, Context, ItemData, Params


def encode(value):
    kind = type(value)
    if kind in (float, int, str, bool, bytes, type(None), frozenset, set):
        return value
    if kind in (Bucket, Candidate, Params):
        return vars(value)
    if kind is Context:
        return vars(value) | {"update_window": vars(value.update_window)}
    if kind is ItemData:
        # The native item reader extracts Bucket fields from the original records.
        return value
    if kind is Fraction:
        return str(value)
    if is_dataclass(value):
        value = {field.name: getattr(value, field.name) for field in fields(value)}
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, range)):
        return [encode(v) for v in value]
    return value


def call(name, *args):
    return _ge.call(name, *map(encode, args))


def numbers(values):
    for key, value in values.items():
        if isinstance(value, str) and value in ("Infinity", "-Infinity"):
            values[key] = float(value)
    return values


def candidate(data):
    data["reasons"] = tuple(data["reasons"])
    data["flags"] = tuple(data["flags"])
    n = numbers(data["numbers"])
    if "session_profit" in n and data["ep"] == n["session_profit"]:
        data["ep"] = n["session_profit"]
    return Candidate(**data)


def plan(result):
    ranked, meta = result
    if "ml_scores" in meta:
        meta["ml_scores"] = {int(i): score for i, score in meta["ml_scores"].items()}
    return [candidate(c) for c in ranked], meta


def rank(name, candidates, *args):
    """Only session and overnight leave failed records untouched at the end.

    Send just the passing rows through the adapter. Keep the original failed
    objects, including their explanation maps, in exactly the caller's order.
    """
    passed, failed = [], []
    for row in candidates:
        if row.passed:
            passed.append(row)
        else:
            failed.append(row)
    ranked, meta = plan(call(name, passed, *args))
    ranked.extend(failed)
    return ranked, meta
