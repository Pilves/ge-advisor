"""Replay boundaries must use the installed engine, preserving the public records."""

import json
import sys
from contextlib import contextmanager

import httpx
import pytest

from ge_advisor.config import Config
from ge_advisor.engine.model import Bucket, Context, ItemData, Params
from scripts import rust_cockpit_bench as cockpit
from scripts import rust_score_parity as scoring
from scripts import rust_wheel_replay as wheel


def test_replay_restores_every_dataclass_and_integer_override_key_before_timing():
    bucket = Bucket(100, 103.5, 25, None, 0)
    item = ItemData(
        item_id=4151,
        name="Whip",
        buy_limit=70,
        exempt=False,
        recent_ts=(100,),
        recent=(bucket,),
        baseline=(bucket,),
        baseline_ts=frozenset({100, 300}),
        latest=(None, None, 100, 120),
    )
    batch = dict(
        mode="session",
        params=Params(),
        ctx=Context(600, 100_000, 30_000),
        free_slots=2,
        items=[item],
        item_params={4151: Params(capture=0.1)},
    )
    encoded = json.dumps(batch, default=scoring._encode)
    assert wheel._records(json.loads(encoded)) == batch


def test_wheel_and_reference_reject_the_wrong_engine_before_opening_inputs(tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, "ge_advisor._ge", raising=False)
    with pytest.raises(ValueError, match="native engine"):
        wheel.main()
    monkeypatch.setitem(sys.modules, "ge_advisor._ge", object())
    with pytest.raises(ValueError, match="without the native wheel"):
        cockpit.benchmark(tmp_path / "does-not-exist.db")


def test_warmed_http_requires_the_same_rendered_plan_and_no_account_writes(monkeypatch):
    cfg = Config()
    requests = []

    class Client:
        def get(self, url, headers):
            requests.append((url, headers["Accept-Encoding"]))
            return httpx.Response(
                200,
                text='<tbody id="plan-4151" data-exit-until="300"></tbody>',
                request=httpx.Request("GET", "http://127.0.0.1/flip"),
            )

    @contextmanager
    def server(*_args):
        yield Client()

    monkeypatch.setattr(cockpit, "_rust", server)
    monkeypatch.setattr(cockpit, "_writes", lambda _: {})
    quotes = [[4151, 100, 120, 10]]
    result = cockpit._http(cfg, 123, cockpit.BINARY, 2, quotes)
    assert len(result["warm_samples_ms"]) == 2
    assert requests == [("/flip?budget=100000000&slots=8", "identity")] * 3
    with pytest.raises(ValueError, match="rendered plan differs"):
        cockpit._http(cfg, 123, cockpit.BINARY, 2, [])
    writes = iter([{}, {"recommendation_exposures": ["row"]}])
    monkeypatch.setattr(cockpit, "_writes", lambda _: next(writes))
    with pytest.raises(ValueError, match="wrote advice"):
        cockpit._http(cfg, 123, cockpit.BINARY, 2, quotes)
