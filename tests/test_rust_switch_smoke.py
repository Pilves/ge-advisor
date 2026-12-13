"""A release rehearsal cannot inherit the deployment's ports, volumes or commands."""

import json

import pytest

from scripts import rust_switch_smoke as smoke


@pytest.mark.parametrize("rust", [False, True])
def test_both_release_descriptions_are_disconnected(monkeypatch, rust):
    services = {
        name: {
            "image": "live-tag",
            "volumes": ["live-volume:/data", "/live/models:/ml-live"],
            "ports": ["127.0.0.1:8710:8710"],
            "command": ["public" if name == "ge-public" else "run"],
            "entrypoint": ["unrelated"],
            "environment": {
                "GE_PORT": "8711" if name == "ge-public" else "8710",
                "TOKEN": "secret",
            },
            "networks": ["outside"],
            "healthcheck": {"test": ["CMD", "probe"]},
            "depends_on": {"ge-advisor": {"condition": "service_started"}},
        }
        for name in smoke.update.SERVICES
    }

    def config(args, **kwargs):
        if args[:2] == ["git", "show"]:
            return b"mock release"
        assert args[:2] == ["docker", "compose"] and "config" in args
        assert kwargs["input"] == b"mock release"
        return json.dumps({"services": services}).encode()

    monkeypatch.setattr(smoke.subprocess, "check_output", config)
    rendered = smoke.offline("ge-test", "0" * 40, 1797055463, rust)
    doc = json.loads(rendered)
    assert doc["volumes"] == {"ge-data": {}}
    for key in ["live-", "secret", "unrelated", "/live/models", "outside"]:
        assert key not in rendered
    for name in smoke.update.SERVICES:
        service = doc["services"][name]
        assert service["network_mode"] == "none"
        assert service["restart"] == "no" and "ports" not in service
        assert service["volumes"] == ["ge-data:/data"]
        assert service["environment"]["GE_API_BASE"] == "http://127.0.0.1:1"
        assert service["healthcheck"] == services[name]["healthcheck"]
        if rust:
            assert service["command"][1:] == ["--now", "1797055463"]
        elif name == "ge-advisor":
            assert "run_ingest=False" in service["command"][-1]
    if rust:
        services["ge-advisor"]["command"] = ["something-else"]
        with pytest.raises(ValueError, match="Unexpected Rust command"):
            smoke.offline("ge-test", "0" * 40, 1797055463, rust)
