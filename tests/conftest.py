import shutil
import socket
from dataclasses import replace

import pytest

from ge_advisor import settings


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Unit tests must never touch the network (brief: 'No network in unit tests')."""

    def guard(*args, **kwargs):
        raise RuntimeError("network access in unit tests is forbidden")

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setattr(socket, "create_connection", guard)


@pytest.fixture(autouse=True)
def _plenty_of_disk(monkeypatch):
    """The public service's free-disk floor must not depend on the test host's temporary
    directory (tmpfs on must). Tests of the floor patch this again."""
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(0, 0, 2**50))


@pytest.fixture
def set_params(monkeypatch):
    """Run the app on changed code defaults: set_params(bid_experiment=False). Both modes get the
    change; Overnight's horizon still comes from overnight_horizon_h."""

    def apply(**changes):
        load = settings.load_params

        def patched(mode="session"):
            p = replace(load(mode), **changes)
            return replace(p, horizon_h=float(p.overnight_horizon_h)) if mode == "overnight" else p

        monkeypatch.setattr(settings, "load_params", patched)

    return apply
