"""The bid timer (r68 U1): every open bid's age in Sell & offers counts up live from placement; an
empty bid turns amber only with P1's bid life set (Params.bid_life_min), at that life, when the
slot's call becomes "Timed out". Without it there is no mark."""

import re
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from test_end_of_session import NOW, A, B, save, setup  # noqa: F401 (setup: a fixture)

from ge_advisor import settings
from ge_advisor.web.app import create_app


def sell_section(cfg):
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        return client.get("/flip/section/sell").text


def placed(cfg, age):
    """An empty bid on A and a part-filled one on B, first seen `age` seconds ago."""
    for at in (NOW - age, NOW - 30):
        save(cfg, {0: ("BUYING", A, 5_000, 1_000, 0, 0), 1: ("BUYING", B, 900, 100, 40, 36_000)},
             at=at)  # fmt: skip
    return NOW - age


@pytest.fixture
def life(monkeypatch):
    real = settings.load_params

    def set_life(minutes):
        params = replace(real("session"), bid_life_min=minutes)
        monkeypatch.setattr(
            settings,
            "load_params",
            lambda mode="session": params if mode == "session" else real(mode),
        )

    return set_life


def test_every_open_bid_counts_up_and_none_is_marked_without_a_bid_life(setup):  # noqa: F811
    cfg, _ = setup
    opened = placed(cfg, 700)
    page = sell_section(cfg)
    assert page.count(f'<span data-since="{opened}">11 m</span>') == 2
    assert "data-patience-at" not in page and "data-past" not in page


def test_with_a_bid_life_an_empty_bid_turns_amber_at_it(setup, life):  # noqa: F811
    cfg, _ = setup
    life(10)
    opened = placed(cfg, 500)
    page = sell_section(cfg)
    # 8 minutes in: marked to turn at 10, and the part-filled bid is not marked.
    assert f'data-since="{opened}" data-patience-at="{opened + 600}">8 m</span>' in page
    assert page.count("data-patience-at") == 1 and "data-past" not in page


def test_past_its_life_the_mark_shows_with_the_timed_out_call(setup, life):  # noqa: F811
    cfg, _ = setup
    life(10)
    opened = placed(cfg, 700)
    page = sell_section(cfg)
    empty = re.search(r'<tbody id="slot-0">.*?</tbody>', page, re.S).group(0)
    assert f'data-patience-at="{opened + 600}" data-past>11 m</span>' in empty
    assert "Timed out</span>" in empty
