"""The pulse (data arrivals, collector links) and the page's event stream: fan-out to every open
page, one message per burst, pings while quiet, and records from other threads."""

import asyncio
import threading

import pytest
from fastapi.testclient import TestClient

from ge_advisor.config import Config
from ge_advisor.pulse import WINDOW_S, Pulse
from ge_advisor.web import stream
from ge_advisor.web.app import create_app
from ge_advisor.web.stream import messages

NOW = 1_795_000_000


def test_arrivals_are_kept_for_an_hour_with_whether_they_brought_data():
    pulse = Pulse()
    pulse.record("latest", NOW - WINDOW_S - 1)
    pulse.record("latest", NOW - 60)
    pulse.record("snapshot", NOW, changed=False)
    pulse.record("latest", NOW)
    assert pulse.arrivals("latest", NOW - WINDOW_S) == [(NOW - 60, True), (NOW, True)]
    assert pulse.arrivals("snapshot", 0) == [(NOW, False)]
    # Only new data moves a topic's change time: what caches key on.
    assert pulse.changed_at("prices") == NOW and pulse.changed_at("bridge") is None


@pytest.mark.parametrize(("age", "up"), [(0, True), (35, True), (36, False)])
def test_a_link_is_up_for_two_periods_and_a_few_seconds(age, up):
    pulse = Pulse()
    pulse.report("stream", NOW - age, ok=True, every=15, read=True, since=NOW - 600)
    assert pulse.link_up("stream", NOW) is up


def test_a_down_report_keeps_the_last_error_and_the_last_read():
    pulse = Pulse()
    pulse.report("timer", NOW - 120, ok=True, every=60, read=True)
    pulse.report("timer", NOW - 60, ok=False, every=60, read=False, error="bench unreachable")
    pulse.report("timer", NOW, ok=True, every=60, read=False)
    link = pulse.link("timer")
    assert (link.ok, link.read_at, link.error, link.error_at) == (
        True,
        NOW - 120,
        "bench unreachable",
        NOW - 60,
    )
    assert pulse.last_error("timer") == (NOW - 60, "bench unreachable")
    assert not pulse.link_up("stream", NOW)


async def collect(pulse: Pulse, n: int, *, debounce_s=0.05, ping_s=5.0, during=None):
    """The first `n` messages of one stream, after `during` (a coroutine) has run."""
    gen = messages(pulse, debounce_s=debounce_s, ping_s=ping_s)
    out = [await gen.__anext__()]  # retry: the stream is subscribed from here on
    task = asyncio.create_task(during()) if during else None
    while len(out) < n:
        out.append(await asyncio.wait_for(gen.__anext__(), 2))
    await gen.aclose()
    if task:
        await task
    return out


def test_every_open_page_hears_each_arrival_and_a_burst_is_one_message():
    async def main():
        pulse = Pulse()

        async def burst():
            # A fill: events and a snapshot within a moment, from the threadpool.
            await asyncio.sleep(0.01)
            pulse.record("events", NOW)
            await asyncio.to_thread(pulse.record, "snapshot", NOW)
            pulse.record("timer", NOW, changed=False)

        first, second = await asyncio.gather(collect(pulse, 2, during=burst), collect(pulse, 2))
        assert first == second
        assert first[0] == "retry: 3000\n\n"
        assert first[1] == 'event: sync\ndata: ["bridge", "link"]\n\n'
        assert not pulse._subscribers  # closed streams unsubscribe

    asyncio.run(main())


def test_a_quiet_stream_pings_and_ends_cleanly():
    async def main():
        pulse = Pulse()
        out = await collect(pulse, 3, ping_s=0.05)
        assert out[1:] == ["event: ping\ndata: \n\n"] * 2
        assert not pulse._subscribers

    asyncio.run(main())


def test_arrivals_after_a_message_make_the_next_one():
    async def main():
        pulse = Pulse()

        async def two_apart():
            await asyncio.sleep(0.01)
            pulse.record("latest", NOW)
            await asyncio.sleep(0.2)  # well past the debounce: its own message
            threading.Thread(target=pulse.record, args=("bank", NOW)).start()

        out = await collect(pulse, 3, during=two_apart)
        assert out[1:] == [
            'event: sync\ndata: ["prices"]\n\n',
            'event: sync\ndata: ["bridge"]\n\n',
        ]

    asyncio.run(main())


def test_the_stream_endpoint_serves_an_uncompressed_event_stream(tmp_path, monkeypatch):
    # The real body never ends; a short one shows the response the browser gets.
    async def short(pulse, **kwargs):
        yield "retry: 3000\n\n"

    monkeypatch.setattr(stream, "messages", short)
    cfg = Config(db_path=tmp_path / "stream.db")
    with TestClient(create_app(cfg, run_ingest=False)) as client:
        response = client.get("/flip/stream", headers={"Accept-Encoding": "gzip"})
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-store"
    assert "content-encoding" not in response.headers
    assert response.text == "retry: 3000\n\n"
