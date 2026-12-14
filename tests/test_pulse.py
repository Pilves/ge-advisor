"""The pulse (data arrivals, collector links) and the page's event stream: fan-out to every open
page, one message per burst, pings while quiet, and records from other threads."""

import pytest

from ge_advisor.pulse import WINDOW_S, Pulse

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
