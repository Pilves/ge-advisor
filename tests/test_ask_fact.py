"""Whether buyers are paying an open sell's ask (r68 U5): one line of facts on each resting sell
in Sell & offers, from the evidence its call reads, beside whatever the call says, and the sell's
age counting up live."""

from test_web_trade_log import (  # noqa: F401 (fixtures)
    NOW,
    WHIP,
    T,
    _empty_screen_cache,
    bought_then_listed,
    bridge,
    cfg,
    client,
    clock,
    conn,
    screen,
    seed_market,
)


def sell_row(http):
    page = http.get("/flip/section/sell").text
    return page.split('id="slot-0"', 1)[1].split("</tbody>")[0]


def test_an_ask_buyers_just_paid_says_when(client, conn, screen):  # noqa: F811
    seed_market(conn)  # instant-buys at 1,100 in every bar, the newest bar ending at T
    bought_then_listed(conn, NOW - 3_600, 1_100, listed_at=NOW - 600)
    row = sell_row(client)
    assert f'Buyers paid ≥ your ask <span data-since="{T}">13 s</span> ago' in row
    assert f'<span data-since="{NOW - 600}">10 m</span></td>' in row  # its age, live


def test_an_ask_nobody_paid_says_for_how_long(client, conn, screen):  # noqa: F811
    seed_market(conn)
    bought_then_listed(conn, NOW - 3_600, 1_150, listed_at=NOW - 600)
    row = sell_row(client)
    assert f'No buyer seen at your ask for <span data-since="{NOW - 600}">10 m</span>' in row
    assert "Buyers paid ≥ your ask" not in row


def test_its_own_fill_is_a_buyer_paying_its_ask(client, conn, screen):  # noqa: F811
    seed_market(conn)  # no bar's instant-buys reach 1,150
    bought_then_listed(conn, NOW - 3_600, 1_150, listed_at=NOW - 600)
    bridge(conn, (NOW - 60, {0: ("SELLING", WHIP, 1_150, 5, 2, 2_300)}))
    row = sell_row(client)
    assert f'Buyers paid ≥ your ask <span data-since="{NOW - 60}">1 m</span> ago' in row


def test_an_older_listing_is_judged_on_the_patience_window_and_the_call_is_unchanged(
    client,  # noqa: F811
    conn,  # noqa: F811
    screen,  # noqa: F811
):
    seed_market(conn)
    bought_then_listed(conn, NOW - 4 * 3_600, 1_150, listed_at=NOW - 3 * 3_600)
    row = sell_row(client)
    assert "No buyer seen at your ask in the last 2 h<" in row
    # The call is the one it was (patience over: lower to break-even); only facts are added.
    assert 'data-verdict="hold"' in row and "Lower to" in row and 'data-copy="1102"' in row


def test_no_line_without_fresh_prices_or_on_other_rows(client, conn, screen):  # noqa: F811
    bought_then_listed(conn, NOW - 3_600, 1_150, listed_at=NOW - 600)  # no market at all
    assert "your ask" not in client.get("/flip/section/sell").text
    seed_market(conn)
    listed = ("SELLING", WHIP, 1_150, 5, 0, 0)
    bridge(conn, (NOW - 50, {0: listed, 1: ("BUYING", WHIP, 1_000, 5, 0, 0)}))
    page = client.get("/flip/section/sell").text
    assert 'id="slot-1"' in page and page.count("your ask") == 1  # the sell only, not the buy
