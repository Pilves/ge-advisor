"""Item detail links and their return paths through research, inventory and planning."""

import re
from urllib.parse import parse_qs, urlencode, urlsplit

from fastapi import HTTPException

from ge_advisor import settings
from ge_advisor.web.trade_log import what_if


def market_return_context(return_to: str) -> dict:
    """Recover only supported market filters from a local return destination."""
    fallback = dict(q="", view="watchlist", access="all", sort="name", page=1)
    try:
        url = urlsplit(return_to)
        if url.scheme or url.netloc or url.path != "/market":
            return fallback
        values = parse_qs(url.query, max_num_fields=10)
    except ValueError:
        return fallback
    result = {"q": values.get("q", [""])[0][:100]}
    for key, allowed in (
        ("view", ("all", "watchlist")),
        ("access", ("all", "f2p", "members")),
        ("sort", ("name", "margin", "targets")),
    ):
        value = values.get(key, [allowed[0]])[0]
        result[key] = value if value in allowed else allowed[0]
    try:
        result["page"] = max(1, int(values.get("page", ["1"])[0]))
    except ValueError:
        result["page"] = 1
    return result


def item_origin(back: str, mode: str) -> tuple[str, str, str]:
    """Return the local list, its visible name and its primary navigation section."""
    if back == "/market/selloffs":
        return back, "Price outlook", "market"
    if back == "/market" or back.startswith("/market?"):
        context = market_return_context(back)
        fragment = back.partition("#")[2]
        href = "/market?" + urlencode(context)
        if re.fullmatch(r"market-item-[0-9]+|market-h", fragment):
            href += "#" + fragment
        return href, "Watchlist" if context["view"] == "watchlist" else "Market", "market"
    if re.fullmatch(r"/positions#(?:(?:holding|watch|bank)-[0-9]+|offer-[0-9]+-[0-9]+)", back):
        return back, "Items & bank", "positions"
    if back.startswith(("/flip#", "/flip?")):
        url = urlsplit(back)
        try:
            fields = parse_qs(url.query, max_num_fields=3)
            query = {key: fields[key][0] for key in ("budget", "slots") if key in fields}
            what_if(query.get("budget"), query.get("slots"), settings.load_params())
        except (HTTPException, ValueError):
            query = {}
        anchor = url.fragment if re.fullmatch(r"[a-z][a-z0-9-]{0,64}", url.fragment) else ""
        night = mode == "overnight"
        return flip_list_url(query, anchor, night), "Overnight" if night else "Flip", "flip"
    if mode == "overnight":
        return "/overnight", "Overnight", "flip"
    return "/flip", "Flip", "flip"


def item_href(item_id: int, back: str = "", mode: str = "session") -> str:
    query = {}
    if mode == "overnight":
        query["mode"] = mode
    if back and back not in ("/flip", "/overnight"):
        query["back"] = back
    return f"/items/{item_id}" + ("?" + urlencode(query) if query else "")


def flip_list_url(query: dict, anchor: str, overnight: bool) -> str:
    planning = {key: query[key] for key in ("budget", "slots") if query.get(key)}
    if overnight:
        planning["open"] = "overnight"
        anchor = "overnight"  # The panel loads on demand after the page is rendered.
    return (
        "/flip" + ("?" + urlencode(planning) if planning else "") + ("#" + anchor if anchor else "")
    )


def flip_item_href(item_id: int, query: dict, anchor: str, overnight: bool = False) -> str:
    back = flip_list_url(query, anchor, overnight)
    return item_href(item_id, back, "overnight" if overnight else "session")


def item_return(item_id: int, return_to: str) -> str | None:
    """Rebuild an item action's destination from the fields used by the item GET."""
    path, _, query = return_to.partition("?")
    if path != f"/items/{item_id}":
        return None
    try:
        values = parse_qs(query, max_num_fields=2)
    except ValueError:
        return path
    mode = values.get("mode", ["session"])[0]
    back, _, _ = item_origin(values.get("back", [""])[0], mode)
    return item_href(item_id, back, mode)
