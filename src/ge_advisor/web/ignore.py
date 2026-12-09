"""The ignore list's endpoints (ignore_list): Ignore in a suggestion's details, the line with Undo
that replaces the row in place, the folded list on Flip and the item page's toggle.

Changes use same-origin POSTs and notify this account's open pages. The page that initiated
an ignore retains its in-place Undo while the player uses it. Retire older cache entries so a
reload under load cannot show or record the item again.
"""

import json
from contextlib import closing

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from ge_advisor import db, ignore_list
from ge_advisor.config import Config
from ge_advisor.pulse import Pulse
from ge_advisor.web.item_navigation import item_return


def _size(text: str, most: int) -> int | None:
    """A layout hint from the page (pixels, columns): a whole number up to `most`, else None."""
    text = text.strip()
    if not (text.isascii() and text.isdigit() and len(text) <= 5):
        return None
    value = int(text)
    return value if 0 < value <= most else None


def register(app: FastAPI, cfg: Config, clock, templates: Jinja2Templates, pulse: Pulse) -> None:
    def same_site(request: Request) -> None:
        origin = request.headers.get("origin")
        if request.headers.get("sec-fetch-site") == "cross-site" or (
            origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}"
        ):
            raise HTTPException(403, "Ignore list changes must be submitted from this site")

    @app.get("/ignored", response_class=HTMLResponse, include_in_schema=False)
    def ignored_list(request: Request) -> HTMLResponse:
        """The folded list on Flip, refetched after each change."""
        with closing(db.account_connection(cfg)) as conn:
            listing = ignore_list.view(conn, int(clock()))
        return templates.TemplateResponse(
            request, "_ignore.html", {"fragment": "list", "ignored": listing}
        )

    @app.post("/ignored/{item_id}/{action}", include_in_schema=False)
    def ignore_change(
        request: Request,
        item_id: int,
        action: str,
        height: str = Form(""),
        top: str = Form(""),
        span: str = Form(""),
        return_to: str = Form(""),
    ) -> Response:
        same_site(request)
        if action not in ("add", "remove") or not 0 < item_id <= 2**31 - 1:
            raise HTTPException(404, "unknown item")
        with closing(db.account_connection(cfg)) as conn:
            row = conn.execute("SELECT name FROM items WHERE item_id = ?", (item_id,)).fetchone()
            if action == "add":
                if row is None:
                    raise HTTPException(404, "unknown item")
                changed = ignore_list.add(conn, item_id, int(clock()))
            else:
                changed = ignore_list.remove(conn, item_id)
                if row is None and not changed:
                    raise HTTPException(404, "unknown item")
        name = row["name"] if row is not None else f"Item {item_id}"
        if changed:
            app.state.render_cache.forget_previous()
            pulse.ignored_items_changed()
        item_page = item_return(item_id, return_to) if row is not None else None
        if request.headers.get("HX-Request") != "true":
            return RedirectResponse(item_page or "/flip", status_code=303)
        if item_page:
            return templates.TemplateResponse(
                request,
                "_ignore.html",
                {
                    "fragment": "item",
                    "item_id": item_id,
                    "name": name,
                    "ignored": action == "add",
                    "return_to": item_page,
                },
            )
        rows, lift = _size(height, 4000), _size(top, 4000)
        response = templates.TemplateResponse(
            request,
            "_ignore.html",
            {
                "fragment": action,
                "item_id": item_id,
                "name": name,
                "height": rows,
                # Undo where Ignore was, kept a line inside the row's height.
                "top": min(lift, rows - 40) if rows and lift and rows > 40 else None,
                "span": _size(span, 99),
            },
        )
        response.headers["HX-Trigger-After-Settle"] = json.dumps({"ignore-changed": ""})
        return response
