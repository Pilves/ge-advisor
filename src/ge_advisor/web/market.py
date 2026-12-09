"""Market research and watchlist routes, separate from offer and cash mutations."""

from contextlib import closing
from typing import Literal
from urllib.parse import urlencode

from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.concurrency import run_in_threadpool

from ge_advisor import db, market, reference_data
from ge_advisor.web.item_navigation import item_return, market_return_context
from ge_advisor.web.selloff_outlook import next_check, read_outlook


def register(app, cfg, clock, templates):
    def render(
        request,
        q="",
        view="all",
        access="all",
        sort="name",
        page=1,
        error=None,
        error_item_id=None,
        target_value="",
    ):
        now = int(clock())
        with closing(db.account_connection(cfg)) as conn:
            result = market.browse(
                conn,
                now,
                cfg,
                reference_data.load_tax_exempt(),
                query=q,
                watched=view == "watchlist",
                access=access,
                sort=sort,
                page=page,
            )

        def page_url(number, tab=view):
            return "/market?" + urlencode(
                dict(q=q, view=tab, access=access, sort=sort, page=number)
            )

        return templates.TemplateResponse(
            request,
            "market.html",
            {
                **result,
                "q": q,
                "view": view,
                "access": access,
                "sort": sort,
                "now": now,
                "page_url": page_url,
                "error": error,
                "error_item_id": error_item_id,
                "target_value": target_value,
            },
            status_code=422 if error else 200,
        )

    @app.get("/market", response_class=HTMLResponse)
    def market_page(
        request: Request,
        q: str = "",
        view: Literal["all", "watchlist"] = "all",
        access: Literal["all", "f2p", "members"] = "all",
        sort: Literal["name", "margin", "targets"] = "name",
        page: int = 1,
    ):
        return render(request, q[:100], view, access, sort, max(1, page))

    @app.get("/market/selloffs", response_class=HTMLResponse)
    def selloff_page(request: Request):
        now = int(clock())
        outlook = read_outlook(cfg.db_path, now)
        names = {}
        if outlook and outlook.rows:
            ids = {row.item_id for row in outlook.rows}
            if outlook.early_watch:
                ids.add(outlook.early_watch.item_id)
            ids = sorted(ids)
            markers = ",".join("?" for _ in ids)
            with closing(db.market_connection(cfg, readonly=True)) as conn:
                names = dict(
                    conn.execute(
                        f"SELECT item_id,name FROM items WHERE item_id IN ({markers})", ids
                    )
                )
        return templates.TemplateResponse(
            request,
            "selloff_outlook.html",
            {
                "outlook": outlook,
                "names": names,
                "now": now,
                "next_check": next_check(now, outlook),
            },
            headers={"Cache-Control": "private, no-store"},
        )

    def save(item_id, action, target):
        with closing(db.account_connection(cfg)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM items WHERE item_id = ?", (item_id,)).fetchone() is None:
                raise HTTPException(404, "Unknown item")
            if action == "remove":
                conn.execute("DELETE FROM watchlist WHERE item_id = ?", (item_id,))
            elif action == "add":
                conn.execute(
                    "INSERT INTO watchlist (item_id, created_at) VALUES (?, ?) "
                    "ON CONFLICT (item_id) DO NOTHING",
                    (item_id, int(clock())),
                )
            else:
                conn.execute(
                    "INSERT INTO watchlist (item_id, target_margin, created_at) VALUES (?, ?, ?) "
                    "ON CONFLICT (item_id) DO UPDATE SET target_margin = excluded.target_margin",
                    (item_id, target, int(clock())),
                )

    @app.post("/watchlist/{item_id}")
    async def watchlist_post(request: Request, item_id: int):
        origin = request.headers.get("origin")
        if request.headers.get("sec-fetch-site") == "cross-site" or (
            origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}"
        ):
            raise HTTPException(403, "Watchlist changes must be submitted from this site")
        form = await request.form()
        action = form.get("action", "save")
        target_text = str(form.get("target_margin", "")).strip()
        target = None
        error = None
        if action not in ("add", "save", "remove"):
            error = "Choose a valid watchlist action."
        elif action == "save" and target_text:
            try:
                target = int(target_text)
                if not 1 <= target <= 9_000_000_000_000_000:
                    raise ValueError
            except ValueError:
                error = (
                    "The spread target must be a positive whole number of GP, or blank to clear it."
                )
        if error:
            context = market_return_context(str(form.get("return_to", "/market?view=watchlist")))
            return await run_in_threadpool(
                render,
                request,
                **context,
                error=error,
                error_item_id=item_id,
                target_value=target_text,
            )
        await run_in_threadpool(save, item_id, action, target)
        return_to = str(form.get("return_to", "/market?view=watchlist"))
        if return_to != "/market" and not return_to.startswith("/market?"):
            return_to = item_return(item_id, return_to) or "/market?view=watchlist"
        return RedirectResponse(return_to, status_code=303)
