"""The Profit page (/pnl): flip results from GE Bridge's event log (bridge_views.profit_report)."""

import math
from collections.abc import Callable
from contextlib import closing
from datetime import date, datetime
from typing import Annotated
from zoneinfo import ZoneInfo

from fastapi import FastAPI, Form, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from ge_advisor import bid_test, bridge_views, db, ge_bridge, membership, settings
from ge_advisor.config import Config

TRIPS_PER_PAGE = 20


def register(
    app: FastAPI, cfg: Config, clock: Callable[[], float], templates: Jinja2Templates
) -> None:
    zone = ZoneInfo(cfg.display_tz)
    # "17 Nov 15:56" for a timestamp and "17 Nov" for a local ISO date, in display time.
    templates.env.filters["when"] = lambda ts: datetime.fromtimestamp(ts, zone).strftime(
        "%-d %b %H:%M"
    )
    templates.env.filters["day"] = lambda iso: date.fromisoformat(iso).strftime("%-d %b")

    def form_error(request, message, status):
        if "text/html" not in request.headers.get("accept", ""):
            raise HTTPException(status, message)
        return render_profit(request, 1, error=message, status=status)

    @app.post("/pnl/membership")
    def update_membership(
        request: Request,
        action: str = Form(...),
        version: int = Form(..., ge=0),
        bonds: int | None = Form(None),
        expires: Annotated[date | None, Form()] = None,
        held: int | None = Form(None, ge=0, le=2147483647),
        displayed_held: int | None = Form(None, ge=0),
        paid_gp: str = Form(""),
    ):
        origin = request.headers.get("origin")
        if request.headers.get("sec-fetch-site") == "cross-site" or (
            origin and origin != f"{request.url.scheme}://{request.url.netloc}"
        ):
            raise HTTPException(403, "Membership changes must be submitted from this site.")
        now = int(clock())
        with closing(db.account_connection(cfg)) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            plan = membership.load(conn)
            if version != (plan["version"] if plan else 0):
                conn.rollback()
                return form_error(
                    request, "The plan has already changed. Review the saved values below.", 409
                )
            try:
                if action == "save" and bonds in membership.DAYS and expires and held is not None:
                    plan = membership.configure(
                        conn, plan, now, zone, expires, bonds, held, displayed_held=displayed_held
                    )
                elif action == "redeem" and plan:
                    membership.redeem(
                        conn, plan, now, settings.parse_gp(paid_gp) if paid_gp else None
                    )
                else:
                    raise ValueError("Choose a 1-bond or 3-bond plan, expiry date and bond count.")
                # The next expiry must also be a displayable date after extending a term.
                datetime.fromtimestamp(plan["due"], zone)
            except (ValueError, OverflowError) as exc:
                conn.rollback()
                return form_error(request, str(exc), 422)
            membership.save(conn, plan)
        return RedirectResponse("/pnl#membership", status_code=303)

    @app.get("/pnl", response_class=HTMLResponse)
    def profit_page(request: Request, page: int = Query(1, ge=1)) -> HTMLResponse:
        return render_profit(request, page)

    def render_profit(request, page, *, error=None, status=200):
        now = int(clock())
        with closing(db.account_connection(cfg)) as conn, conn:
            conn.execute("BEGIN")  # one consistent read of the ledger
            report = bridge_views.profit_report(
                conn, now=now, tz=cfg.display_tz, ge=ge_bridge.load(conn, now)
            )
            plan = membership.load(conn)
            renewal = membership.view(conn, plan, now) if plan else None
            if plan:
                membership.apply_to_report(report, plan, now)
            test = bid_test.status(conn, now, settings.load_params().bid_experiment)
        trips = report.get("trips", [])
        pages = max(1, math.ceil(len(trips) / TRIPS_PER_PAGE))
        page = min(page, pages)
        return templates.TemplateResponse(
            request,
            "pnl.html",
            {
                "r": report,
                "renewal": renewal,
                "membership_error": error,
                "expiry": datetime.fromtimestamp(plan["due"], zone).date() if plan else None,
                "trips": trips[(page - 1) * TRIPS_PER_PAGE : page * TRIPS_PER_PAGE],
                "page": page,
                "pages": pages,
                "tz": cfg.display_tz,
                "now": now,
                "test": test,
            },
            status_code=status,
        )
