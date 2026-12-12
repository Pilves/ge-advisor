"""Private, read-only plans for people who visit the exchange a few times a day."""

import sqlite3
from contextlib import closing
from datetime import datetime, time, timedelta
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse

from ge_advisor import checkin_account, checkin_market, db, ge_bridge, settings
from ge_advisor.engine import visit_rank
from ge_advisor.engine.checkins import HOUR

WEIGHTS = "1727079f097202740138ccb86b9e43c3c633580fa90b430224315926511bdf67"
SCHEDULES = {"twice": (10, 22), "lunch": (10, 14, 22), "four": (10, 14, 18, 22), "earlier": (8, 22)}
METHODS = {"rule": "Price history", "agreement": "History + ML", "learned": "ML"}
DEFAULT = "agreement"
SIZES = {"spare": "Allow resets", "single": "One limit"}
HEADERS = {"Cache-Control": "private, no-store", "Referrer-Policy": "no-referrer"}


def schedule(now, zone, hours):
    """Anchor to the current hour and skip windows too short for a new bid."""
    at = now // HOUR * HOUR
    today = datetime.fromtimestamp(at, zone).date()
    times = [
        int(datetime.combine(today + timedelta(days=d), time(h), zone).timestamp())
        for d in range(3)
        for h in hours
    ]
    first, second = [t for t in times if t - at >= 4 * HOUR][:2]

    def label(t):
        local = datetime.fromtimestamp(t, zone)
        prefix = ("Today", "Tomorrow", local.strftime("%a"))[(local.date() - today).days]
        return f"{prefix} {local:%H:%M}"

    return dict(
        at=at,
        deadline=first,
        first=label(first),
        second=label(second),
        buy=(first - at) // HOUR,
        sell=(second - first) // HOUR,
        off_clock=at not in times,
    )


def snapshot(cfg, clock, healthy, data, recipe, chart=None):
    """Serve the offline state immediately so a browser can resume GE Bridge sync."""
    with closing(db.account_connection(cfg)) as conn:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("BEGIN")
        now = int(clock())
        at = data["times"]["at"]
        if now // HOUR * HOUR != at:
            raise checkin_market.Unavailable("The hour changed. Refresh for the new market.")
        if chart is None:
            if not checkin_account.pause_reason(conn, ge_bridge.load(conn, now), now):
                return None
            known = checkin_market.receipts(conn, at, now, cfg)
            chart = dict(last=max(known), count=len(known))
        if not healthy(conn, now, cfg)[0]:
            raise checkin_market.Unavailable("Waiting for fresh price and volume feeds.")

        def deadline(placed):
            return schedule(placed, ZoneInfo(cfg.display_tz), SCHEDULES[data["layout"]])["deadline"]

        account = checkin_account.account(conn, now, chart, recipe, deadline=deadline)
        target = checkin_account.benchmark(conn, now, len(SCHEDULES[data["layout"]]))
    return dict(now=now, account=account, chart=chart, target=target)


def plan(cfg, clock, charts, healthy, layout, method, preview, sizing):
    now = int(clock())
    times = schedule(now, ZoneInfo(cfg.display_tz), SCHEDULES[layout])
    model = checkin_market.weights(cfg.checkin_dir, WEIGHTS, now)
    fallback = method in visit_rank.LEARNED and model is None
    if fallback:
        method = "rule"
    recipe = "quartile"
    data = dict(
        now=now,
        layout=layout,
        times=times,
        zone=cfg.display_tz,
        method=method,
        methods=METHODS,
        sizing=sizing,
        sizes=SIZES,
        preview=preview,
        fallback=fallback,
        has_model=model is not None,
        digest=WEIGHTS[:12],
        live_url="/check-ins?" + urlencode({"layout": layout, "method": method, "sizing": sizing}),
        slots=8 if settings.load_params().members else 3,
    )
    try:
        if preview is None:
            paused = snapshot(cfg, clock, healthy, data, recipe)
            if paused:
                return data | paused
        # Always open a new account snapshot AFTER the slower public history query.
        chart = charts.get(cfg, now, times["buy"], times["sell"], (recipe,))
        state = snapshot(cfg, clock, healthy, data, recipe, chart)
        now, account = state["now"], state["account"]
        picks = checkin_account.buy_plan(
            chart, account, method, model, preview, sizing=sizing, seconds=times["buy"] * HOUR
        )
        spent = sum(row.cost for row in picks)
        return (
            data
            | state
            | dict(
                picks=picks,
                spent=spent,
                expanded=any(row.qty > row.limit for row in picks),
                expires=min(now + 180, chart.at + HOUR, account.expires or now + 180)
                if preview is None
                else None,
            )
        )
    except checkin_market.Unavailable as exc:
        return data | dict(error=str(exc))
    except sqlite3.Error:
        return data | dict(error="The exchange database is temporarily unavailable.")


def register(app, cfg, clock, templates, healthy):
    charts = checkin_market.Charts()

    @app.get("/check-ins", response_class=HTMLResponse, include_in_schema=False)
    def check_ins(
        request: Request,
        layout: str = "twice",
        method: str = DEFAULT,
        preview: str = "",
        sizing: str = "spare",
    ):
        if layout not in SCHEDULES or method not in METHODS or sizing not in SIZES:
            raise HTTPException(422, "Choose a schedule and ranking from the list.")
        try:
            if len(preview) > 32:
                raise ValueError
            amount = settings.parse_gp(preview) if preview else None
        except ValueError as exc:
            raise HTTPException(422, "Use a positive GP amount such as 14m.") from exc
        page = plan(cfg, clock, charts, healthy, layout, method, amount, sizing)
        return templates.TemplateResponse(
            request,
            "checkins.html",
            page,
            headers=HEADERS,
            status_code=503 if page.get("error") else 200,
        )
