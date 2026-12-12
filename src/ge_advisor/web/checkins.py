"""Manual check-in plans and an optional log of the bids a player wants to test."""

import hmac
import json
import secrets
import sqlite3
from contextlib import closing, suppress
from datetime import datetime, time, timedelta
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from fastapi import Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from ge_advisor import (
    checkin_account,
    checkin_market,
    checkin_trial,
    db,
    ge_bridge,
    ge_events,
    settings,
)
from ge_advisor.engine import visit_rank
from ge_advisor.engine.checkins import HOUR

WEIGHTS = "1727079f097202740138ccb86b9e43c3c633580fa90b430224315926511bdf67"
SCHEDULES = {"twice": (10, 22), "lunch": (10, 14, 22), "four": (10, 14, 18, 22), "earlier": (8, 22)}
METHODS = {"rule": "Price history", "agreement": "History + ML", "learned": "ML"}
DEFAULT = "agreement"
SIZES = {"spare": "Allow resets", "single": "One limit"}
PRICES = {"auto": "Auto", "all": "All prices", "higher": "50 GP and up"}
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
        close=second,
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
        trial = checkin_trial.view(conn, now) if data["preview"] is None else None
    return dict(now=now, account=account, chart=chart, target=target, trial=trial)


def plan(cfg, clock, charts, healthy, layout, method, preview, sizing, prices="auto"):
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
        prices=prices,
        price_options=PRICES,
        fallback=fallback,
        has_model=model is not None,
        digest=WEIGHTS[:12],
        live_url="/check-ins?"
        + urlencode({"layout": layout, "method": method, "sizing": sizing, "prices": prices}),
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
        skip_cheap = prices == "higher" or (
            prices == "auto" and preview is None and state["trial"]["step_down"]
        )
        picks = checkin_account.buy_plan(
            chart,
            account,
            method,
            model,
            preview,
            sizing=sizing,
            seconds=times["buy"] * HOUR,
            skip_cheap=skip_cheap,
        )
        spent = sum(row.cost for row in picks)
        return (
            data
            | state
            | dict(
                picks=picks,
                spent=spent,
                skip_cheap=skip_cheap,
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


def _eligible(page):
    if (
        page.get("expires")
        and not page["skip_cheap"]
        and page["layout"] == "twice"
        and page["method"] == DEFAULT
        and page["sizing"] == "spare"
        and page["trial"]["can_save"]
    ):
        return checkin_trial.suggestions(page["picks"])
    return ()


def _same_origin(request):
    origin = request.headers.getlist("origin")
    site = request.headers.get("sec-fetch-site")
    # A local HTTPS reverse proxy can terminate TLS before the private HTTP service.
    direct = origin == [f"{request.url.scheme}://{request.url.netloc}"]
    proxy = site == "same-origin" and origin == [f"https://{request.url.netloc}"]
    if site == "cross-site" or not (direct or proxy):
        raise HTTPException(403, "Use this account's Check-ins page.")


def register(app, cfg, clock, templates, healthy):
    charts = checkin_market.Charts()
    # Each account app has its own secret. Switching accounts or restarting invalidates forms.
    secret = secrets.token_bytes(32)

    def proof(action, version, expires, deadline=None, terms=()):
        payload = json.dumps([action, version, expires, deadline, terms]).encode()
        return hmac.digest(secret, payload, "sha256").hex()

    def save_proof(page, expires):
        return proof(
            "save", page["trial"]["version"], expires, page["times"]["close"], _eligible(page)
        )

    def stale():
        return HTMLResponse(
            "No trial data changed. The plan expired or changed. "
            '<a href="/check-ins">Refresh Check-ins</a> and try again.',
            status_code=409,
            headers=HEADERS,
        )

    @app.post("/check-ins/trial/{action}", include_in_schema=False)
    def trial_action(
        request: Request,
        action: str,
        expires: int = Form(...),
        token: str = Form(..., max_length=64),
    ):
        nonlocal secret
        _same_origin(request)
        now = int(clock())
        if not now < expires <= now + checkin_trial.MAX_AGE:
            return stale()
        if action == "save":
            # Never accept item, price or quantity from a form. Rebuild the live board.
            page = plan(cfg, clock, charts, healthy, "twice", DEFAULT, None, "spare")
            terms = _eligible(page)
            if not terms or not hmac.compare_digest(
                token.encode(), save_proof(page, expires).encode()
            ):
                return stale()
            with closing(db.account_connection(cfg)) as conn:
                saved = checkin_trial.save(
                    conn,
                    int(clock()),
                    min(page["expires"], expires),
                    page["times"]["close"],
                    terms,
                    page["trial"]["version"],
                )
            if not saved:
                return stale()
            destination = "/check-ins#offers"
        elif action == "clear":
            with closing(db.account_connection(cfg)) as conn:
                version = checkin_trial.view(conn, now)["version"]
                expected = proof("clear", version, expires)
                if not hmac.compare_digest(token.encode(), expected.encode()):
                    return stale()
                if not checkin_trial.clear(conn, version):
                    return stale()
            # A pre-clear form from an empty trial must never be able to recreate it.
            secret = secrets.token_bytes(32)
            destination = "/check-ins"
        else:
            raise HTTPException(404, "Unknown trial action")
        return RedirectResponse(destination, status_code=303, headers=HEADERS)

    @app.get("/check-ins", response_class=HTMLResponse, include_in_schema=False)
    def check_ins(
        request: Request,
        layout: str = "twice",
        method: str = DEFAULT,
        preview: str = "",
        sizing: str = "spare",
        prices: str = "auto",
    ):
        if (
            layout not in SCHEDULES
            or method not in METHODS
            or sizing not in SIZES
            or prices not in PRICES
        ):
            raise HTTPException(422, "Choose a schedule and ranking from the list.")
        try:
            if len(preview) > 32:
                raise ValueError
            amount = settings.parse_gp(preview) if preview else None
        except ValueError as exc:
            raise HTTPException(422, "Use a positive GP amount such as 14m.") from exc
        page = plan(cfg, clock, charts, healthy, layout, method, amount, sizing, prices)
        if page.get("error") and amount is None:
            # Market data is independent of historical placements. The pause still blocks bids.
            with suppress(sqlite3.Error), closing(db.account_connection(cfg)) as conn:
                conn.execute("PRAGMA query_only=ON")
                conn.execute("BEGIN")
                page["trial"] = checkin_trial.view(conn, page["now"])
                page["target"] = dict(event_log_current=ge_events.active(conn))
        headers = HEADERS
        if trial := page.get("trial"):
            headers = HEADERS | {"Referrer-Policy": "same-origin"}
            if trial.get("plans") or trial["invalid"]:
                clear_expiry = page["now"] + checkin_trial.MAX_AGE
                page["clear_expiry"] = clear_expiry
                page["clear_token"] = proof("clear", trial["version"], clear_expiry)
            if terms := _eligible(page):
                page["track_count"] = len(terms)
                # A newer Bridge snapshot can extend the cash display. Never extend the
                # expiry of a previously registered bid without an explicit new save.
                expiry = page["expires"]
                page["expires"] = min(expiry, *(trial["active"].get(t, expiry) for t in terms))
                if set(terms) - trial["active"].keys():
                    page["save_token"] = save_proof(page, page["expires"])
        return templates.TemplateResponse(
            request,
            "checkins.html",
            page,
            headers=headers,
            status_code=503 if page.get("error") else 200,
        )
