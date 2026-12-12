"""FastAPI app. The lifespan owns the ingest tasks and their DB connection; handlers read
through a connection of their own, per request (sqlite3 connections are per thread)."""

import asyncio
import math
import sqlite3
import time
from collections.abc import Callable
from contextlib import asynccontextmanager, closing
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import (
    http_exception_handler,
    request_validation_exception_handler,
)
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

from ge_advisor import (
    bid_test,
    calibration,
    conversion_alerts,
    db,
    freshness,
    ge_events,
    ignore_list,
    ingest,
    item_icons,
    ml_live,
    quality,
    reference_data,
    screener,
    settings,
    shadow_scores,
)
from ge_advisor.config import Config, load_config
from ge_advisor.pulse import Pulse
from ge_advisor.web import bridge_events, cockpit, item_navigation, render_cache, stream, trade_log
from ge_advisor.web import ignore as ignore_routes
from ge_advisor.web import market as market_routes
from ge_advisor.web.connect import register as register_connect
from ge_advisor.wiki_api import WikiClient

WEB_DIR = Path(__file__).parent


def fmt_gp(value: float | None) -> str:
    return "–" if value is None else f"{round(value):,}"


def fmt_num(value: float | str | None) -> str:
    """For the `numbers` expander: ints in full, other values to about three significant digits
    below 1 and to two decimals above."""
    if value is None:
        return "–"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return f"{value:,}"
    if not math.isfinite(value):
        return str(value)
    if value == 0 or abs(value) >= 1:
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return f"{value:.3g}"


def fmt_hours(hours: float | None) -> str:
    if hours is None:
        return "–"
    return f"{hours * 60:.0f} min" if hours < 1 else f"{hours:.1f} h"


def fmt_compact(value: float | None) -> str:
    """Short gp for dense places: 8.25M, 238K, 1.6K, 726. Three significant digits from 10K."""
    if value is None:
        return "–"
    sign, a = ("−" if value < 0 else ""), abs(value)

    def sig(x: float) -> str:
        return f"{x:.0f}" if x >= 100 else f"{x:.1f}" if x >= 10 else f"{x:.2f}"

    if a >= 1e9:
        return f"{sign}{sig(a / 1e9)}B"
    if a >= 1e6:
        return f"{sign}{sig(a / 1e6)}M"
    if a >= 1e4:
        return f"{sign}{sig(a / 1e3)}K"
    if a >= 1e3:
        return f"{sign}{a / 1e3:.1f}K"
    return f"{sign}{round(a)}"


def fmt_signed(value: float | None) -> str:
    if value is None:
        return "–"
    return ("+" if value > 0 else "") + fmt_compact(value)


def fmt_span(seconds: float | None) -> str:
    """Durations in whole minutes: 44 m, 1 h 12 m, 2 d 3 h."""
    if seconds is None:
        return "–"
    minutes = max(0, round(seconds / 60))
    if minutes < 60:
        return f"{max(1, minutes)} m"
    hours, minutes = divmod(minutes, 60)
    if hours < 48:
        return f"{hours} h {minutes} m" if minutes else f"{hours} h"
    days, hours = divmod(hours, 24)
    return f"{days} d {hours} h" if hours else f"{days} d"


def sibling_views(relative: screener.Relative, item_id: int) -> list[dict]:
    """The item page's "vs sibling" rows: per tested pair holding the item, from this item's side
    (negative z: cheap), its price and the sibling's (per dose where doses apply), the ratio now
    and its usual level, and a sparkline of the ratio over the window with the usual +- 2 sd."""
    items = {i.item_id: i for f in reference_data.load_item_families() for i in f.items}
    out = []
    for s in relative.spreads:
        pair = s.pair
        if item_id not in (pair.a, pair.b):
            continue
        sign, partner = (1, pair.b) if item_id == pair.a else (-1, pair.a)
        values = [None if v is None else sign * v for v in s.values]
        mean = None if s.mean is None else sign * s.mean
        own, other = relative.mids.get(item_id), relative.mids.get(partner)
        out.append(
            {
                "partner": items[partner],
                "per_dose": not pair.doses_a == pair.doses_b == 1,
                "own_price": None if own is None else own / items[item_id].doses,
                "partner_price": None if other is None else other / items[partner].doses,
                "z": None if s.z is None else sign * s.z,
                "ratio": None if values[-1] is None else math.exp(values[-1]),
                "usual": None if mean is None else math.exp(mean),
                "chart": ratio_chart(values, mean, s.sd),
            }
        )
    return out


def ratio_chart(values: list[float | None], mean: float | None, sd: float | None) -> dict:
    """SVG geometry (viewBox 240 x 60) for a log-ratio series: line segments between gaps, the
    mean and the mean +- 2 sd band. Empty with fewer than two values."""
    finite = [v for v in values if v is not None]
    if len(finite) < 2:
        return {}
    band = [] if mean is None or sd is None else [mean - 2 * sd, mean + 2 * sd]
    low, high = min(finite + band), max(finite + band)
    pad = (high - low) * 0.08 or 0.001
    low, high = low - pad, high + pad
    n = len(values)

    def x(i: int) -> float:
        return round(i / max(1, n - 1) * 240, 1)

    def y(v: float) -> float:
        return round(60 - (v - low) / (high - low) * 60, 1)

    segments, current = [], []
    for i, v in enumerate(values):
        if v is None:
            if len(current) > 1:
                segments.append(" ".join(current))
            current = []
        else:
            current.append(f"{x(i)},{y(v)}")
    if len(current) > 1:
        segments.append(" ".join(current))
    last = next((i for i in range(n - 1, -1, -1) if values[i] is not None), None)
    return {
        "segments": segments,
        "mean_y": None if mean is None else y(mean),
        "band": None if not band else (y(band[1]), y(band[0])),
        "last": None if last is None else (x(last), y(values[last])),
    }


def bucket_stale_after_s(period: str, cfg: Config) -> int:
    """Age of the newest fetched bucket above which ingest is behind. Just before the next fetch
    the newest bucket is two periods old plus the first-attempt delay."""
    return ingest.bucket_stale_after_s(period, cfg)


def health(conn: sqlite3.Connection, now: float, cfg: Config) -> tuple[bool, dict]:
    endpoints = {
        r["endpoint"]: {
            "last_ok_age_s": None if r["last_ok_at"] is None else round(now - r["last_ok_at"]),
            "last_error": r["last_error"],
        }
        for r in conn.execute("SELECT * FROM poll_state ORDER BY endpoint")
    }
    latest_age = endpoints.get("latest", {}).get("last_ok_age_s")
    latest_data_at = conn.execute("SELECT max(fetched_at) FROM latest").fetchone()[0]
    latest_data_age = None if latest_data_at is None else now - latest_data_at
    endpoints.setdefault("latest", {})["data_age_s"] = latest_data_age
    checks = {
        "latest": all(
            age is not None and 0 <= age <= 3 * cfg.latest_poll_s
            for age in (latest_age, latest_data_age)
        )
    }
    for period in ingest.PERIOD_S:
        newest = quality.newest_usable_bucket(conn, period, int(now), cfg)
        checks[period] = newest is not None and now - newest <= bucket_stale_after_s(period, cfg)
        endpoints.setdefault(period, {})["newest_bucket_age_s"] = (
            None if newest is None else round(now - newest)
        )
    ok = all(checks.values())
    return ok, {"ok": ok, "checks": checks, "endpoints": endpoints}


def create_app(
    cfg: Config | None = None,
    *,
    run_ingest: bool = True,
    allow_checkins: bool = True,
    clock: Callable[[], float] = time.time,
    render_policy: render_cache.Policy | None = None,
) -> FastAPI:
    """`render_policy`: how the cockpit's results are kept and served (render_cache.PRODUCTION
    in the app); without one every request computes its own."""
    cfg = cfg or load_config()
    templates = Jinja2Templates(directory=WEB_DIR / "templates")
    templates.env.filters["ts"] = lambda ts: quality.fmt_ts(ts, cfg.display_tz)
    templates.env.filters["age"] = quality.fmt_age
    templates.env.filters["gp"] = fmt_gp
    templates.env.filters["num"] = fmt_num
    templates.env.filters["hours"] = fmt_hours
    templates.env.filters["gpk"] = fmt_compact
    templates.env.filters["signed"] = fmt_signed
    templates.env.filters["span"] = fmt_span
    # {{ item_icon(item_id) }}: the wiki's picture URL for an item, or None.
    templates.env.globals["item_icon"] = item_icons.Icons(cfg)
    templates.env.globals["show_checkins"] = allow_checkins and cfg.checkin_dir is not None
    templates.env.globals["item_href"] = item_navigation.item_href
    templates.env.globals["flip_item_href"] = item_navigation.flip_item_href
    zone = ZoneInfo(cfg.display_tz)
    templates.env.filters["clock"] = lambda ts: datetime.fromtimestamp(ts, zone).strftime("%H:%M")
    templates.env.filters["clocks"] = lambda ts: datetime.fromtimestamp(ts, zone).strftime(
        "%H:%M:%S"
    )
    templates.env.filters["ago"] = freshness.fmt_ago
    # Every feed reports its arrivals here; pages listen on /flip/stream (pulse.py).
    pulse = Pulse()

    def compile_templates() -> None:
        # A template's first render compiles it (about a second for the cockpit's): do it before
        # the first page is asked for.
        for name in templates.env.list_templates(extensions=["html"]):
            templates.env.get_template(name)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        db.initialize_storage(cfg)
        with closing(db.account_connection(cfg)) as account:
            ge_events.refresh(account, now=int(clock()))
        conn = db.market_connection(cfg)
        client = None
        tasks: list[asyncio.Task] = []
        cache = app.state.render_cache
        try:
            await asyncio.to_thread(conversion_alerts.warm, cfg, int(clock()))
            cache.start(cfg, warm=compile_templates)
            if render_policy and render_policy.warm:
                await asyncio.to_thread(cache.settle)
            if run_ingest:
                client = WikiClient(
                    cfg.api_base, cfg.user_agent, min_interval_s=cfg.min_request_interval_s
                )
                tasks = ingest.start(
                    ingest.Ingest(
                        conn,
                        client,
                        cfg,
                        # On the render worker, in turn with its computations.
                        after_hourly=lambda: asyncio.wrap_future(
                            cache.run(cockpit.warm_hour_caches, cfg, int(clock()))
                        ),
                        pulse=pulse,
                    )
                )
            yield
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if client is not None:
                await client.aclose()
            await asyncio.to_thread(cache.stop)
            conn.close()

    app = FastAPI(title="ge-advisor", lifespan=lifespan)
    app.state.pulse = pulse

    @app.exception_handler(render_cache.StoreChangedError)
    async def changed_store(request: Request, exc: render_cache.StoreChangedError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=503)

    def wants_page(request: Request) -> bool:
        """A person following a link or typing an address, not htmx or a script."""
        return (
            request.method == "GET"
            and "hx-request" not in request.headers
            and "text/html" in request.headers.get("accept", "")
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> Response:
        """An error someone can read, with the way back; htmx and scripts keep the JSON."""
        if not wants_page(request):
            return await http_exception_handler(request, exc)
        return templates.TemplateResponse(
            request,
            "error.html",
            {"status": exc.status_code, "detail": exc.detail},
            status_code=exc.status_code,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def unreadable_address(request: Request, exc: RequestValidationError) -> Response:
        if not wants_page(request):
            return await request_validation_exception_handler(request, exc)
        return templates.TemplateResponse(
            request, "error.html", {"status": 422, "detail": None}, status_code=422
        )

    # Cockpit sections refresh every minute; their tables compress about tenfold.
    app.add_middleware(GZipMiddleware, minimum_size=2048)
    register_connect(app, templates)
    # Vendored htmx, its idiomorph extension and uPlot: the app has to work on the tailnet without
    # reaching a CDN.
    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")
    trade_log.register(app, cfg, clock, templates, pulse)
    market_routes.register(app, cfg, clock, templates)
    ignore_routes.register(app, cfg, clock, templates, pulse)
    cockpit.register(app, cfg, clock, templates, pulse, render_policy)
    if templates.env.globals["show_checkins"]:
        from ge_advisor.web import checkins

        checkins.register(app, cfg, clock, templates, health)
    bridge_events.register(app, cfg, clock, pulse)
    stream.register(app, pulse)

    @app.get("/items/{item_id:int}", response_class=HTMLResponse)
    def item_page(
        request: Request, item_id: int, mode: str = "session", back: str = ""
    ) -> HTMLResponse:
        if mode not in ("session", "overnight"):
            raise HTTPException(400, "unknown mode")
        now = int(clock())
        with closing(db.account_connection(cfg)) as conn, conn:
            conn.execute("BEGIN")
            info = conn.execute("SELECT name FROM items WHERE item_id = ?", (item_id,)).fetchone()
            if info is None:
                raise HTTPException(404, "unknown item")
            params = settings.load_params(mode)
            if mode == "session":
                ctx = cockpit.Cockpit(conn, now, cfg, {}).ctx
            else:
                ctx, _ = trade_log.plan_context(
                    conn, now, cfg, reference_data.load_tax_exempt(), params, mode=mode
                )
            candidates, screen_meta = screener.run_screen(conn, now, cfg, params, ctx, mode=mode)
            baseline = screener.load_baseline(conn, [item_id], now, cfg, params)[item_id]
            candidate = next((c for c in candidates if c.item_id == item_id), None)
            siblings = sibling_views(screener.relative_value(conn, now, cfg), item_id)
            watched = (
                conn.execute("SELECT 1 FROM watchlist WHERE item_id = ?", (item_id,)).fetchone()
                is not None
            )
            ignored = item_id in ignore_list.ids(conn)
        back_url, back_label, active_page = item_navigation.item_origin(back, mode)
        return templates.TemplateResponse(
            request,
            "item.html",
            {
                "name": info["name"],
                "candidate": candidate,
                "params": params,
                "baseline": baseline,
                "mode": mode,
                "active_page": active_page,
                "back_url": back_url,
                "back_label": back_label,
                "market_stale": screen_meta.get("stale", False),
                "watched": watched,
                "ignored": ignored,
                "item_id": item_id,
                "siblings": siblings,
                "tz": cfg.display_tz,
            },
        )

    @app.get("/calibration", response_class=HTMLResponse)
    def calibration_page(request: Request) -> HTMLResponse:
        now = int(clock())
        with closing(db.account_connection(cfg)) as conn:
            params = settings.load_params()
            _, summaries = calibration.capture_estimates(
                conn, now, cfg, *calibration.tier_priors(params)
            )
            test = bid_test.status(conn, now, params.bid_experiment)
            outcomes = bid_test.load(conn, now, cfg) if test["total"] else None
            shadow = shadow_scores.panel(conn, now)
            ml_record = ml_live.record(conn, now)
        return templates.TemplateResponse(
            request,
            "calibration.html",
            {
                "test": test,
                "outcomes": outcomes,
                "conclusions": bid_test.conclusions(outcomes) if outcomes else None,
                "bid_test": bid_test,
                "shadow": shadow,
                "ml_record": ml_record,
                "summaries": summaries,
                "kappa": params.kappa,
                "min_offers": calibration.CAPTURE_MIN_OFFERS,
                "prior_strength": calibration.CAPTURE_PRIOR_STRENGTH,
                "band_edges": calibration.BAND_EDGES,
            },
        )

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        with closing(db.market_connection(cfg, readonly=True)) as conn:
            ok, body = health(conn, clock(), cfg)
        return JSONResponse(body, status_code=200 if ok else 503)

    @app.get("/quality", response_class=HTMLResponse)
    def quality_page(request: Request) -> HTMLResponse:
        now = int(clock())
        with closing(db.account_connection(cfg)) as conn:
            report = quality.quality_report(conn, now, cfg)
            pipe = freshness.pipeline(conn, now, cfg, pulse)
        return templates.TemplateResponse(
            request,
            "quality.html",
            {"r": report, "p": pipe, "tz": cfg.display_tz},
        )

    return app
