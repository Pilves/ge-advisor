"""Public frontend. One existing market ingester, fixed account files and cookie-gated dispatch."""

import asyncio
import fcntl
import hashlib
import logging
import math
import os
import re
import shutil
import sqlite3
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass, field, replace
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.requests import Request
from starlette.responses import (
    FileResponse,
    JSONResponse,
    RedirectResponse,
    Response,
    StreamingResponse,
)

from ge_advisor import db, storage_split
from ge_advisor.accounts import DEVICE_COOKIE, AccessError, Registry, registry_path
from ge_advisor.config import Config
from ge_advisor.web import account_access, render_cache
from ge_advisor.web.app import WEB_DIR, create_app, health
from ge_advisor.web.cockpit import SECTIONS
from ge_advisor.web.public_ledger import LedgerWorkers
from ge_advisor.web.public_stream import account_messages

log = logging.getLogger(__name__)
SECTION_PATHS = {f"/flip/section/{name}": name for name in SECTIONS}

PUBLIC_RENDER = render_cache.Policy(max_age_s=60, wait_s=0.15, hot_s=30, poll_s=1.0)
MAX_UPLOAD = 4 * 1024 * 1024
BODY_TIMEOUT_S = 60
# Summing every visitor store costs about 11 ms per 2,000 accounts, so uploads reuse a total up
# to a second old: the budget can be overshot by about a second of writes. Signup measures afresh.
USAGE_TTL_S = 1
STORE_FULL = "This account has reached its storage limit, so new game data is not being saved."
SERVER_FULL = (
    "The server is short of storage space, so new game data is not being saved. "
    "Saving resumes once space is freed."
)
SIGNUP_FULL = "New accounts are paused while the server is short of storage space. Try again later."
COLLECTOR_PATHS = frozenset(
    {
        "/integration/ge-bridge",
        "/integration/ge-bridge-events",
        "/integration/ge-bridge-events/cursor",
        "/integration/collector",
        "/integration/flipping-utilities",
        "/integration/bank-memory",
    }
)


def account_config(cfg: Config, store: str) -> Config:
    if store == "default":
        return cfg
    if not re.fullmatch("[0-9a-f]{32}", store):
        raise ValueError("Invalid registry store")
    root = db.account_path(cfg).parent / "visitors"
    return replace(cfg, accounts_dir=root / store)


def checkins_enabled(cfg: Config, store: str) -> bool:
    """Opt in a single authenticated account, never select another account's data."""
    if cfg.checkin_dir is None:
        return False
    fingerprint = hashlib.sha256(("check-ins/v1/" + store).encode()).hexdigest()
    try:
        return (cfg.checkin_dir / "accounts" / fingerprint).is_file()
    except OSError:
        return False


def _store_bytes(folder) -> int:
    total = 0
    for name in ("default.db", "default.db-wal"):
        try:
            total += os.stat(os.path.join(folder, name)).st_size
        except FileNotFoundError:
            pass
    return total


def visitor_bytes(cfg: Config) -> int:
    """All visitor stores together, with their write-ahead logs."""
    try:
        with os.scandir(db.account_path(cfg).parent / "visitors") as entries:
            return sum(_store_bytes(e.path) for e in entries if e.is_dir(follow_symlinks=False))
    except FileNotFoundError:
        return 0


def short_of_space(cfg: Config, used: int) -> bool:
    free = shutil.disk_usage(db.account_path(cfg).parent).free
    return free < cfg.min_free_disk_bytes or used >= cfg.visitor_budget_bytes


def provision(cfg: Config, store: str) -> None:
    """Create a fresh visitor exclusively during enrollment."""
    if store == "default":
        raise ValueError("Historical account must already exist")
    private = account_config(cfg, store)
    folder = private.accounts_dir
    folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if short_of_space(cfg, visitor_bytes(cfg)):
        raise AccessError(SIGNUP_FULL, 507)
    folder.mkdir(mode=0o700)
    path = db.account_path(private)
    try:
        path.touch(mode=0o600, exist_ok=False)
        storage_split._new_account(None, path, False)
        with closing(db._open_file(path)) as account:
            account.execute("PRAGMA journal_mode=WAL")
        with closing(db.account_connection(private)):
            pass
    except BaseException:
        # This invocation exclusively created this directory.
        for suffix in ("", "-wal", "-shm", "-journal"):
            Path(str(path) + suffix).unlink(missing_ok=True)
        folder.rmdir()
        raise


def _erase_visitor(cfg: Config, registry: Registry, store: str) -> None:
    if store == "default":
        raise ValueError("Cannot erase the historical account")
    folder = account_config(cfg, store).accounts_dir
    market = cfg.db_path.resolve()
    with market.with_name(market.name + ".split.lock").open("rb") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        if folder.exists():
            shutil.rmtree(folder)
            storage_split._directory_sync(folder.parent)
        registry.finish_deletion(store)


def _busy() -> JSONResponse:
    return JSONResponse({"detail": "Busy; retry shortly"}, 429, headers={"Retry-After": "2"})


class LogLimit(logging.Filter):
    """At most one record per key and window; the next one admitted says how many were held
    back. Visitors can repeat a request far faster than the log should grow."""

    def __init__(self, clock=time.monotonic, window_s=60):
        super().__init__()
        self.clock, self.window_s = clock, window_s
        self.seen = {}
        self.lock = threading.Lock()

    def admit(self, key) -> int | None:
        """None: drop this record. Otherwise the number held back since the last one."""
        now = self.clock()
        with self.lock:
            if len(self.seen) > 4096:
                self.seen = {k: v for k, v in self.seen.items() if now - v[0] < self.window_s}
            at, held = self.seen.get(key, (None, 0))
            if at is not None and now - at < self.window_s:
                self.seen[key] = (at, held + 1)
                return None
            self.seen[key] = (now, 0)
            return held

    def filter(self, record):
        # Each kind of unhandled error keeps its own first traceback.
        error = record.exc_info[0] if record.exc_info else None
        held = self.admit((record.name, record.msg, error))
        if held:
            record.fields = {**getattr(record, "fields", {}), "suppressed": held}
        return held is not None


class Boundary:
    """Enforce one origin and a body limit before dispatch."""

    def __init__(self, app, origin, max_requests):
        self.app = app
        self.origin = origin
        self.host = urlsplit(origin).netloc
        self.max_requests = max_requests
        self.bodies = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        if scope["method"] in ("GET", "HEAD", "OPTIONS"):
            return await self._dispatch(scope, receive, send)
        # This single event loop admits immediately or declines before reading a body. Keep the
        # slot until the downstream handler releases the request, including on cancellation.
        if self.bodies >= self.max_requests:
            return await _busy()(scope, receive, send)
        self.bodies += 1
        try:
            return await self._dispatch(scope, receive, send)
        finally:
            self.bodies -= 1

    async def _dispatch(self, scope, receive, send):
        headers = Headers(scope=scope)
        method, path = scope["method"], scope["path"]
        if path != "/healthz" and headers.getlist("host") != [self.host]:
            return await JSONResponse({"detail": "Unknown host"}, 400)(scope, receive, send)
        if method not in ("GET", "HEAD", "OPTIONS"):
            bearer = path in COLLECTOR_PATHS and headers.get("authorization", "").startswith(
                "Bearer "
            )
            origins = headers.getlist("origin")
            if (origins != [self.origin] and not (bearer and not origins)) or headers.get(
                "sec-fetch-site"
            ) == "cross-site":
                return await JSONResponse({"detail": "Same-origin request required"}, 403)(
                    scope, receive, send
                )
            # Bound chunked requests too. Handlers receive only complete uploads.
            limit = account_access.MAX_BODY if path.startswith("/access/") else MAX_UPLOAD
            size = 0
            body = bytearray()
            try:
                # A single deadline for the complete upload, including chunked requests.
                async with asyncio.timeout(BODY_TIMEOUT_S):
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        part = message.get("body", b"")
                        size += len(part)
                        if size > limit:
                            return await JSONResponse({"detail": "Upload too large"}, 413)(
                                scope, receive, send
                            )
                        body.extend(part)
                        if not message.get("more_body"):
                            break
            except TimeoutError:
                return await JSONResponse({"detail": "Upload timed out; retry"}, 408)(
                    scope, receive, send
                )
            original = receive

            async def replay():
                nonlocal body
                if body is not None:
                    data, body = bytes(body), None
                    return {"type": "http.request", "body": data}
                return await original()

            receive = replay

        async def private_response(message):
            if message["type"] == "http.response.start":
                h = MutableHeaders(scope=message)
                h["cache-control"] = "private, no-store"
                # Native form POSTs need their Origin. Access pages set their own stricter policy.
                h.setdefault("referrer-policy", "same-origin")
                h["x-content-type-options"] = "nosniff"
                h["x-frame-options"] = "DENY"
            await send(message)

        scope = dict(scope, scheme=urlsplit(self.origin).scheme)
        return await self.app(scope, receive, private_response)


@dataclass
class Active:
    app: FastAPI
    cfg: Config
    ready: asyncio.Task | None = None
    last_used: float = 0
    requests: int = 0
    streams: int = 0
    # Retired to make room: its live streams end and the pages reconnect.
    retired: bool = False
    drained: asyncio.Event = field(default_factory=asyncio.Event)


def _activate(entry: Active, now: int) -> None:
    # Only the private collector may initialize/upgrade the shared market. On this path a
    # missing private store must fail closed, including after a restore or rollout.
    with closing(db._open_file(db.account_path(entry.cfg))) as conn:
        if conn.execute("PRAGMA application_id").fetchone()[0] != db.ACCOUNT_ID:
            raise ValueError("Invalid private store")
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            storage_split._numbered(conn, "account")
    with closing(db.account_connection(entry.cfg)) as conn:
        entry.app.state.refresh_event_ledger(conn, now=now)
    cache = entry.app.state.render_cache
    cache.start(entry.cfg)
    cache.prime()


async def _stop(entry):
    if entry.ready is not None:
        await asyncio.gather(entry.ready, return_exceptions=True)
    await asyncio.to_thread(entry.app.state.render_cache.stop, wait=True)


def create_public_app(
    cfg: Config,
    *,
    registry=None,
    origin=None,
    clock=time.time,
    max_active=None,
    max_requests=12,
    max_streams=None,
    active_ttl=300,
    render_policy=PUBLIC_RENDER,
) -> FastAPI:
    origin = (origin or os.environ.get("GE_PUBLIC_ORIGIN", "https://flipping.example")).rstrip("/")
    max_active = max_active or cfg.public_active_accounts
    # Room for about two open pages per loaded account; each stream holds about a dozen files.
    max_streams = max_streams or 2 * max_active
    url = urlsplit(origin)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username
        or url.password
        or url.path
        or url.query
        or url.fragment
    ):
        raise ValueError("GE_PUBLIC_ORIGIN must be an HTTPS origin")
    if registry is None:
        registry = Registry(
            registry_path(cfg),
            provision=lambda store: provision(cfg, store),
        )
    ledger_workers = LedgerWorkers()
    active = OrderedDict()
    stopping = {}
    deleting = {}

    def retire(store, entry):
        entry.retired = True

        async def stop():
            if entry.requests or entry.streams:
                await entry.drained.wait()
            await _stop(entry)

        task = asyncio.create_task(stop())
        stopping[task] = store

        def finished(task):
            stopping.pop(task, None)
            if not task.cancelled() and (error := task.exception()):
                log.warning("account_stop_failed", exc_info=error)

        task.add_done_callback(finished)
        return task

    async def delete_account(device):
        store = await run_in_threadpool(registry.device, device)
        if store is None:
            raise AccessError("Connect this browser first.", 401)
        if store == "default":
            raise AccessError("The historical account cannot be deleted here.", 403)
        if store in deleting:
            raise AccessError("Account deletion is in progress.", 409)

        async def remove():
            try:
                if entry := active.pop(store, None):
                    retire(store, entry)
                await asyncio.gather(*(task for task, key in stopping.items() if key == store))
                await run_in_threadpool(registry.delete_visitor, device, store)
                await run_in_threadpool(_erase_visitor, cfg, registry, store)
            finally:
                deleting.pop(store, None)

        # A disconnected browser cannot interrupt an accepted deletion.
        deleting[store] = task = asyncio.create_task(remove())
        await asyncio.shield(task)

    section_log = LogLimit(clock)
    # The server's own warnings (an Upgrade header, a malformed request, an unhandled error)
    # can be provoked without an account.
    server_log = LogLimit(clock)

    async def expire_idle():
        while True:
            await asyncio.sleep(min(active_ttl, 30))
            cutoff = time.monotonic() - active_ttl
            expired = [
                k
                for k, a in active.items()
                if not (a.streams or a.requests) and a.last_used < cutoff
            ]
            for key in expired:
                old = active.get(key)
                if old and not (old.streams or old.requests) and old.last_used < cutoff:
                    del active[key]
                    retire(key, old)

    @asynccontextmanager
    async def lifespan(app):
        with closing(db.market_connection(cfg, readonly=True)):
            pass
        visitors = db.account_path(cfg).parent / "visitors"
        if not registry.path.exists() and any(visitors.glob("*/default.db")):
            raise ValueError("Missing registry for existing visitor accounts")
        await run_in_threadpool(registry.initialize)
        for store in await run_in_threadpool(registry.pending_deletions):
            await run_in_threadpool(_erase_visitor, cfg, registry, store)
        expiry = asyncio.create_task(expire_idle())
        logging.getLogger("uvicorn.error").addFilter(server_log)
        try:
            yield
        finally:
            logging.getLogger("uvicorn.error").removeFilter(server_log)
            expiry.cancel()
            await asyncio.gather(expiry, return_exceptions=True)
            await asyncio.gather(*deleting.values(), return_exceptions=True)
            await asyncio.gather(*(_stop(a) for a in active.values()), *stopping)
            active.clear()
            await asyncio.to_thread(ledger_workers.close)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(Boundary, origin=origin, max_requests=max_requests)
    account_access.add_routes(
        app, registry, cfg.client_address_header, delete_account=delete_account
    )

    @app.get("/static/account-access.js")
    def onboarding_js():
        return FileResponse(WEB_DIR / "static" / "account-access.js", media_type="text/javascript")

    @app.get("/healthz")
    def public_health():
        with closing(db.market_connection(cfg, readonly=True)) as conn:
            ok, detail = health(conn, clock(), cfg)
        # Upstream exception text can include a host path or operator configuration. Keep
        # detailed diagnostics on the loopback private service while publishing freshness.
        for endpoint in detail["endpoints"].values():
            endpoint.pop("last_error", None)
        return JSONResponse(detail, status_code=200 if ok else 503)

    usage = [-math.inf, 0]  # when all visitor stores were last summed, and the total

    def upload_refusal(file: Path) -> str | None:
        if _store_bytes(file.parent) >= cfg.visitor_store_bytes:
            return STORE_FULL
        now = time.monotonic()
        if now - usage[0] > USAGE_TTL_S:
            usage[:] = [now, visitor_bytes(cfg)]
        return SERVER_FULL if short_of_space(cfg, usage[1]) else None

    def with_renewed_cookie(send, session):
        cookie = Response()
        account_access.set_device_cookie(cookie, session)

        async def renewed(message):
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).append("set-cookie", cookie.headers["set-cookie"])
            await send(message)

        return renewed

    def log_failures(send, store, section):
        async def logged(message):
            if message["type"] == "http.response.start" and message["status"] >= 400:
                held = section_log.admit((store, section))
                if held is not None:
                    fields = {"section": section, "status": message["status"]}
                    if held:
                        fields["suppressed"] = held
                    log.info("cockpit_refresh_failed", extra={"fields": fields})
            await send(message)

        return logged

    # Mount last: new private endpoints automatically inherit this gate.
    async def dispatch(scope, receive, send):
        if scope["type"] != "http":
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            return
        req = Request(scope)
        path = scope["path"]
        auth = req.headers.getlist("authorization")
        cookie = req.cookies.get(DEVICE_COOKIE)
        store = None
        if auth:
            if (
                len(auth) == 1
                and not cookie
                and path in COLLECTOR_PATHS
                and auth[0].startswith("Bearer ")
            ):
                store = await run_in_threadpool(registry.collector, auth[0][7:])
        elif cookie:
            store, renewed = await run_in_threadpool(registry.use_device, cookie)
            if renewed:
                send = with_renewed_cookie(send, cookie)
        if not store:
            page = (
                req.method == "GET"
                and "hx-request" not in req.headers
                and not auth
                and (
                    path in ("/", "/flip", "/connect")
                    or "text/html" in req.headers.get("accept", "")
                )
            )
            result = (
                RedirectResponse("/access", status_code=303)
                if page
                else JSONResponse({"detail": "Connect a device"}, 401)
            )
            return await result(scope, receive, send)
        if req.method == "GET" and path in SECTION_PATHS:
            send = log_failures(send, store, SECTION_PATHS[path])
        if path.startswith("/integration/") and (not auth or "x-ge-folder" in req.headers):
            digests = req.headers.getlist("x-ge-folder")
            if len(digests) != 1 or not await run_in_threadpool(
                registry.matches, store, digests[0]
            ):
                return await JSONResponse({"detail": "Folder does not match this account"}, 403)(
                    scope, receive, send
                )
        scope = dict(scope, state={**scope.get("state", {}), "public_accounts": True})
        # Starlette retains the outer router on mounted requests. The existing templates
        # resolve their static URLs through the selected private router.
        scope.pop("router", None)
        if store in deleting:
            return await JSONResponse({"detail": "Account deletion is in progress"}, 409)(
                scope, receive, send
            )
        stream = path == "/flip/stream"
        total = sum(a.streams if stream else a.requests for a in active.values())
        entry = active.get(store)
        if total >= (max_streams if stream else max_requests) or (
            entry and (entry.streams >= 4 if stream else entry.requests >= 8)
        ):
            return await _busy()(scope, receive, send)
        if entry is None:
            if len(active) >= max_active:
                # Prefer an account nobody is looking at; otherwise end the least recently used
                # account's live streams (its pages reconnect) rather than refuse this one.
                oldest = next(
                    (k for k, a in active.items() if a.streams == a.requests == 0),
                    next((k for k, a in active.items() if a.requests == 0), None),
                )
                if oldest is None:
                    return await _busy()(scope, receive, send)
                retire(oldest, active.pop(oldest))
            selected = account_config(cfg, store)
            # The child owns its Pulse and bounded render cache. Only active visitors have
            # workers; the shared market ingester continues in the original private service.
            entry = active[store] = Active(
                create_app(
                    selected,
                    run_ingest=False,
                    allow_checkins=checkins_enabled(cfg, store),
                    clock=clock,
                    render_policy=render_policy,
                ),
                selected,
            )

            entry.app.state.refresh_event_ledger = ledger_workers.for_account(
                selected, lambda: _store_bytes(db.account_path(selected).parent)
            )

            async def start():
                await asyncio.to_thread(_activate, entry, int(clock()))

            entry.ready = asyncio.create_task(start())
        active.move_to_end(store)
        if stream:
            entry.streams += 1
        else:
            entry.requests += 1
        try:
            try:
                await asyncio.shield(entry.ready)
            except (OSError, sqlite3.Error, ValueError):
                if active.get(store) is entry:
                    del active[store]
                return await JSONResponse({"detail": "Account store unavailable"}, 503)(
                    scope, receive, send
                )
            file = db.account_path(entry.cfg)
            if not file.is_file():
                return await JSONResponse({"detail": "Account store unavailable"}, 503)(
                    scope, receive, send
                )
            if store != "default" and req.method == "POST" and path in COLLECTOR_PATHS:
                refusal = await run_in_threadpool(upload_refusal, file)
                if refusal:
                    return await JSONResponse({"detail": refusal}, 507)(scope, receive, send)
            if stream:
                response = StreamingResponse(
                    account_messages(
                        entry.cfg,
                        entry.app.state.pulse,
                        lambda: registry.device(cookie) == store,
                        clock=clock,
                        live=lambda: not entry.retired,
                    ),
                    media_type="text/event-stream",
                    headers={"X-Accel-Buffering": "no"},
                )
                return await response(scope, receive, send)
            return await entry.app(scope, receive, send)
        finally:
            entry.last_used = time.monotonic()
            if stream:
                entry.streams -= 1
            else:
                entry.requests -= 1
            if entry.retired and not (entry.streams or entry.requests):
                entry.drained.set()

    app.mount("/", dispatch)
    return app
