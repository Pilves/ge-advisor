"""Integration endpoints for GE Bridge's event log: the collector reads the cursor, then posts the
lines after it (ge_events). The collector also reports how it is doing (`/collector`), which is
how the app knows whether the follow stream is up and the timer must stand by."""

from collections.abc import Callable
from contextlib import closing

from fastapi import Depends, FastAPI, HTTPException, Request

from ge_advisor import db, ge_events
from ge_advisor.config import Config
from ge_advisor.pulse import Pulse
from ge_advisor.web.trade_log import require_htmx

MAX_ERROR = 100


def _reader(request: Request) -> str | None:
    """The browser's name for its own position in its PC's log (connect.js), if it sent one."""
    reader = request.headers.get("x-ge-reader")
    try:
        ge_events.check_reader(reader)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return reader


def register(app: FastAPI, cfg: Config, clock: Callable[[], float], pulse: Pulse) -> None:
    htmx_only = [Depends(require_htmx)]

    @app.get("/integration/ge-bridge-events/cursor", dependencies=htmx_only)
    def events_cursor(request: Request) -> dict:
        reader = _reader(request)
        with closing(db.account_connection(cfg)) as conn:
            # `stream`: the follow stream is up, so the timer leaves GE Bridge to it.
            return ge_events.cursor(conn, reader) | {"stream": pulse.link_up("stream", clock())}

    @app.post("/integration/ge-bridge-events", dependencies=htmx_only)
    def events_update(payload: dict, request: Request) -> dict:
        reader = _reader(request)
        now = int(clock())
        with closing(db.account_connection(cfg)) as conn:
            try:
                result = ge_events.save(
                    conn,
                    payload,
                    now,
                    refresh_ledger=getattr(app.state, "refresh_event_ledger", None),
                    reader=reader,
                )
            except (TypeError, ValueError) as e:
                raise HTTPException(422, str(e)) from e
        pulse.record("events", now, changed=result["inserted"] > 0)
        return {"ok": True} | result

    @app.post("/integration/collector", dependencies=htmx_only)
    def collector_report(payload: dict) -> dict:
        """{"mode": "stream" | "timer", "ok", "read" (the game PC was read), "error" (a short
        reason or null), "every" (its period in seconds), optional "since" (the stream session's
        start)}. Kept in memory: a restarted app learns it again within one period."""
        keys = {"mode", "ok", "read", "error", "every"}
        if not isinstance(payload, dict) or not keys <= set(payload) <= keys | {"since"}:
            raise HTTPException(422, "invalid collector report")
        error, since, every = payload["error"], payload.get("since"), payload["every"]
        if (
            payload["mode"] not in ("stream", "timer")
            or type(payload["ok"]) is not bool
            or type(payload["read"]) is not bool
            or not (error is None or (isinstance(error, str) and len(error) <= MAX_ERROR))
            or type(every) is not int
            or not 1 <= every <= 3600
            or not (since is None or (type(since) is int and 0 <= since <= clock() + 60))
        ):
            raise HTTPException(422, "invalid collector report")
        pulse.report(
            payload["mode"],
            int(clock()),
            ok=payload["ok"],
            every=every,
            read=payload["read"],
            since=since,
            error=error,
        )
        return {"ok": True}
