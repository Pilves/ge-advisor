"""/flip/stream: server-sent events that tell an open page when data arrived, so it refreshes at
once instead of on its next timer tick.

Each message is `event: sync` with the topics that moved as data: ["bridge", "link", "prices"]
(see pulse.TOPICS). A burst (a fill writes several events within a second) becomes one message:
after the first arrival the stream waits DEBOUNCE_S for the rest. `event: ping` every PING_S lets
the page tell a live stream from one a sleeping phone or a dropped network has silently cut.
"""

import asyncio
import json
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from ge_advisor.pulse import Pulse

DEBOUNCE_S = 1.0
PING_S = 15.0
RETRY_MS = 3000


async def messages(
    pulse: Pulse, *, debounce_s: float = DEBOUNCE_S, ping_s: float = PING_S
) -> AsyncIterator[str]:
    sub = pulse.subscribe()
    try:
        yield f"retry: {RETRY_MS}\n\n"
        while True:
            try:
                await asyncio.wait_for(sub.wake.wait(), ping_s)
            except TimeoutError:
                yield "event: ping\ndata: \n\n"
                continue
            await asyncio.sleep(debounce_s)
            topics = pulse.take(sub)
            if topics:
                yield f"event: sync\ndata: {json.dumps(sorted(topics))}\n\n"
    finally:
        pulse.unsubscribe(sub)


def register(app: FastAPI, pulse: Pulse) -> None:
    @app.get("/flip/stream", include_in_schema=False)
    async def flip_stream() -> StreamingResponse:
        return StreamingResponse(
            messages(pulse),
            media_type="text/event-stream",
            # No caching or buffering by anything between here and the browser.
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )
