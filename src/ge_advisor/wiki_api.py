"""Client and parsers for the OSRS Wiki real-time prices API.

Shapes, timestamp semantics and error formats come from recon (`recon/API_FINDINGS.md`). The
recorded responses in `tests/fixtures/api/` are the ground truth the parsers are tested against.
"""

import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal, NamedTuple, NoReturn, Self

import httpx

Period = Literal["5m", "1h"]
Lookback = Literal["6h", "24h", "7d", "30d", "6m", "1y"]

_PERIOD_S = {"5m": 300, "1h": 3600}


class LatestRow(NamedTuple):
    item_id: int
    high: int | None
    high_time: int | None
    low: int | None
    low_time: int | None


class BucketRow(NamedTuple):
    item_id: int
    avg_high: float | None
    high_vol: int
    avg_low: float | None
    low_vol: int


class ItemRow(NamedTuple):
    item_id: int
    name: str
    members: bool
    buy_limit: int | None
    lowalch: int | None
    highalch: int | None
    value: int | None
    icon: str | None = None  # the wiki's image file name, e.g. "Abyssal whip.png"


class WikiAPIError(Exception):
    """Error status, unreachable API, or a payload whose shape doesn't match recon."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        url: str | None = None,
        body_snippet: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.url = url
        self.body_snippet = body_snippet


# Payloads are checked, never coerced: if the API changes shape, ingest has to stop loudly
# instead of writing plausible-looking wrong numbers into the DB.


def _fail(where: str, expected: str, value: object) -> NoReturn:
    raise WikiAPIError(f"{where}: expected {expected}, got {value!r:.120}")


def _dict(v: Any, where: str) -> dict:
    if not isinstance(v, dict):
        _fail(where, "an object", v)
    return v


def _list(v: Any, where: str) -> list:
    if not isinstance(v, list):
        _fail(where, "a list", v)
    return v


def _str(v: Any, where: str) -> str:
    if not isinstance(v, str):
        _fail(where, "a string", v)
    return v


def _bool(v: Any, where: str) -> bool:
    if not isinstance(v, bool):
        _fail(where, "a boolean", v)
    return v


def _int(v: Any, where: str) -> int:
    # `type() is int` because bool subclasses int, and JSON `true` must not pass as 1.
    if type(v) is not int:
        _fail(where, "an integer", v)
    if not -(2**63) <= v < 2**63:
        _fail(where, "an integer within the database range", v)
    return v


def _opt_int(v: Any, where: str) -> int | None:
    return None if v is None else _int(v, where)


def _positive_int(v: Any, where: str) -> int:
    if _int(v, where) <= 0:
        _fail(where, "a positive integer", v)
    return v


def _opt_price(v: Any, where: str) -> int | None:
    return None if v is None else _positive_int(v, where)


def _opt_nonnegative_int(v: Any, where: str) -> int | None:
    return None if v is None else _volume(v, where)


def _volume(v: Any, where: str) -> int:
    if _int(v, where) < 0:
        _fail(where, "a non-negative volume", v)
    return v


def _opt_avg(v: Any, where: str) -> float | None:
    if v is None:
        return None
    # Averages are JSON ints (all pre-2026-09-30T07:35Z data) or floats with up to 2 decimals.
    # Callers get one type; the 2**53 bound keeps int -> float exact (and far above any GE
    # price), and json.loads accepts NaN/Infinity, so those are rejected explicitly.
    if (type(v) is int and 1 <= v <= 2**53) or (
        type(v) is float and math.isfinite(v) and 1 <= v <= 2**53
    ):
        return float(v)
    _fail(where, "a finite price from 1 to 2**53 or null", v)


def _field[T](obj: Any, key: str, where: str, check: Callable[[Any, str], T]) -> T:
    obj = _dict(obj, where)
    if key not in obj:
        raise WikiAPIError(f"{where}: missing key {key!r}")
    return check(obj[key], f"{where}.{key}")


def _item_id(key: Any, where: str) -> int:
    if not (isinstance(key, str) and key.isascii() and key.isdigit()):
        _fail(where, "a numeric item id", key)
    return _positive_int(int(key), where)


def _bucket_row(item_id: int, rec: Any, where: str) -> BucketRow:
    row = BucketRow(
        item_id,
        _field(rec, "avgHighPrice", where, _opt_avg),
        _field(rec, "highPriceVolume", where, _volume),
        _field(rec, "avgLowPrice", where, _opt_avg),
        _field(rec, "lowPriceVolume", where, _volume),
    )
    # Recon: an average is null exactly when its volume is 0. A null average with trades behind
    # it means the API changed meaning, and inventing a price for it would be fabricating data.
    if (row.avg_high is None and row.high_vol) or (row.avg_low is None and row.low_vol):
        raise WikiAPIError(f"{where}: null average with non-zero volume: {rec!r}")
    if (row.avg_high is not None and not row.high_vol) or (
        row.avg_low is not None and not row.low_vol
    ):
        raise WikiAPIError(f"{where}: average with zero volume: {rec!r}")
    return row


def parse_latest(payload: dict) -> list[LatestRow]:
    """Parse `/latest`. Stale prints are kept: consumers judge age from the *_time fields."""
    rows = []
    for key, rec in _field(payload, "data", "/latest", _dict).items():
        where = f"/latest item {key}"
        row = LatestRow(
            _item_id(key, where),
            _field(rec, "high", where, _opt_price),
            _field(rec, "highTime", where, _opt_price),
            _field(rec, "low", where, _opt_price),
            _field(rec, "lowTime", where, _opt_price),
        )
        # Age checks downstream depend on every price having a time; recon saw them null together.
        if (row.high is None) != (row.high_time is None) or (row.low is None) != (
            row.low_time is None
        ):
            raise WikiAPIError(f"{where}: price and its time must be null together: {rec!r}")
        rows.append(row)
    return rows


def parse_bucket(payload: dict, expected_ts: int | None = None) -> tuple[int, list[BucketRow]]:
    """Parse `/5m` or `/1h`. Returns the bucket start timestamp and one row per traded item.

    An empty `data` is returned as-is: it means a future bucket, one before history starts, or
    one nobody traded in, and only the caller has the context to tell which.
    """
    ts = _field(payload, "timestamp", "bucket", _volume)
    if expected_ts is not None and ts != expected_ts:
        raise WikiAPIError(f"bucket: requested timestamp {expected_ts}, got {ts}")
    data = _field(payload, "data", f"bucket {ts}", _dict)
    return ts, [
        _bucket_row(_item_id(key, f"bucket {ts}"), rec, f"bucket {ts} item {key}")
        for key, rec in data.items()
    ]


def _opt_icon(v: Any) -> str | None:
    """A picture is decoration: an odd value means no picture, never a failed mapping."""
    if isinstance(v, str) and 0 < len(v) <= 200 and "/" not in v and "\\" not in v:
        return v
    return None


def parse_mapping(payload: list) -> list[ItemRow]:
    """Parse `/mapping`. `limit`, `lowalch`, `highalch`, `value`, `icon` are optional upstream."""
    rows = []
    for rec in _list(payload, "/mapping"):
        item_id = _field(rec, "id", "/mapping item", _positive_int)
        where = f"/mapping item {item_id}"
        rows.append(
            ItemRow(
                item_id,
                _field(rec, "name", where, _str),
                _field(rec, "members", where, _bool),
                _opt_nonnegative_int(rec.get("limit"), f"{where}.limit"),
                _opt_int(rec.get("lowalch"), f"{where}.lowalch"),
                _opt_int(rec.get("highalch"), f"{where}.highalch"),
                _opt_int(rec.get("value"), f"{where}.value"),
                _opt_icon(rec.get("icon")),
            )
        )
    return rows


def parse_timeseries(payload: dict) -> tuple[int, list[tuple[int, BucketRow]]]:
    """Parse `/timeseries` into `(timestep, [(timestamp, row), ...])`. For charts only."""
    item_id = _field(payload, "itemId", "/timeseries", _int)
    timestep = _field(payload, "timestep", "/timeseries", _int)
    points = []
    for rec in _field(payload, "data", "/timeseries", _list):
        ts = _field(rec, "timestamp", f"/timeseries {item_id} point", _int)
        points.append((ts, _bucket_row(item_id, rec, f"/timeseries {item_id} point {ts}")))
    return timestep, points


def _json(resp: httpx.Response) -> Any:
    try:
        return resp.json()
    except ValueError as e:
        url = str(resp.request.url)
        raise WikiAPIError(
            f"invalid JSON from {url}",
            status=resp.status_code,
            url=url,
            body_snippet=resp.text[:200],
        ) from e


def _status_error(resp: httpx.Response, url: str) -> WikiAPIError:
    status, snippet = resp.status_code, resp.text[:200]
    if status == 403:
        # Recon #9: Cloudflare blocks default library UAs with a 403 and a 1-byte body.
        msg = (
            f"HTTP 403 from {url}: the User-Agent is most likely blocked (a default or "
            "blocklisted library UA); set a descriptive GE_USER_AGENT"
        )
    elif status == 400:
        msg = f"HTTP 400 from {url}: {_api_error_text(resp) or snippet}"
    else:
        msg = f"HTTP {status} from {url}: {snippet!r}"
    return WikiAPIError(msg, status=status, url=url, body_snippet=snippet)


def _api_error_text(resp: httpx.Response) -> str | None:
    try:
        body = resp.json()
    except ValueError:
        return None
    return body.get("error") if isinstance(body, dict) else None


class WikiClient:
    """Async client for the prices API. Requests are serialised and optionally spaced out."""

    def __init__(
        self,
        base_url: str,
        user_agent: str,
        *,
        min_interval_s: float = 0.0,
        transport: httpx.AsyncBaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
        timeout_s: float = 30.0,
    ) -> None:
        # Without this, httpx would send its own default UA, which the API's Cloudflare blocks.
        if not (user_agent and user_agent.strip()):
            raise ValueError("user_agent must be a non-empty, descriptive string")
        self._http = httpx.AsyncClient(
            base_url=base_url,
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip"},
            transport=transport,
            timeout=timeout_s,
        )
        self._min_interval_s = min_interval_s
        self._clock = clock
        self._sleep = sleep
        self._lock = asyncio.Lock()
        self._last_start: float | None = None

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    async def latest(self) -> list[LatestRow]:
        return parse_latest(_json(await self._get("latest")))

    async def bucket(self, period: Period, ts: int | None = None) -> tuple[int, list[BucketRow]]:
        if period not in _PERIOD_S:
            raise ValueError(f"period must be '5m' or '1h', got {period!r}")
        # The API answers an unaligned timestamp with 400 instead of rounding it (recon §5).
        if ts is not None and ts % _PERIOD_S[period]:
            raise ValueError(f"{period} timestamp {ts} is not divisible by {_PERIOD_S[period]}")
        resp = await self._get(period, params=None if ts is None else {"timestamp": ts})
        return parse_bucket(_json(resp), expected_ts=ts)

    async def mapping(self, etag: str | None = None) -> tuple[list[ItemRow] | None, str | None]:
        """Returns `(None, etag)` when unchanged (304), else `(rows, response ETag)`."""
        resp = await self._get("mapping", etag=etag)
        if resp.status_code == 304:
            return None, etag
        return parse_mapping(_json(resp)), resp.headers.get("ETag")

    async def timeseries(
        self, item_id: int, lookback: Lookback
    ) -> tuple[int, list[tuple[int, BucketRow]]]:
        # Per-item endpoint: charts only. Ingest goes through the bulk endpoints.
        resp = await self._get("timeseries", params={"id": item_id, "lookback": lookback})
        return parse_timeseries(_json(resp))

    async def _get(
        self, path: str, *, params: dict | None = None, etag: str | None = None
    ) -> httpx.Response:
        # No retries here: retry and backoff policy belongs to the scheduler.
        headers = {"If-None-Match": etag} if etag else None
        request = self._http.build_request("GET", path, params=params, headers=headers)
        url = str(request.url)
        async with self._lock:
            # Spacing runs from the previous request's start, so the backfill's 1 request per 2 s
            # holds however long each response takes.
            if self._last_start is not None:
                wait = self._last_start + self._min_interval_s - self._clock()
                if wait > 0:
                    await self._sleep(wait)
            self._last_start = self._clock()
            try:
                resp = await self._http.send(request)
            except httpx.RequestError as e:
                raise WikiAPIError(f"GET {url} failed: {e!r}", url=url) from e
        if resp.is_success or (etag and resp.status_code == 304):
            return resp
        raise _status_error(resp, url)
