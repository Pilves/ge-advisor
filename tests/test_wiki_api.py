"""wiki_api: parsers against the recorded recon fixtures, client against httpx.MockTransport.

Expected numbers are read from the fixtures and agree with recon/API_FINDINGS.md.
"""

import asyncio
import gzip
import json
from pathlib import Path

import httpx
import pytest

from ge_advisor.wiki_api import (
    BucketRow,
    ItemRow,
    LatestRow,
    WikiAPIError,
    WikiClient,
    parse_bucket,
    parse_latest,
    parse_mapping,
    parse_timeseries,
)

FIXTURES = Path(__file__).parent / "fixtures" / "api"
BASE_URL = "https://prices.runescape.wiki/api/v2/osrs"
UA = "ge-advisor test suite"
MAPPING_ETAG = 'W/"d3d4b-E6NEiEjalXpF4jOx7nYi1lgxw74"'  # recon #4 / #64


def load(name: str):
    with gzip.open(FIXTURES / name, "rt", encoding="utf-8") as f:
        return json.load(f)


def by_id(rows):
    return {r.item_id: r for r in rows}


# --- parsers ----------------------------------------------------------------------------


def test_parse_latest():
    rows = parse_latest(load("latest.json.gz"))
    items = by_id(rows)
    assert len(rows) == len(items) == 4558
    assert items[2] == LatestRow(2, 235, 1794907529, 226, 1794907534)
    assert items[20014].high == 8_344_785_778 > 2**31
    assert items[20014].low == 8_350_000_000
    assert sum(r.high is None for r in rows) == 2
    assert sum(r.low is None for r in rows) == 12
    assert items[22636] == LatestRow(22636, None, None, 20001, 1770319835)
    # Stale prints are kept; this one last traded in 2021.
    assert items[26247].low_time == 1635032482


def test_parse_bucket_5m():
    ts, rows = parse_bucket(load("5m.json.gz"))
    items = by_id(rows)
    assert ts == 1794907200
    assert len(rows) == len(items) == 1486
    assert sum(r.avg_high is None for r in rows) == 521
    assert sum(r.avg_low is None for r in rows) == 480
    assert items[2] == BucketRow(2, 235.44, 21281, 226.78, 38309)
    # One-sided bucket: the null side is kept with volume 0; the other side exceeds int32.
    assert items[34717] == BucketRow(34717, None, 0, 2_305_000_000.0, 1)


def test_parse_bucket_1h_keeps_large_two_decimal_floats_exact():
    ts, rows = parse_bucket(load("1h.json.gz"))
    items = by_id(rows)
    assert ts == 1794898800
    assert len(rows) == 2964
    assert sum(r.avg_high is None for r in rows) == 573
    assert sum(r.avg_low is None for r in rows) == 511
    assert items[34717].avg_high > 2**31
    assert repr(items[34717].avg_high) == "2309908696.57"
    assert repr(items[34717].avg_low) == "2302113506.67"
    assert items[34717].high_vol == 7


def test_int_averages_come_back_as_float():
    raw = load("1h_ts_1790618400.json.gz")  # pre-switch bucket: integer averages only
    assert type(raw["data"]["2"]["avgHighPrice"]) is int
    ts, rows = parse_bucket(raw, expected_ts=1790618400)
    assert ts == 1790618400
    assert len(rows) == 3153
    assert by_id(rows)[2] == BucketRow(2, 280.0, 577232, 276.0, 361821)
    assert all(type(a) is float for r in rows for a in (r.avg_high, r.avg_low) if a is not None)

    # Post-switch buckets mix int and float averages, even within one row.
    _, rows = parse_bucket(load("1h_ts_1790964000.json.gz"))
    items = by_id(rows)
    assert len(rows) == 3331
    assert items[10] == BucketRow(10, 173009.0, 11, 166577.33, 15)
    assert type(items[10].avg_high) is float
    assert items[20014].avg_high == 9_189_000_000.0


def test_explicit_timestamp_matches_no_ts_bucket():
    explicit = parse_bucket(load("5m_ts_1794907200.json.gz"), expected_ts=1794907200)
    assert explicit == parse_bucket(load("5m.json.gz"))


def test_empty_bucket():
    raw = load("1h_ts_1609459200.json.gz")
    assert parse_bucket(raw) == (1609459200, [])
    assert parse_bucket(raw, expected_ts=1609459200) == (1609459200, [])


def test_expected_ts_mismatch_raises():
    with pytest.raises(WikiAPIError, match="1794906900"):
        parse_bucket(load("5m.json.gz"), expected_ts=1794906900)


@pytest.mark.parametrize("side", ["High", "Low"])
def test_null_average_with_volume_raises(side):
    rec = {"avgHighPrice": 100, "highPriceVolume": 3, "avgLowPrice": 99, "lowPriceVolume": 4}
    rec[f"avg{side}Price"] = None
    with pytest.raises(WikiAPIError, match="null average"):
        parse_bucket({"data": {"2": rec}, "timestamp": 300})


def test_parse_mapping():
    rows = parse_mapping(load("mapping.json.gz"))
    items = by_id(rows)
    assert len(rows) == len(items) == 4681
    assert sum(r.buy_limit is None for r in rows) == 518
    assert sum(r.lowalch is None for r in rows) == 106
    assert sum(r.highalch is None for r in rows) == 106
    assert sum(r.value is None for r in rows) == 25
    assert items[2] == ItemRow(2, "Steel cannonball", True, 11000, 2, 3, 5, "Steel cannonball.png")
    assert items[28226] == ItemRow(
        28226, "3rd Age felling axe", True, None, 22000, 33000, 55000, "3rd Age felling axe.png"
    )
    assert all(r.icon for r in rows)
    assert max(r.buy_limit or 0 for r in rows) == 300_000
    assert max(items) == 34801


@pytest.mark.parametrize(
    ("name", "step", "points"),
    [
        ("timeseries_2_24h.json.gz", 300, 288),
        ("timeseries_2_7d.json.gz", 3600, 168),
        ("timeseries_2_6m.json.gz", 86400, 180),
    ],
)
def test_parse_timeseries(name, step, points):
    raw = load(name)
    timestep, series = parse_timeseries(raw)
    assert timestep == step
    assert len(series) == points
    assert all(row.item_id == 2 for _, row in series)
    assert series[0][0] == raw["startTimestamp"]
    # endTimestamp is the exclusive end of the last point.
    assert series[-1][0] + step == raw["endTimestamp"]


def test_timeseries_point_equals_bulk_bucket_row():
    _, series = parse_timeseries(load("timeseries_2_24h.json.gz"))
    ts, rows = parse_bucket(load("5m.json.gz"))
    assert series[-1] == (ts, by_id(rows)[2])


REC = {"avgHighPrice": 1, "highPriceVolume": 1, "avgLowPrice": 1, "lowPriceVolume": 1}
LATEST = {"high": 1, "highTime": 1, "low": 1, "lowTime": 1}
ITEM = {"id": 2, "name": "x", "members": True}


@pytest.mark.parametrize(
    ("parser", "payload"),
    [
        pytest.param(parse_latest, [], id="latest-not-object"),
        pytest.param(parse_latest, {"data": []}, id="latest-data-list"),
        pytest.param(parse_latest, {"data": {"x2": LATEST}}, id="latest-bad-id"),
        pytest.param(parse_latest, {"data": {"2": {**LATEST, "high": "1"}}}, id="latest-str"),
        pytest.param(parse_latest, {"data": {"2": {**LATEST, "high": 1.5}}}, id="latest-float"),
        pytest.param(
            parse_latest, {"data": {"2": {**LATEST, "lowTime": None}}}, id="latest-no-time"
        ),
        pytest.param(parse_latest, {"data": {"2": {"high": 1}}}, id="latest-missing-key"),
        pytest.param(parse_bucket, {"data": {}}, id="bucket-no-ts"),
        pytest.param(parse_bucket, {"timestamp": 300}, id="bucket-no-data"),
        pytest.param(parse_bucket, {"data": {}, "timestamp": "300"}, id="bucket-str-ts"),
        pytest.param(parse_bucket, {"data": {"-2": REC}, "timestamp": 300}, id="bucket-neg-id"),
        pytest.param(
            parse_bucket,
            {"data": {"2": {**REC, "avgLowPrice": "1"}}, "timestamp": 300},
            id="avg-str",
        ),
        pytest.param(
            parse_bucket,
            {"data": {"2": {**REC, "avgLowPrice": float("nan")}}, "timestamp": 300},
            id="avg-nan",
        ),
        pytest.param(
            parse_bucket,
            {"data": {"2": {**REC, "avgLowPrice": -1}}, "timestamp": 300},
            id="avg-negative-int",
        ),
        pytest.param(
            parse_bucket,
            {"data": {"2": {**REC, "avgHighPrice": -0.5}}, "timestamp": 300},
            id="avg-negative-float",
        ),
        pytest.param(
            parse_bucket,
            {"data": {"2": {**REC, "avgLowPrice": 10**400}}, "timestamp": 300},
            id="avg-int-overflows-float",
        ),
        pytest.param(
            parse_bucket,
            {"data": {"2": {**REC, "avgLowPrice": 2**53 + 1}}, "timestamp": 300},
            id="avg-int-loses-precision",
        ),
        pytest.param(
            parse_bucket,
            {"data": {"2": {**REC, "lowPriceVolume": -1}}, "timestamp": 300},
            id="vol-negative",
        ),
        pytest.param(
            parse_bucket,
            {"data": {"2": {**REC, "lowPriceVolume": True}}, "timestamp": 300},
            id="vol-bool",
        ),
        pytest.param(parse_mapping, {"data": []}, id="mapping-not-list"),
        pytest.param(parse_mapping, [{**ITEM, "id": "2"}], id="mapping-str-id"),
        pytest.param(parse_mapping, [{"id": 2, "members": True}], id="mapping-no-name"),
        pytest.param(parse_mapping, [{**ITEM, "members": 1}], id="mapping-int-members"),
        pytest.param(parse_mapping, [{**ITEM, "limit": "100"}], id="mapping-str-limit"),
        pytest.param(parse_timeseries, {"data": {}, "itemId": 2, "timestep": 300}, id="ts-dict"),
        pytest.param(
            parse_timeseries, {"data": [REC], "itemId": 2, "timestep": 300}, id="ts-no-ts"
        ),
    ],
)
def test_structural_surprises_raise(parser, payload):
    with pytest.raises(WikiAPIError):
        parser(payload)


# --- client -----------------------------------------------------------------------------


def gz_response(name: str, **headers: str) -> httpx.Response:
    """The recorded body, gzip-encoded on the wire like the real API."""
    return httpx.Response(
        200,
        content=(FIXTURES / name).read_bytes(),
        headers={"Content-Type": "application/json; charset=utf-8", "Content-Encoding": "gzip"}
        | headers,
    )


def fixture_response(request: httpx.Request) -> httpx.Response:
    endpoint = request.url.path.rsplit("/", 1)[-1]
    q = request.url.params
    if endpoint == "timeseries":
        return gz_response(f"timeseries_{q['id']}_{q['lookback']}.json.gz")
    if "timestamp" in q:
        return gz_response(f"{endpoint}_ts_{q['timestamp']}.json.gz")
    return gz_response(f"{endpoint}.json.gz")


class FakeAPI:
    """MockTransport handler that records every request; no socket is ever opened."""

    def __init__(self, respond=fixture_response):
        self.requests: list[httpx.Request] = []
        self._respond = respond

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self._respond(request)

    def run(self, call, **client_kwargs):
        async def go():
            transport = httpx.MockTransport(self)
            async with WikiClient(BASE_URL, UA, transport=transport, **client_kwargs) as client:
                return await call(client)

        return asyncio.run(go())


@pytest.mark.parametrize("ua", ["", "   "])
def test_empty_user_agent_rejected(ua):
    with pytest.raises(ValueError):
        WikiClient(BASE_URL, ua)


def test_user_agent_and_gzip_on_every_request():
    async def every_endpoint(c):
        return (
            await c.latest(),
            await c.bucket("5m"),
            await c.bucket("1h", 1790618400),
            await c.mapping(),
            await c.timeseries(2, "7d"),
        )

    api = FakeAPI()
    latest, (_, five), (_, hour), (items, _), (_, series) = api.run(every_endpoint)
    assert [len(latest), len(five), len(hour), len(items), len(series)] == [
        4558,
        1486,
        3153,
        4681,
        168,
    ]
    assert len(api.requests) == 5
    for request in api.requests:
        assert request.headers["User-Agent"] == UA
        assert request.headers["Accept-Encoding"] == "gzip"


@pytest.mark.parametrize(
    ("period", "ts"), [("5m", 1794906007), ("1h", 1794902407), ("1h", 1794907200)]
)
def test_unaligned_timestamp_rejected_before_any_request(period, ts):
    api = FakeAPI()
    with pytest.raises(ValueError, match="divisible"):
        api.run(lambda c: c.bucket(period, ts))
    assert api.requests == []


def test_bucket_timestamp_query_param():
    api = FakeAPI()
    ts, rows = api.run(lambda c: c.bucket("1h", 1790964000))
    assert (ts, len(rows)) == (1790964000, 3331)
    assert str(api.requests[0].url) == f"{BASE_URL}/1h?timestamp=1790964000"

    ts, _ = api.run(lambda c: c.bucket("5m"))
    assert ts == 1794907200
    assert str(api.requests[1].url) == f"{BASE_URL}/5m"


def test_bucket_rejects_a_different_bucket_than_requested():
    api = FakeAPI(lambda request: gz_response("5m.json.gz"))  # always serves 1794907200
    with pytest.raises(WikiAPIError, match="requested timestamp 1794906900"):
        api.run(lambda c: c.bucket("5m", 1794906900))


def test_mapping_etag_passthrough_and_304():
    def respond(request):
        if request.headers.get("If-None-Match") == MAPPING_ETAG:
            return httpx.Response(304, headers={"ETag": MAPPING_ETAG})
        return gz_response("mapping.json.gz", ETag=MAPPING_ETAG)

    api = FakeAPI(respond)
    rows, etag = api.run(lambda c: c.mapping())
    assert (len(rows), etag) == (4681, MAPPING_ETAG)
    assert "If-None-Match" not in api.requests[0].headers

    assert api.run(lambda c: c.mapping(MAPPING_ETAG)) == (None, MAPPING_ETAG)
    assert api.requests[1].headers["If-None-Match"] == MAPPING_ETAG


def test_400_surfaces_api_error_text():
    api = FakeAPI(
        lambda request: httpx.Response(400, json={"error": "timestamp must be divisible by 300"})
    )
    with pytest.raises(WikiAPIError, match="timestamp must be divisible by 300") as exc:
        api.run(lambda c: c.bucket("5m", 1794906000))
    assert exc.value.status == 400
    assert exc.value.url == f"{BASE_URL}/5m?timestamp=1794906000"


def test_403_points_at_user_agent():
    api = FakeAPI(lambda request: httpx.Response(403, text="."))  # recon #9: 1-byte body
    with pytest.raises(WikiAPIError, match="User-Agent") as exc:
        api.run(lambda c: c.latest())
    assert (exc.value.status, exc.value.body_snippet) == (403, ".")


@pytest.mark.parametrize("status", [304, 404, 429, 500, 503])
def test_other_non_2xx_raise(status):
    # A 304 is only handled for a conditional /mapping request.
    api = FakeAPI(lambda request: httpx.Response(status, text="nope"))
    with pytest.raises(WikiAPIError) as exc:
        api.run(lambda c: c.latest())
    assert (exc.value.status, exc.value.url) == (status, f"{BASE_URL}/latest")


@pytest.mark.parametrize("error", [httpx.ConnectTimeout, httpx.ReadTimeout, httpx.ConnectError])
def test_transport_errors_wrapped_with_cause(error):
    def respond(request):
        raise error("boom", request=request)

    with pytest.raises(WikiAPIError) as exc:
        FakeAPI(respond).run(lambda c: c.latest())
    assert isinstance(exc.value.__cause__, error)
    assert exc.value.url == f"{BASE_URL}/latest"


def test_invalid_json_raises():
    api = FakeAPI(lambda request: httpx.Response(200, text="<html>maintenance</html>"))
    with pytest.raises(WikiAPIError, match="invalid JSON"):
        api.run(lambda c: c.latest())


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)  # yield, so a missing lock would let calls interleave


def test_min_interval_spacing():
    clock = FakeClock()
    starts = []

    def respond(request):
        starts.append(clock.now)
        clock.now += 0.5  # each request takes 0.5 s
        return httpx.Response(200, json={"data": {}})

    async def three_at_once(c):
        return await asyncio.gather(c.latest(), c.latest(), c.latest())

    FakeAPI(respond).run(three_at_once, min_interval_s=2.0, clock=clock, sleep=clock.sleep)
    # Spacing counts from the previous request's start, so its 0.5 s is already served.
    assert clock.sleeps == [1.5, 1.5]
    assert starts == [0.0, 2.0, 4.0]


def test_no_spacing_by_default():
    clock = FakeClock()
    FakeAPI(lambda request: httpx.Response(200, json={"data": {}})).run(
        lambda c: asyncio.gather(c.latest(), c.latest()), clock=clock, sleep=clock.sleep
    )
    assert clock.sleeps == []


def test_context_manager_closes_http_client():
    async def grab(c):
        return c

    client = FakeAPI().run(grab)
    assert client._http.is_closed


@pytest.mark.parametrize("value", [0, 0.0, 0.5, float("inf"), float(2**54)])
def test_invalid_average_cannot_reach_price_math(value):
    with pytest.raises(WikiAPIError):
        parse_bucket({"timestamp": 300, "data": {"2": {**REC, "avgLowPrice": value}}})


@pytest.mark.parametrize("side", ["High", "Low"])
def test_price_without_volume_is_not_a_trade(side):
    rec = {**REC, f"{side.lower()}PriceVolume": 0}
    with pytest.raises(WikiAPIError, match="average with zero volume"):
        parse_bucket({"timestamp": 300, "data": {"2": rec}})


@pytest.mark.parametrize("field", ["high", "low", "highTime", "lowTime"])
@pytest.mark.parametrize("value", [0, -1, 2**63])
def test_latest_values_must_be_positive_and_storable(field, value):
    with pytest.raises(WikiAPIError):
        parse_latest({"data": {"2": {**LATEST, field: value}}})


def test_oversized_volume_is_rejected_before_sqlite_write():
    with pytest.raises(WikiAPIError, match="database range"):
        parse_bucket({"timestamp": 300, "data": {"2": {**REC, "lowPriceVolume": 2**63}}})


def test_zero_buy_limit_is_valid_upstream_mapping():
    assert parse_mapping([{**ITEM, "limit": 0}])[0].buy_limit == 0
