"""M3 private and public HTTP parity, measured offline against an explicit market snapshot.

    scripts/cargo-docker build --release --locked -p ge-advisor
    uv run python scripts/rust_http_parity.py /path/to/market.db > report.json
    uv run python scripts/rust_http_parity.py market.db --public
    uv run python scripts/rust_http_parity.py market.db --checkin-weights /path/to/digest.json

Without the separate optional check-in weight file, both servers use the
price-history fallback. When supplied, verify its pinned checksum before using
a temporary copy and also check a learned-model preview.

Use a stopped, checkpointed snapshot. Only two new temporary copies are opened by
SQLite. Both apps see identical example GE Bridge data, the bundled test ranker,
the same frozen clock and host, no ingest and no remote API. The Python side is
FastAPI's TestClient. The Rust side runs the release CLI on a loopback port.
Public mode exercises anonymous and device-authenticated pages. The two
registries start with separate, disposable synthetic owner credentials.

The diff compares status, application headers, redirects, static files, JSON,
the first event-stream frame, rendered HTML and account tables changed by GETs.
A section's 204 refresh response must send a no-store header and same-query
X-Cockpit-Wait path. Follow it through to the completed render. Count waits
separately because each server computes the generation at its own speed.
Before dashboard GETs, settle the reference worker on the current account.
This keeps every rendered refresh marker visible in the comparison and avoids
re-issuing a page GET that would write more recommendation exposures.
HTML is parsed as ordered nodes. Attribute order, equivalent entity spellings
and layout whitespace are immaterial. Preserve inline script/style, preformatted
content, links, input names, prices, timestamps, text and all other attributes.
Nonexecutable application/json script bodies are compared as parsed JSON.
Check-in form HMACs use an independent random key per process. Only a correctly
shaped hidden token value is normalized, with the input itself still compared.

Stdout contains aggregates and digests only. On failure a bounded difference
appears on stderr. No snapshot, account rows or response bodies are retained.
"""

import argparse
import asyncio
import hashlib
import json
import re
import subprocess
import sys
import time
from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass, replace
from html.parser import HTMLParser
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.parse import parse_qsl, urlsplit

import httpx
from fastapi.testclient import TestClient

from ge_advisor import accounts, checkin_market, db, ge_bridge, ignore_list, settings
from ge_advisor.config import Config
from ge_advisor.web import account_access, render_cache
from ge_advisor.web import public as public_app
from ge_advisor.web.app import WEB_DIR, create_app
from ge_advisor.web.checkins import WEIGHTS

if __package__:
    from .rust_baseline import BANKROLL, SLOTS, _prepare
    from .rust_score_parity import _python_only
else:
    from rust_baseline import BANKROLL, SLOTS, _prepare
    from rust_score_parity import _python_only

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target/release/ge-advisor"
MODEL = ROOT / "tests/fixtures/ml_slot"
LOOPBACK = "127.0.0.1"
PUBLIC_HOST = "advisor.example"
PUBLIC_ORIGIN = f"https://{PUBLIC_HOST}"
DISABLED_API = "http://127.0.0.1:1"
SECTIONS = ("strip", "sell", "daylow", "buy", "overnight", "bank", "night", "morning")
TABLES = ("screener_recommendations", "recommendation_exposures", "shown_sells", "settings")
HEADERS = (
    "allow",
    "cache-control",
    "content-type",
    "location",
    "referrer-policy",
    "x-accel-buffering",
    "x-cockpit-wait",
    "x-content-type-options",
    "x-frame-options",
)
SPACE = re.compile(r"[ \f\n\r\t]+")
REDACT = re.compile(r"[0-9a-f]{64}")
TIMEOUT = 180.0


def _json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


class Document(HTMLParser):
    """Emit one token per node, including every attribute and its value."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.nodes = []
        self.pre = []
        self.json_script = False

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        proof = tag == "input" and values.get("type") == "hidden" and values.get("name") == "token"
        normalized = []
        for key, value in attrs:
            if value is not None:
                if key == "class":
                    value = SPACE.sub(" ", value).strip(" ")
                if proof and key == "value" and REDACT.fullmatch(value):
                    value = "<form-hmac>"
            normalized.append((key, value))
        self.nodes.append(_json(["start", tag, sorted(normalized, key=lambda a: a[0])]))
        if tag in {"pre", "textarea", "script", "style"}:
            self.pre.append(tag)
            self.json_script = tag == "script" and values.get("type") == "application/json"

    def handle_endtag(self, tag):
        self.nodes.append(_json(["end", tag]))
        if self.pre and self.pre[-1] == tag:
            self.pre.pop()
            self.json_script = False

    def handle_data(self, data):
        if self.json_script:
            data = _json(json.loads(data))
        elif not self.pre:
            data = SPACE.sub(" ", data).strip(" ")
        if data:
            self.nodes.append(_json(["text", data]))

    def handle_comment(self, data):
        self.nodes.append(_json(["comment", SPACE.sub(" ", data).strip(" ")]))

    def handle_decl(self, decl):
        self.nodes.append(_json(["declaration", decl]))


def _html(text: str) -> list[str]:
    parser = Document()
    parser.feed(text.replace("\r\n", "\n"))
    parser.close()
    return parser.nodes


@dataclass(frozen=True)
class Case:
    path: str
    kind: str = "html"
    status: tuple[int, ...] = (200,)

    @property
    def headers(self) -> dict[str, str]:
        accept = {
            "json": "application/json",
            "stream": "text/event-stream",
            "asset": "*/*",
        }.get(self.kind, "text/html")
        headers = {"Accept": accept, "Accept-Encoding": "identity"}
        if self.kind == "fragment" or self.path.startswith("/integration/"):
            headers["HX-Request"] = "true"
        return headers


def _cases(now: int, ids: list[int]) -> list[Case]:
    sample = ids[0]
    plan = f"mode=night&started={now}&sell_hour=11"
    cases = [
        Case("/healthz", "json", (200, 503)),
        Case("/quality"),
        Case("/connect"),
        Case("/integration/ge-bridge-events/cursor", "json"),
        Case("/flip/stream", "stream"),
        Case(f"/flip/prices?ids={','.join(map(str, ids))}", "json"),
        Case("/ignored", "fragment"),
        Case("/market"),
        Case("/market?sort=margin&access=f2p&page=2"),
        Case("/market?view=watchlist&sort=targets"),
        Case("/market/selloffs"),
        Case(f"/items/{sample}"),
        Case(f"/items/{sample}?mode=overnight"),
        Case(f"/items/{ids[1]}?mode=overnight"),
        Case(f"/items/{ids[-1]}?back=%2Fmarket%3Fview%3Dwatchlist"),
        Case("/positions"),
        Case("/pnl"),
        Case("/calibration"),
        Case("/check-ins", "html", (200, 503)),
        Case("/check-ins?method=rule&preview=100m", "html", (200, 503)),
        Case("/overnight", "redirect", (303,)),
        Case("/flip?mode=night", "redirect", (303,)),
        Case("/flip/preload/overnight", "empty", (204,)),
        Case("/"),
        Case("/flip"),
        Case("/flip?open=overnight&budget=100m&slots=8"),
        Case(f"/flip?{plan}"),
        Case("/flip?mode=morning"),
        # Bookmarked URLs, validation errors and buttons opened as links.
        Case("/market/?q=two+words&sort=name", "redirect", (307,)),
        Case("/overnight?slots=2&slots=4", "redirect", (303,)),
        Case("/market?page=bad&page=1.00"),
        Case("/pnl?page=0", "html", (422,)),
        Case("/pnl?page=bad", "json", (422,)),
        Case("/market?view=x&page=bad", "json", (422,)),
        Case("/market?access=bad", "html", (422,)),
        Case("/flip?started=-1", "json", (422,)),
        Case("/flip?sell_hour=25", "html", (422,)),
        Case("/flip?budget=abc", "html", (400,)),
        Case("/items/2147483647", "html", (404,)),
        Case("/items/2147483647", "json", (404,)),
        Case("/no-such-route/", "html", (404,)),
        Case("/holdings/1/restore", "html", (405,)),
        Case("/watchlist/1", "json", (405,)),
    ]
    for section in SECTIONS:
        query = {"night": f"&{plan}", "morning": "&mode=morning"}.get(section, "")
        cases.append(Case(f"/flip/section/{section}?wait=1{query}", "fragment"))
    for path in sorted((WEB_DIR / "static").rglob("*")):
        if path.is_file():
            cases.append(Case("/" + path.relative_to(WEB_DIR).as_posix(), "asset"))
    return cases


def _anonymous() -> list[Case]:
    return [
        Case("/"),
        Case("/access"),
        Case("/healthz", "json", (200, 503)),
        Case("/static/account-access.js", "asset"),
        *(Case(path, "asset") for path in account_access.PUBLIC_FILES),
        Case("/flip", "redirect", (303,)),
        Case("/connect", "redirect", (303,)),
        Case("/positions", "redirect", (303,)),
        Case("/flip/section/buy", "fragment", (401,)),
        Case("/integration/ge-bridge-events/cursor", "json", (401,)),
    ]


def _device(cfg: Config, now: int) -> tuple[accounts.Registry, dict[str, str]]:
    # Initialize both isolated registries with the original file format. Rust
    # must recognize an existing browser after the image switch.
    registry = accounts.Registry(accounts.registry_path(cfg), clock=lambda: now)
    registry.initialize()
    digest = hashlib.sha256(b"offline synthetic device").hexdigest()
    device, _ = registry.connect(digest, owner_claim=registry.owner_claim())
    enabled = cfg.checkin_dir / "accounts"
    enabled.mkdir(exist_ok=True)
    (enabled / hashlib.sha256(b"check-ins/v1/default").hexdigest()).touch()
    return registry, {"Cookie": f"{accounts.DEVICE_COOKIE}={device}", "X-GE-Folder": digest}


def _check_routes(app, cases: list[Case]) -> None:
    """Fail if an application GET route has no example, including new endpoints."""
    paths = [urlsplit(c.path).path for c in cases]
    missing = [
        r.path
        for r in app.routes
        if "GET" in (getattr(r, "methods", None) or ())
        and r.path not in {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
        and not any(r.path_regex.fullmatch(path) for path in paths)
    ]
    if missing:
        raise ValueError(f"No parity cases for GET routes {missing}")


def _digest(lines: list[str]) -> str:
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def _diff(name: str, expected: list[str], actual: list[str]) -> bool:
    """Show at most three differing records and a small window around the first change."""
    changed = 0
    for index, (left, right) in enumerate(zip_longest(expected, actual)):
        if left == right:
            continue
        changed += 1
        if changed > 3:
            break
        left = left if left is not None else "<missing>"
        right = right if right is not None else "<missing>"
        at = next((i for i, (a, b) in enumerate(zip_longest(left, right)) if a != b), 0)
        start = max(at - 60, 0)
        for label, line in (("Python", left), ("Rust", right)):
            excerpt = REDACT.sub("<sha256>", line)[start : at + 130]
            print(f"{name} [{index}] {label} {excerpt!r}", file=sys.stderr)
    return bool(changed)


def _canonical(case: Case, response: httpx.Response) -> list[str]:
    headers = {key: response.headers[key] for key in HEADERS if key in response.headers}
    out = [_json({"status": response.status_code, "headers": headers})]
    if case.kind == "asset":
        return [*out, hashlib.sha256(response.content).hexdigest()]
    if response.headers.get("content-type", "").startswith("text/html"):
        return out + _html(response.text)
    if response.headers.get("content-type", "").startswith("application/json"):
        return [*out, _json(response.json())]
    return [*out, response.text]


def _store(path: Path, folder: Path, *, model: bool) -> tuple[Config, str, int]:
    folder.mkdir()
    cfg, digest, latest = _prepare(path, folder)
    checkin = folder / "checkins"
    checkin.mkdir()
    return (
        replace(
            cfg,
            host=LOOPBACK,
            port=0,
            api_base=DISABLED_API,
            checkin_dir=checkin,
            ml_live_dir=MODEL if model else None,
        ),
        digest,
        latest,
    )


def _copy_checkin_model(cfg: Config, path: Path, now: int) -> None:
    if path.stat().st_size > 2_000_000:
        raise ValueError("Check-in weights are too large")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != WEIGHTS:
        raise ValueError("Expected the pinned check-in model")
    (cfg.checkin_dir / f"{WEIGHTS}.json").write_bytes(data)
    if checkin_market.weights(cfg.checkin_dir, WEIGHTS, now) is None:
        raise ValueError("Check-in weights are invalid at the selected clock")


def _items(cfg: Config) -> list[int]:
    """Exercise a sibling detail, a holding, a bank stack and an ignored item."""
    with closing(db.market_connection(cfg, readonly=True)) as conn:
        ids = [
            row[0]
            for row in conn.execute(
                "SELECT item_id FROM items JOIN latest USING(item_id) "
                "WHERE buy_limit>0 AND high>0 AND low>0 AND item_id NOT IN (995,13204) "
                "ORDER BY CASE item_id WHEN 139 THEN 0 WHEN 4151 THEN 1 WHEN 2434 THEN 2 "
                "WHEN 1205 THEN 3 ELSE 4 END, item_id LIMIT 4"
            )
        ]
    if len(ids) != 4:
        raise ValueError("Need at least four quoted items in the market snapshot")
    return ids


def _seed(cfg: Config, now: int, ids: list[int]) -> None:
    watched, carried, banked, ignored = ids
    slots = [
        dict(slot=i, state="EMPTY", item_id=0, price=0, qty=0, filled=0, spent=0, seen=True)
        for i in range(SLOTS)
    ]
    board = dict(
        saved_at=now - 10,
        logged_in=True,
        bank_seen=now - 10,
        bank_loaded=True,
        inventory_loaded=True,
        ge_loaded=True,
        bank_cash=0,
        inventory_cash=BANKROLL,
        inventory=[dict(item_id=carried, qty=2)],
        bank=[dict(item_id=banked, qty=100)],
        slots=slots,
    )
    with closing(db.account_connection(cfg)) as conn:
        ge_bridge.save(conn, board, now - 10, cfg=cfg)
        ignore_list.add(conn, ignored, now - 60)
        settings.set_slot_alerts(conn, True)
        with conn:
            conn.execute(
                "INSERT INTO watchlist (item_id,target_margin,created_at) VALUES (?,?,?)",
                (watched, 10, now - 60),
            )


def _writes(cfg: Config) -> dict[str, list[str]]:
    """Compare every column including row IDs, fingerprint and stored JSON bytes."""
    records = {}
    with closing(db.account_connection(cfg)) as conn:
        conn.execute("PRAGMA query_only=ON")
        conn.execute("BEGIN")
        for table in TABLES:
            rows = conn.execute(f"SELECT * FROM {table} ORDER BY 1")
            records[table] = [_json(dict(row)) for row in rows]
    return records


def _environment(cfg: Config) -> dict[str, str]:
    # Deliberately do not inherit GE_*, proxies, credentials or user data locations.
    env = {
        "HOME": str(cfg.db_path.parent),
        "GE_DB_PATH": str(cfg.db_path),
        "GE_HOST": LOOPBACK,
        "GE_PORT": "0",
        "GE_API_BASE": DISABLED_API,
        "GE_LOG_LEVEL": "INFO",
    }
    if cfg.checkin_dir:
        env["GE_CHECKIN_DIR"] = str(cfg.checkin_dir)
    if cfg.ml_live_dir:
        env["GE_ML_LIVE_DIR"] = str(cfg.ml_live_dir)
    return env


def _address(proc: subprocess.Popen, log: Path, *, public: bool = False) -> str:
    end = time.monotonic() + TIMEOUT
    while proc.poll() is None and time.monotonic() < end:
        for line in log.read_text(errors="replace").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("event") != "server_started":
                continue
            host, _, port = entry["address"].rpartition(":")
            if (
                host != LOOPBACK
                or not 1 <= int(port) <= 65535
                or entry.get("ingest") is not False
                or entry.get("public") is not public
            ):
                raise ValueError(
                    "Expected an isolated loopback Rust server with the selected role and no ingest"
                )
            return f"http://{host}:{port}"
        time.sleep(0.05)
    detail = log.read_text(errors="replace")[-512:]
    raise RuntimeError(f"Rust server did not start ({proc.poll()}): {detail}")


@contextmanager
def _rust(cfg: Config, binary: Path, now: int, *, public: bool = False):
    env = _environment(cfg)
    if public:
        env["GE_PUBLIC_ORIGIN"] = PUBLIC_ORIGIN
    command = ["public"] if public else ["run", "--no-ingest"]
    parent = cfg.db_path.parent
    log = parent / "server.log"
    with (
        log.open("wb") as stream,
        subprocess.Popen(
            [str(binary.resolve()), *command, "--now", str(now)],
            cwd=parent,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
        ) as proc,
    ):
        try:
            origin = _address(proc, log, public=public)
            with httpx.Client(
                base_url=origin, trust_env=False, follow_redirects=False, timeout=TIMEOUT
            ) as client:
                if public:
                    client.headers["host"] = PUBLIC_HOST
                yield client
        finally:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
        if proc.returncode:
            raise RuntimeError(f"Rust server exited with status {proc.returncode}")


def _owner_cache(public):
    """Expose the actual owner worker to the same settle step as private runs.

    The registry creates its one owner app lazily, after device verification.
    Keep the production factory and policy, observing only the returned cache.
    """
    factory = public_app.create_app

    def observe(*args, **kwargs):
        account = factory(*args, **kwargs)
        public.state.render_cache = account.state.render_cache
        return account

    return patch.object(public_app, "create_app", observe)


@contextmanager
def _reference(cfg: Config, now: int, origin: str, cases: list[Case], registry=None):
    if registry is not None:
        origin = PUBLIC_ORIGIN
        app = public_app.create_public_app(
            cfg, registry=registry, clock=lambda: float(now), origin=origin
        )
    else:
        app = create_app(
            replace(cfg, port=urlsplit(origin).port),
            run_ingest=False,
            clock=lambda: float(now),
            render_policy=render_cache.PRODUCTION,
        )
    _check_routes(app, cases)
    observer = _owner_cache(app) if registry is not None else nullcontext()
    with observer, TestClient(app, base_url=origin, follow_redirects=False) as client:
        yield client
    _python_only()


async def _first_event(app, case: Case, origin: str, session=None) -> httpx.Response:
    """TestClient buffers a streaming response indefinitely. Disconnect this ASGI
    request as soon as the first event frame has crossed the actual app boundary."""
    done = asyncio.Event()
    start = {}
    data = bytearray()
    address = urlsplit(origin)
    headers = {"Host": address.netloc} | case.headers | (session or {})

    async def receive():
        await done.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message["type"] == "http.response.start":
            start.update(message)
        elif message["type"] == "http.response.body":
            data.extend(message.get("body", b""))
            if b"\n\n" in data or not message.get("more_body"):
                done.set()

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": case.path,
        "raw_path": case.path.encode(),
        "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "client": (LOOPBACK, 51111),
        "server": (address.hostname, address.port),
    }
    async with asyncio.timeout(5):
        await app(scope, receive, send)
    return httpx.Response(start["status"], headers=start["headers"], content=bytes(data))


def _get(client, case: Case) -> httpx.Response:
    if case.kind == "stream":
        if isinstance(client, TestClient):
            session = {k: v for k, v in client.headers.items() if k in {"cookie", "x-ge-folder"}}
            return client.portal.call(_first_event, client.app, case, str(client.base_url), session)
        with client.stream("GET", case.path, headers=case.headers, timeout=5) as response:
            data = bytearray()
            for chunk in response.iter_bytes():
                data.extend(chunk)
                if b"\n\n" in data:
                    break
            return httpx.Response(
                response.status_code, headers=response.headers, content=bytes(data)
            )
    return client.get(case.path, headers=case.headers)


def _pending(case: Case, response: httpx.Response) -> Case:
    """Only revisit the same dashboard section with its original parameters."""
    wait = response.headers.get("x-cockpit-wait", "")
    original = urlsplit(case.path)
    try:
        target = urlsplit(wait)
        query = parse_qsl(target.query, keep_blank_values=True, strict_parsing=True)
    except ValueError as exc:
        raise ValueError(f"Invalid refresh response for {case.path}") from exc
    if (
        target.scheme
        or target.netloc
        or target.fragment
        or target.path != original.path
        or not wait.startswith("/flip/section/")
        or sorted(query) != sorted(parse_qsl(original.query, keep_blank_values=True))
        or ("wait", "1") not in query
        or response.headers.get("cache-control") not in {"no-store", "private, no-store"}
        or response.content
    ):
        raise ValueError(f"Invalid refresh response for {case.path}")
    return replace(case, path=wait)


def _read(client, case: Case) -> tuple[list[str], dict]:
    # The previous GET may have just recorded its picks. Wait for the worker
    # before comparing rendered sections, so this measures current data and
    # never compares a "refresh pending" response to an already rendered one.
    if isinstance(client, TestClient) and (case.path == "/" or case.path.startswith("/flip")):
        if cache := getattr(client.app.state, "render_cache", None):
            cache.settle()
    start = time.perf_counter_ns()
    waits = 0
    response = _get(client, case)
    while response.status_code == 204 and case.path.startswith("/flip/section/"):
        waits += 1
        if waits > 90 or (time.perf_counter_ns() - start) > TIMEOUT * 1e9:
            raise TimeoutError(f"Dashboard did not settle at {case.path}")
        response = _get(client, _pending(case, response))
    elapsed = time.perf_counter_ns() - start
    if isinstance(client, TestClient) and response.status_code not in case.status:
        raise ValueError(
            f"Unexpected Python reference status {response.status_code} on {case.path}"
        )
    lines = _canonical(case, response)
    return lines, {
        "status": response.status_code,
        "waits": waits,
        "bytes": len(response.content),
        "ms": round(elapsed / 1e6, 3),
        "sha256": _digest(lines),
    }


def benchmark(
    path: Path,
    binary: Path,
    *,
    now: int | None = None,
    model: bool = True,
    checkin_weights: Path | None = None,
    public: bool = False,
) -> dict:
    _python_only()
    if not binary.is_file():
        raise ValueError(f"Build ge-advisor or pass --binary. Missing executable {binary}")
    with TemporaryDirectory(prefix="ge-http-") as directory:
        folder = Path(directory)
        py, digest, latest = _store(path, folder / "python", model=model)
        rs, rust_digest, rust_latest = _store(path, folder / "rust", model=model)
        if (digest, latest) != (rust_digest, rust_latest):
            raise ValueError("Market snapshot changed between copies")
        if now is None:
            now = latest
        if now < max(latest, py.model_epoch):
            raise ValueError("Choose a clock at or after the latest recorded market receipt")
        ids = _items(py)
        for cfg in (py, rs):
            if checkin_weights:
                _copy_checkin_model(cfg, checkin_weights, now)
            _seed(cfg, now, ids)
        before = _writes(py)
        if before != _writes(rs):
            raise ValueError("Initial accounts differ")
        cases = _cases(now, ids)
        if checkin_weights:
            cases.append(Case("/check-ins?method=learned&preview=100m&layout=lunch&prices=higher"))
        pages = []
        bad = []
        registry = None
        anonymous = []
        if public:
            registry, py_device = _device(py, now)
            _, rs_device = _device(rs, now)
            anonymous = _anonymous()
            cases = [
                Case("/access"),
                *[Case("/", "redirect", (303,)) if c.path == "/" else c for c in cases],
            ]
        with (
            _rust(rs, binary, now, public=public) as rust,
            _reference(py, now, str(rust.base_url), anonymous + cases, registry) as python,
        ):

            def compare(case: Case, scope: str):
                expected, reference = _read(python, case)
                actual, result = _read(rust, case)
                if _diff(f"{scope} {case.path}", expected, actual):
                    bad.append(case.path)
                pages.append(
                    {"get": case.path, "scope": scope, "python": reference, "rust": result}
                )

            if public:
                for case in anonymous:
                    compare(case, "anonymous")
                python.headers.update(py_device)
                rust.headers.update(rs_device)
            for case in cases:
                compare(case, "owner" if public else "private")
        writes = {}
        py_tables, rs_tables = _writes(py), _writes(rs)
        for name in TABLES:
            expected, actual = py_tables[name], rs_tables[name]
            if _diff(name, expected, actual):
                bad.append(name)
            writes[name] = {
                "initial_rows": len(before[name]),
                "python_rows": len(expected),
                "rust_rows": len(actual),
                "python_sha256": _digest(expected),
                "rust_sha256": _digest(actual),
            }
        if not py_tables["recommendation_exposures"]:
            raise ValueError(
                "The reference generated no buy exposures. Use a fresh market snapshot."
            )
        return {
            "snapshot_sha256": digest,
            "decision_at": now,
            "latest_fetched_at": latest,
            "example_cash_gp": BANKROLL,
            "example_slots": SLOTS,
            "published_test_ranker": model,
            "checkin_weights_sha256": WEIGHTS if checkin_weights else None,
            "public": public,
            "gets": len(pages),
            "mismatches": bad,
            "pages": pages,
            "account": writes,
        }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("snapshot", type=Path, help="checkpointed market.db")
    parser.add_argument("--binary", type=Path, default=BINARY)
    parser.add_argument("--now", type=int, help="UTC Unix seconds (default: max latest.fetched_at)")
    parser.add_argument("--no-model", action="store_true", help="use the default session ranker")
    parser.add_argument("--checkin-weights", type=Path, help="pinned check-in weight file")
    parser.add_argument(
        "--public", action="store_true", help="compare public accounts and anonymous pages"
    )
    args = parser.parse_args()
    report = benchmark(
        args.snapshot,
        args.binary,
        now=args.now,
        model=not args.no_model,
        checkin_weights=args.checkin_weights,
        public=args.public,
    )
    print(json.dumps(report, indent=2))
    print(
        f"{report['gets']} GETs, {len(TABLES)} account tables, "
        f"{len(report['mismatches'])} mismatches.",
        file=sys.stderr,
    )
    return int(bool(report["mismatches"]))


if __name__ == "__main__":
    sys.exit(main())
