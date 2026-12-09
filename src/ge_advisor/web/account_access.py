"""Public onboarding. This router reads only the credential registry."""

import ipaddress
import json
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from starlette.concurrency import run_in_threadpool

from ge_advisor.accounts import DEVICE_COOKIE, DEVICE_SECONDS, AccessError, Registry

MAX_BODY = 1024
_HEADERS = {
    "Cache-Control": "no-store",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}
_TEMPLATES = Jinja2Templates(directory=Path(__file__).parent / "templates")
_STATIC = Path(__file__).parent / "static"
# What a visitor who is not signed in, or a link preview, may load: the mark, the share picture and
# the install manifest. Every other static file stays behind the account gate.
PUBLIC_FILES = {
    "/static/favicon.svg": ("favicon.svg", "image/svg+xml"),
    "/static/icon-32.png": ("icon-32.png", "image/png"),
    "/static/icon-180.png": ("icon-180.png", "image/png"),
    "/static/icon-192.png": ("icon-192.png", "image/png"),
    "/static/icon-512.png": ("icon-512.png", "image/png"),
    "/static/share.png": ("share.png", "image/png"),
    "/static/manifest.webmanifest": ("manifest.webmanifest", "application/manifest+json"),
    "/favicon.ico": ("icon-32.png", "image/png"),
}
DESCRIPTION = (
    "Tells you what to flip on the OSRS Grand Exchange: what to buy, at what price, how many, "
    "and what to sell it for. Reads your offers through the GE Bridge RuneLite plugin."
)


def _public_file(name, media_type):
    def serve():
        return FileResponse(_STATIC / name, media_type=media_type)

    return serve


def set_device_cookie(response, session: str) -> None:
    """The browser session cookie, issued at sign-in and re-set when the session is extended."""
    response.set_cookie(
        DEVICE_COOKIE,
        session,
        max_age=DEVICE_SECONDS,
        secure=True,
        httponly=True,
        samesite="strict",
        path="/",
    )


def client_key(values: list[str]) -> str | None:
    """The gateway's single client address as a signup-limit key, or None. An IPv6 client
    usually controls a whole /64, so that is the key."""
    if len(values) != 1:
        return None
    try:
        address = ipaddress.ip_address(values[0].strip())
    except ValueError:
        return None
    if address.version == 6:
        if address.ipv4_mapped is None:
            return str(ipaddress.ip_network(f"{address}/64", strict=False))
        address = address.ipv4_mapped
    return str(address)


def add_routes(
    app: FastAPI, registry: Registry, client_header: str | None = None, *, delete_account=None
):
    """`client_header`: the request header in which the gateway reports the client's address.
    Only set it when the gateway overwrites that header on every request."""

    # HEAD as well: some link previews check a page or picture before fetching it.
    @app.api_route("/", methods=["GET", "HEAD"])
    def front_page(request: Request):
        token = request.cookies.get(DEVICE_COOKIE)
        store, renewed = registry.use_device(token)
        if store:
            response = RedirectResponse("/flip", status_code=303)
            if renewed:
                set_device_cookie(response, token)
            return response
        return _TEMPLATES.TemplateResponse(
            request,
            "welcome.html",
            {"session_days": DEVICE_SECONDS // 86400, "description": DESCRIPTION},
            headers=_HEADERS,
        )

    for path, (name, media_type) in PUBLIC_FILES.items():
        app.add_api_route(
            path, _public_file(name, media_type), methods=["GET", "HEAD"], include_in_schema=False
        )

    @app.api_route("/access", methods=["GET", "HEAD"])
    def access(request: Request):
        # base.html shows the Account entry in the bar on account-aware pages.
        request.state.public_accounts = True
        token = request.cookies.get(DEVICE_COOKIE)
        store, renewed = registry.use_device(token)
        response = _TEMPLATES.TemplateResponse(
            request,
            "account_access.html",
            {"signed_in": store is not None, "visitor_account": store not in (None, "default")},
            headers=_HEADERS,
        )
        if renewed:
            set_device_cookie(response, token)
        return response

    def dispatch(action, data, device, client):
        session = None
        result = {}
        if action == "connect":
            session, recovery = registry.connect(
                data.get("digest"),
                device=device,
                owner_claim=data.get("owner_claim"),
                client=client,
            )
            if recovery:
                result["recovery"] = recovery
        elif action == "check":
            if not registry.matches(registry.device(device), data.get("digest")):
                raise AccessError(
                    "This folder belongs to a different account. Choose the linked folder."
                )
        elif action in {"pair", "collector", "recovery"}:
            result[action] = registry.issue(device, action)
        elif action in {"redeem", "recover"}:
            if registry.device(device):
                raise AccessError(
                    "Sign out of this browser before linking it to another account.", 409
                )
            session, recovery = registry.redeem(
                data.get("code"), "pair" if action == "redeem" else "recovery"
            )
            if recovery:
                result["recovery"] = recovery
        elif action == "logout":
            registry.logout(device)
        elif action == "revoke-collector":
            registry.revoke_collector(device)
        else:
            raise AccessError("Page not found.", 404)
        response = JSONResponse(result, headers=_HEADERS)
        if session:
            set_device_cookie(response, session)
        elif action == "logout":
            response.delete_cookie(
                DEVICE_COOKIE, secure=True, httponly=True, samesite="strict", path="/"
            )
        elif device and registry.use_device(device)[1]:
            set_device_cookie(response, device)
        return response

    @app.post("/access/{action}")
    async def update(action: str, request: Request):
        try:
            host = request.headers.get("host", "").lower()
            if not host or request.headers.get("origin", "").lower() != f"https://{host}":
                raise AccessError("Open the secure account page and try again.")
            if request.headers.get("content-type", "").split(";")[0].strip() != "application/json":
                raise AccessError("Expected a JSON request.", 415)
            raw = bytearray()
            async for chunk in request.stream():
                if len(raw) + len(chunk) > MAX_BODY:
                    raise AccessError("Request too large.", 413)
                raw.extend(chunk)
            try:
                data = json.loads(raw)
            except (ValueError, UnicodeError, RecursionError):
                raise AccessError("Invalid request.", 400) from None
            if not isinstance(data, dict):
                raise AccessError("Invalid request.", 400)
            if action == "delete" and delete_account is not None:
                if data != {"confirm": "DELETE"}:
                    raise AccessError("Type DELETE to confirm permanent deletion.", 400)
                await delete_account(request.cookies.get(DEVICE_COOKIE))
                response = JSONResponse({}, headers=_HEADERS)
                response.delete_cookie(
                    DEVICE_COOKIE, secure=True, httponly=True, samesite="strict", path="/"
                )
                return response
            client = client_key(request.headers.getlist(client_header)) if client_header else None
            return await run_in_threadpool(
                dispatch, action, data, request.cookies.get(DEVICE_COOKIE), client
            )
        except AccessError as exc:
            return JSONResponse({"error": str(exc)}, status_code=exc.status, headers=_HEADERS)
