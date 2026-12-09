"""/connect: a browser on the PC that runs RuneLite reads GE Bridge's folder and does the
collector's job itself (static/connect.js), posting to the integration endpoints. The page holds no
server state: the event cursor lives with the events (ge_events)."""

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates


def register(app: FastAPI, templates: Jinja2Templates) -> None:
    @app.get("/connect", response_class=HTMLResponse)
    def connect_page(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(request, "connect.html", {"active_page": "connect"})
