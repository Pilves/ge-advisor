"""The offline GET replay must see meaningful template, status and storage changes."""

import json
import sys
from types import SimpleNamespace

import httpx
import pytest

from ge_advisor.config import Config
from ge_advisor.web.app import create_app
from scripts import rust_http_parity as replay


def test_nodes_compare_layout_independent_attributes_text_and_form_targets():
    normalize = replay._html
    reference = '<p title="A &amp; B" class="total  gp"> 1,000\n gp </p>'
    assert normalize(reference) == normalize('<p class="total gp" title="A & B">1,000 gp</p>')
    for change in (
        reference.replace("1,000", "1,001"),
        reference.replace("A &amp; B", "B &amp; A"),
        reference.replace("total", "partial"),
        reference.replace("</p>", ""),
        reference.replace("gp </p>", "gp&nbsp;</p>"),
    ):
        assert normalize(reference) != normalize(change)
    assert normalize("<pre>one  two</pre>") != normalize("<pre>one two</pre>")
    assert normalize("<script>a='x y'</script>") != normalize("<script>a='xy'</script>")


def test_json_chart_spacing_can_differ_but_any_price_or_order_change_fails():
    def chart(array):
        return replay._html(f'<script type="application/json">{array}</script>')

    assert chart("[1, 2, null]") == chart("[1,2,null]")
    assert chart("[1, 2, null]") != chart("[2,1,null]")
    assert chart("[1.0,2.0]") != chart("[1.0000000000000002,2.0]")


def test_only_valid_hidden_form_proofs_are_redacted():
    token = "a" * 64
    form = f'<input name="token" type="hidden" value="{token}">'
    normalized = replay._html(form)
    assert normalized == replay._html(form.replace(token, "b" * 64))
    assert normalized != replay._html(form.replace(token, "b" * 63))
    assert normalized != replay._html(form.replace('name="token"', 'name="price"'))
    assert normalized != replay._html(form.replace("hidden", "text"))
    assert replay._html(token) != replay._html("b" * 64)


def test_application_get_coverage_and_real_stream_frame(tmp_path):
    cfg = Config(db_path=tmp_path / "market.db", checkin_dir=tmp_path / "checkins")
    cases = replay._cases(1_797_055_463, [139, 4151, 2434, 1205])
    app = create_app(cfg, run_ingest=False)
    replay._check_routes(app, cases)
    with pytest.raises(ValueError, match="/ignored"):
        replay._check_routes(app, [c for c in cases if c.path != "/ignored"])
    assert {c.path.split("?")[0] for c in cases if c.path.startswith("/flip/section/")} == {
        f"/flip/section/{name}" for name in replay.SECTIONS
    }
    import asyncio

    case = next(c for c in cases if c.kind == "stream")
    response = asyncio.run(replay._first_event(app, case, "http://127.0.0.1:8000"))
    assert response.status_code == 200 and response.content == b"retry: 3000\n\n"
    assert response.headers["cache-control"] == "no-store"


def test_replay_does_not_inherit_the_live_config_or_use_the_native_reference(monkeypatch, tmp_path):
    monkeypatch.setenv("GE_DB_PATH", "/actual/live.db")
    monkeypatch.setenv("GE_API_BASE", "https://example.invalid")
    monkeypatch.setenv("HTTP_PROXY", "http://example.invalid")
    cfg = Config(db_path=tmp_path / "market.db", checkin_dir=tmp_path / "checkins")
    env = replay._environment(cfg)
    assert env["GE_DB_PATH"] == str(cfg.db_path)
    assert env["GE_HOST"] == replay.LOOPBACK and env["GE_PORT"] == "0"
    assert env["GE_API_BASE"] == replay.DISABLED_API
    assert "HTTP_PROXY" not in env
    monkeypatch.setitem(sys.modules, "ge_advisor._ge", object())
    with pytest.raises(ValueError, match="without the native wheel"):
        replay.benchmark(tmp_path / "unused", tmp_path / "missing")


def test_require_an_isolated_process_and_verify_status_and_location(tmp_path):
    proc = SimpleNamespace(poll=lambda: None)
    log = tmp_path / "events.log"
    started = dict(event="server_started", address="127.0.0.1:9155", public=False, ingest=False)
    log.write_text(json.dumps(started))
    assert replay._address(proc, log) == "http://127.0.0.1:9155"
    for change in [dict(address="example.invalid:8000"), dict(public=True), dict(ingest=True)]:
        log.write_text(json.dumps(started | change))
        with pytest.raises(ValueError, match="loopback"):
            replay._address(proc, log)

    def redirect(status, location):
        response = httpx.Response(status, headers={"location": location})
        return replay._canonical(replay.Case("/overnight", "redirect", (303,)), response)

    assert redirect(303, "/flip") != redirect(302, "/flip")
    assert redirect(303, "/flip") != redirect(303, "/flip?mode=night")


@pytest.mark.parametrize("cache_control", ["no-store", "private, no-store"])
def test_section_wait_follows_only_a_local_same_query_and_compares_final_markup(cache_control):
    case = replay.Case("/flip/section/night?wait=1&mode=night&started=100", "fragment")
    wait = "/flip/section/night?mode=night&started=100&wait=1"
    headers = {"Cache-Control": cache_control, "X-Cockpit-Wait": wait}
    queue = [
        httpx.Response(204, headers=headers),
        httpx.Response(204, headers=headers),
        httpx.Response(200, text="<p>Offer</p>", headers={"Content-Type": "text/html"}),
    ]
    requested = []

    def get(path: str, **_kwargs):
        requested.append(path)
        return queue.pop(0)

    lines, result = replay._read(SimpleNamespace(get=get), case)
    assert requested == [case.path, wait, wait]
    assert result["waits"] == 2 and result["status"] == 200
    assert lines[1:] == replay._html("<p>Offer</p>")
    for location in (
        "https://example.invalid" + wait,
        "//example.invalid" + wait,
        wait.replace("started=100", "started=200"),
        wait.replace("night?", "morning?"),
        wait.replace("wait=1", ""),
    ):
        changed = headers | {"X-Cockpit-Wait": location}
        with pytest.raises(ValueError, match="Invalid refresh response"):
            replay._pending(case, httpx.Response(204, headers=changed))


def test_foreign_checkin_model_never_reaches_either_server(tmp_path):
    cfg = Config(checkin_dir=tmp_path / "weights")
    fake = tmp_path / "model.json"
    fake.write_text("{}")
    with pytest.raises(ValueError, match="pinned check-in model"):
        replay._copy_checkin_model(cfg, fake, cfg.model_epoch)
    assert not cfg.checkin_dir.exists()


def test_public_cases_cover_anonymous_routes_and_a_restored_device(tmp_path):
    now = 1_797_055_463
    cfg = Config(db_path=tmp_path / "market.db", checkin_dir=tmp_path / "checkins")
    cfg.checkin_dir.mkdir()
    registry, headers = replay._device(cfg, now)
    assert registry.device(headers["Cookie"].split("=", 1)[1]) == "default"
    assert registry.matches("default", headers["X-GE-Folder"])
    assert replay.public_app.checkins_enabled(cfg, "default")
    assert not replay.public_app.checkins_enabled(cfg, "a" * 32)
    app = replay.public_app.create_public_app(
        cfg, registry=registry, clock=lambda: now, origin=replay.PUBLIC_ORIGIN
    )
    cases = replay._anonymous()
    replay._check_routes(app, cases)
    with pytest.raises(ValueError, match="/access"):
        replay._check_routes(app, [c for c in cases if c.path != "/access"])
    paths = {c.path for c in cases}
    assert set(replay.account_access.PUBLIC_FILES).issubset(paths)
    proc = SimpleNamespace(poll=lambda: None)
    log = tmp_path / "events.log"
    started = dict(event="server_started", address="127.0.0.1:9155", public=True, ingest=False)
    log.write_text(json.dumps(started))
    assert replay._address(proc, log, public=True) == "http://127.0.0.1:9155"
    log.write_text(json.dumps(started | {"ingest": True}))
    with pytest.raises(ValueError, match="loopback"):
        replay._address(proc, log, public=True)


def test_public_dashboard_settles_the_real_owner_worker_before_one_page_get(tmp_path, monkeypatch):
    now = 1_797_055_463
    cfg = Config(db_path=tmp_path / "market.db", checkin_dir=tmp_path / "checkins")
    cfg.checkin_dir.mkdir()
    replay.db.initialize_storage(cfg)
    registry, headers = replay._device(cfg, now)
    app = replay.public_app.create_public_app(
        cfg, registry=registry, clock=lambda: now, origin=replay.PUBLIC_ORIGIN
    )
    factory = replay.public_app.create_app
    with (
        replay._owner_cache(app),
        replay.TestClient(app, base_url=replay.PUBLIC_ORIGIN, follow_redirects=False) as client,
    ):
        assert client.get("/connect").status_code == 303
        assert not hasattr(app.state, "render_cache")
        client.headers.update(headers)
        assert client.get("/connect").status_code == 200
        cache = app.state.render_cache
        assert cache.policy == replay.public_app.PUBLIC_RENDER
        settle = cache.settle
        calls = []

        def watch():
            settle()
            calls.append("settled")

        monkeypatch.setattr(cache, "settle", watch)
        client.event_hooks["request"].append(lambda request: calls.append(request.url.path))
        before = replay._writes(cfg)
        _, response = replay._read(client, replay.Case("/flip?budget=100000000&slots=8"))
        assert calls == ["settled", "/flip"]
        assert response["status"] == 200
        assert replay._writes(cfg) == before
    assert replay.public_app.create_app is factory
