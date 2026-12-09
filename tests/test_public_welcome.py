"""The front page and the files a visitor who is not signed in may load: what a stranger and a link
preview see, that a signed-in visitor still lands on Flip, and that the page's claims stay true."""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ge_advisor import db
from ge_advisor.accounts import DEVICE_COOKIE, DEVICE_SECONDS, Registry
from ge_advisor.config import Config
from ge_advisor.web.account_access import PUBLIC_FILES
from ge_advisor.web.public import create_public_app, provision

ORIGIN = "https://game.test"
STATIC = Path(__file__).parents[1] / "src" / "ge_advisor" / "web" / "static"
# What account-access.js and the browser proofs (r35 harnesses) look up on /access.
SCREEN_IDS = (
    "signup choose-folder link-folder folder folder-list found-text continue view-advice "
    "folder-help returning secret secret-copy game-note owner-claim message"
)


@pytest.fixture
def setup(tmp_path):
    cfg = Config(db_path=tmp_path / "market.db")
    db.initialize_storage(cfg)
    reg = Registry(tmp_path / "registry.db", provision=lambda store: provision(cfg, store))
    app = create_public_app(cfg, registry=reg, origin=ORIGIN, clock=lambda: 2_000_000_000)
    with TestClient(app, base_url=ORIGIN, follow_redirects=False) as client:
        yield cfg, reg, client


def test_a_stranger_gets_the_front_page_and_a_link_preview_that_loads(setup):
    cfg, _, client = setup
    page = client.get("/", headers={"Accept": "text/html"})
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    meta = dict(re.findall(r'<meta (?:property|name)="([^"]+)" content="([^"]*)"', page.text))
    assert meta["og:url"] == ORIGIN + "/"
    assert meta["og:image"] == ORIGIN + "/static/share.png"
    assert meta["twitter:card"] == "summary_large_image"
    assert meta["og:description"] == meta["description"] and "GE Bridge" in meta["description"]
    image = client.get(meta["og:image"])
    assert image.status_code == 200 and image.headers["content-type"] == "image/png"
    for url in (ORIGIN + "/", meta["og:image"]):
        assert client.head(url).status_code == 200, url
    # Links forward and nothing the visitor cannot load.
    assert 'href="/access"' in page.text and 'href="/access?pair"' in page.text
    assert "/static/htmx.min.js" not in page.text
    for src in re.findall(r'(?:src|href)="(/static/[^"]+)"', page.text):
        assert client.get(src).status_code == 200, src
    assert not (db.account_path(cfg).parent / "visitors").exists()


def test_a_signed_in_visitor_goes_straight_to_flip(setup):
    _, reg, client = setup
    session, _ = reg.connect("a" * 64)
    response = client.get("/", headers={"Cookie": f"{DEVICE_COOKIE}={session}"})
    assert response.status_code == 303 and response.headers["location"] == "/flip"


def test_only_the_brand_preview_and_manifest_are_public(setup):
    _, _, client = setup
    for path, (name, media_type) in PUBLIC_FILES.items():
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.headers["content-type"].startswith(media_type)
        assert response.content == (STATIC / name).read_bytes()
    for path in ("/static/connect.js", "/static/htmx.min.js", "/static/next-steps.js"):
        assert client.get(path).status_code == 401, path
    manifest = json.loads(client.get("/static/manifest.webmanifest").content)
    assert manifest["start_url"] == "/"
    for icon in manifest["icons"]:
        assert client.get(icon["src"]).status_code == 200


def test_the_connect_screens_keep_the_ids_the_script_and_proofs_drive(setup):
    _, reg, client = setup
    page = client.get("/access").text
    assert 'id="delete-account"' not in page
    for element in SCREEN_IDS.split():
        assert f'id="{element}"' in page, element
    assert 'data-redeem="redeem"' in page and 'data-redeem="recover"' in page
    session, _ = reg.connect("b" * 64)
    signed_in = client.get("/access", headers={"Cookie": f"{DEVICE_COOKIE}={session}"}).text
    assert '<a href="/access" aria-current="page">' in signed_in
    for issue in ("pair", "recovery", "collector"):
        assert f'data-issue="{issue}"' in signed_in
    assert 'id="delete-account"' in signed_in
    owner, _ = reg.connect("c" * 64, owner_claim=reg.owner_claim())
    assert (
        'id="delete-account"'
        not in client.get("/access", headers={"Cookie": f"{DEVICE_COOKIE}={owner}"}).text
    )


def test_the_front_page_claims_match_the_code(setup):
    _, _, client = setup
    text = client.get("/").text
    # Session length comes from the registry's own constant.
    assert f"renews its {DEVICE_SECONDS // 86400}-day sign-in" in text
    # "Reads its save file and trade log, nothing else": the connect script opens only those, and
    # the onboarding script opens only state.json (test_web_connect checks connect.js).
    onboarding = re.sub(r"//.*", "", (STATIC / "account-access.js").read_text())
    assert set(re.findall(r"getFileHandle\('([^']+)'\)", onboarding)) == {"state.json"}
    assert "account.json" not in onboarding
    # The character name is read for the chooser only: no request is built from the summary.
    for call in re.findall(r"accountRequest\(([^;]*)\);", onboarding):
        assert "rsn" not in call and "about" not in call and "title" not in call, call
    assert "Example, not live prices" in text
