"""/connect: the page that lets a browser on the game PC read GE Bridge's folder, and what its
script may send. The reader itself needs a browser to run (a harness outside the suite)."""

import re
from pathlib import Path

from fastapi.testclient import TestClient

from ge_advisor.config import Config
from ge_advisor.web.app import create_app

NOW = 1_794_906_600
SCRIPT = Path(__file__).parents[1] / "src" / "ge_advisor" / "web" / "static" / "connect.js"


def test_the_page_and_its_script_are_served(tmp_path):
    cfg = Config(db_path=tmp_path / "web.db")
    with TestClient(create_app(cfg, run_ingest=False, clock=lambda: NOW)) as client:
        page = client.get("/connect")
        assert page.status_code == 200
        assert '<script type="module" src="/static/connect.js">' in page.text
        for element in ("c-pick", "c-resume", "c-stop", "c-account", "c-state", "c-error"):
            assert f'id="{element}"' in page.text
        assert "never sends your character name" in page.text
        assert '<a href="/connect" aria-current="page">Connect</a>' in page.text
        assert "ge-dashboard-sync" not in client.get("/flip").text
        script = client.get("/static/connect.js")
        assert script.status_code == 200
        assert "javascript" in script.headers["content-type"]


def test_the_script_opens_only_the_log_and_state_and_posts_only_to_the_integrations():
    code = re.sub(r"//.*", "", SCRIPT.read_text())  # comments may name what is never read
    for name in ("account.json", "advice.json", "rsn", "accountHash", "itemName", "profiles"):
        assert name not in code
    assert re.findall(r"getFileHandle\((\w+)\)", code) == ["name"]
    assert set(re.findall(r"(?<!function )fileIn\([^,]+, (\w+)\)", code)) == {"LIVE", "STATE"}
    assert set(re.findall(r"['\"](/integration/[\w/-]+)['\"]", code)) == {
        "/integration/ge-bridge-events/cursor",
        "/integration/ge-bridge-events",
        "/integration/ge-bridge",
    }
    # The folder is asked for read access only, and nothing in the script can write a file.
    assert "mode: 'read'" in code
    assert not re.search(r"createWritable|readwrite'\s*}\)|removeEntry", code)
