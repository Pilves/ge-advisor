"""/connect: the page that lets a browser on the game PC read GE Bridge's folder, and what its
script may send. The reader itself needs a browser to run (a harness outside the suite)."""

import re
from pathlib import Path

NOW = 1_794_906_600
SCRIPT = Path(__file__).parents[1] / "crates" / "ge-web" / "static" / "connect.js"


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
