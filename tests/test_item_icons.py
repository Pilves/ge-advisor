"""Item pictures: the icon name from /mapping, stored with the item and turned into a wiki URL."""

import pytest

from ge_advisor import db
from ge_advisor.wiki_api import parse_mapping

T0 = 1_795_000_000
ITEM = {"id": 4151, "name": "Abyssal whip", "members": True}


@pytest.mark.parametrize(
    ("icon", "stored"),
    [
        ("Abyssal whip.png", "Abyssal whip.png"),
        (None, None),
        (7, None),
        ("", None),
        ("../secret.png", None),
        ("a\\b.png", None),
        ("x" * 201, None),
    ],
)
def test_an_odd_icon_means_no_picture_and_never_a_failed_mapping(icon, stored):
    rec = dict(ITEM) if icon is None else {**ITEM, "icon": icon}
    (row,) = parse_mapping([rec])
    assert row.icon == stored
    assert row[:3] == (4151, "Abyssal whip", True)


def test_an_item_keeps_its_icon_when_a_later_row_has_none(tmp_path):
    conn = db.connect(tmp_path / "ge.db")
    db.migrate(conn)
    db.upsert_items(conn, [(4151, "Abyssal whip", True, 70, None, None, 1, "Abyssal whip.png")], T0)
    db.upsert_items(conn, [(4151, "Abyssal whip", True, 70, None, None, 1)], T0 + 1)
    assert conn.execute("SELECT icon, updated_at FROM items").fetchone()[:] == (
        "Abyssal whip.png",
        T0 + 1,
    )
    db.upsert_items(conn, [(4151, "Abyssal whip", True, 70, None, None, 1, "Whip.png")], T0 + 2)
    assert conn.execute("SELECT icon FROM items").fetchone()[0] == "Whip.png"


def test_the_upgrade_forgets_the_mapping_etag_so_icons_are_fetched(tmp_path):
    conn = db.connect(tmp_path / "ge.db")
    for number, entry in db._pending(conn):
        if number > 27:
            break
        sql = entry.read_text(encoding="utf-8")
        conn.executescript(f"BEGIN IMMEDIATE;\n{sql}\nPRAGMA user_version = {number};\nCOMMIT;")
    db.set_poll_state(conn, "mapping", ok_at=T0, etag='"abc"')
    db.set_poll_state(conn, "latest", ok_at=T0, etag='"keep"')
    assert db.migrate(conn) >= 28
    assert db.get_poll_state(conn, "mapping")["etag"] is None
    assert db.get_poll_state(conn, "latest")["etag"] == '"keep"'
