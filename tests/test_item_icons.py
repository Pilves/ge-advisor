"""Item pictures: the icon name from /mapping, stored with the item and turned into a wiki URL."""

import sqlite3

import pytest

from ge_advisor import db, item_icons
from ge_advisor.config import Config
from ge_advisor.wiki_api import parse_mapping

T0 = 1_795_000_000
ITEM = {"id": 4151, "name": "Abyssal whip", "members": True}


@pytest.mark.parametrize(
    ("icon", "expected"),
    [
        ("Abyssal whip.png", "https://oldschool.runescape.wiki/images/Abyssal_whip.png"),
        (
            "Abyssal dagger (p++).png",
            "https://oldschool.runescape.wiki/images/Abyssal_dagger_%28p%2B%2B%29.png",
        ),
        (
            "Adamant arrow(p) 5.png",
            "https://oldschool.runescape.wiki/images/Adamant_arrow%28p%29_5.png",
        ),
        ("Ahrim's hood.png", "https://oldschool.runescape.wiki/images/Ahrim%27s_hood.png"),
        (None, None),
        ("", None),
    ],
)
def test_url(icon, expected):
    assert item_icons.url(icon) == expected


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


def test_icons_reads_the_database_and_survives_without_one(tmp_path):
    path = tmp_path / "ge.db"
    assert item_icons.Icons(path)(4151) is None  # no database yet: no picture, no error
    cfg = Config(db_path=path)
    db.initialize_storage(cfg)
    conn = db.market_connection(cfg)
    db.upsert_items(
        conn,
        [
            (4151, "Abyssal whip", True, 70, None, None, 1, "Abyssal whip.png"),
            (2, "Cannonball", True, 11000, None, None, None),
        ],
        T0,
    )
    icons = item_icons.Icons(path)
    assert icons(4151) == "https://oldschool.runescape.wiki/images/Abyssal_whip.png"
    assert icons(2) is None
    assert icons(None) is None
    assert icons(999) is None


def test_icons_retries_an_empty_list_instead_of_keeping_it_for_an_hour(tmp_path):
    path = tmp_path / "ge.db"
    cfg = Config(db_path=path)
    db.initialize_storage(cfg)
    conn = db.market_connection(cfg)
    icons = item_icons.Icons(path)
    assert icons(4151) is None  # before the first /mapping after the upgrade
    db.upsert_items(conn, [(4151, "Abyssal whip", True, 70, None, None, 1, "Abyssal whip.png")], T0)
    assert icons(4151) is not None


def test_empty_mapping_is_loaded_once_per_page(tmp_path, monkeypatch):
    path = tmp_path / "ge.db"
    cfg = Config(db_path=path)
    db.initialize_storage(cfg)
    conn = db.market_connection(cfg)
    icons = item_icons.Icons(path)
    opens = []
    connect = sqlite3.connect

    def count_open(*args, **kwargs):
        opens.append(1)
        return connect(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", count_open)
    item_url = icons.lookup()
    assert [item_url(i) for i in range(60)] == [None] * 60
    assert len(opens) == 1
    db.upsert_items(conn, [(4151, "Abyssal whip", True, 70, None, None, 1, "Abyssal whip.png")], T0)
    assert icons.lookup()(4151) is not None
    assert item_url(4151) is None
    conn.close()


def test_icons_never_writes(tmp_path):
    path = tmp_path / "ge.db"
    cfg = Config(db_path=path)
    db.initialize_storage(cfg)
    conn = db.market_connection(cfg)
    conn.close()
    icons = item_icons.Icons(path)
    icons(1)
    with pytest.raises(sqlite3.OperationalError):
        sqlite3.connect(f"file:{path}?mode=ro", uri=True).execute("DELETE FROM items")
