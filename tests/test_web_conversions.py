"""The "Unusually good clicking" section (R27): the reference data, the hourly scan over stored
buckets, the section only while something is unusual and the owner is logged in on fresh prices,
and the "never show" control."""

import re
from contextlib import closing

import trade_fixture as web
from store_fixture import seed_connection

from ge_advisor import db, reference_data, settings
from ge_advisor.engine.conversions import HOUR, Conversion, Leg

NOW = 1_795_000_000 // HOUR * HOUR + 125  # 2 min after the hour; the newest closed hour is T0 - 1 h
T0 = NOW // HOUR * HOUR
IN, OUT, RUNE = 501, 502, 503
TEST = Conversion(
    key="test:make",
    name="Make the output",
    action="Make",
    legs="XP",
    inputs=(Leg(IN, "Input", 1),),
    consumables=(Leg(RUNE, "Rune", 1),),
    outputs=(Leg(OUT, "Output", 1),),
    byproducts=(),
    coins_out=0,
    actions_per_hour=1000,
    requirements="Magic 7, water staff",
    source="https://oldschool.runescape.wiki/w/Test",
)


def test_reference_data_is_well_formed():
    convs = reference_data.load_conversions()
    assert len({c.key for c in convs}) == len(convs) >= 50
    for c in convs:
        assert c.legs[0] in "PX" and c.legs[1] in "PX" and c.actions_per_hour > 0
        assert c.inputs and all(leg.qty > 0 for leg in c.inputs + c.consumables + c.outputs)
        assert c.requirements and c.source.startswith("https://oldschool.runescape.wiki/w/")
        if c.key.startswith("alch:"):
            assert c.outputs == () and c.coins_out > 0 and c.actions_per_hour == 1200
            assert [leg.item_id for leg in c.consumables] == [561]  # a nature rune a cast
        else:
            assert c.outputs and c.coins_out == 0


def test_hidden_conversions_round_trip_through_settings(tmp_path):
    cfg = web.make_cfg(tmp_path / "hidden.db", items=False)
    with closing(seed_connection(cfg)) as conn:
        assert settings.hidden_conversions(conn) == frozenset()
        settings.set_conversion_hidden(conn, "a", True)
        settings.set_conversion_hidden(conn, "b", True)
        settings.set_conversion_hidden(conn, "a", False)
        assert settings.hidden_conversions(conn) == {"b"}
        settings.set_conversion_hidden(conn, "b", False)
        assert conn.execute("SELECT count(*) FROM settings").fetchone()[0] == 0
        conn.execute("INSERT INTO settings VALUES ('conversions.hidden', 'not json')")
        conn.commit()
        assert settings.hidden_conversions(conn) == frozenset()


def seed(conn, spike_hours=(1, 2), hours=360):
    """Hourly buckets of TEST's legs: steady margins near 420 gp, with the output's instant-buy
    price at 1,900 in the closed hours `spike_hours` back from T0."""
    db.upsert_items(
        conn,
        [
            (IN, "Input", True, 20_000, None, None, 1),
            (OUT, "Output", True, 20_000, None, None, 1),
            (RUNE, "Rune", False, 50_000, None, None, 1),
        ],  # fmt: skip
        updated_at=T0,
    )
    for k in range(1, hours + 1):
        ts = T0 - k * HOUR
        high = 1900.0 if k in spike_hours else 1500.0 + 2 * (k % 7)
        rows = [
            (IN, 1000.0 + k % 5, 10_000, 990.0, 10_000),
            (OUT, high, 10_000, 1480.0, 10_000),
            (RUNE, 50.0, 100_000, 49.0, 100_000),
        ]
        db.upsert_buckets(conn, "1h", ts, rows, fetched_at=ts + HOUR + 60)


ROW = {
    "key": "wiki:Ring of recoil:555+564+1637->2550",
    "name": "Ring of recoil",
    "action": "Cast Lvl-1 Enchant on sapphire rings",
    "requirements": "Magic 7, water staff",
    "source": "https://oldschool.runescape.wiki/w/Lvl-1_Enchant",
    "buys": [(Leg(1637, "Sapphire ring", 1), 1210, 2500), (Leg(564, "Cosmic rune", 1), 100, 2500)],
    "sells": [(Leg(2550, "Ring of recoil", 1), 1890)],
    "coins_out": 0,
    "per_action": 470,
    "normal_action": 310,
    "per_hour": 672_100,
    "normal_hour": 443_300,
    "actions": 2500,
    "bound": "buy limit",
    "profit": 1_200_000,
    "ts": T0 - HOUR,
}


def section(page: str) -> str | None:
    match = re.search(r'<section class="panel" id="conversions".*?</section>', page, re.S)
    return match and match.group(0)
