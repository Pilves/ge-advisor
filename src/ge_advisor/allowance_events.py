"""Evidence for choosing one GE purchase stream for the rolling buy-limit window."""

import json
import sqlite3

# These are internal checkpoints, like bid_experiment.started, written in the originating
# collector transaction. Old databases simply lack them and keep using their snapshot counts.
CURSOR_KEY = "ge_allowance.cursor"
WITNESS_PREFIX = "ge_allowance.observation."


def _store(conn, key, value):
    conn.execute(
        "INSERT INTO settings(key,value_json) VALUES(?,?) ON CONFLICT(key) DO UPDATE "
        "SET value_json=excluded.value_json",
        (key, json.dumps(value, separators=(",", ":"))),
    )


def record_witness(conn, observation_id, slot, price, after, previous_at, expires_at):
    """Preserve the original counters until the corresponding positive delta expires."""
    _store(
        conn,
        WITNESS_PREFIX + str(observation_id),
        {
            "filled": slot["filled"],
            "spent": slot["spent"],
            "price": price,
            "qty": slot["qty"],
            "state": slot["state"],
            "after": after,
            "previous_at": previous_at,
            "expires_at": expires_at,
        },
    )


def record_cursor(conn, stored, packet, valid, dropped, now):
    """Record which accepted read actually reached live EOF and any file-history break."""
    previous = conn.execute("SELECT value_json FROM settings WHERE key=?", (CURSOR_KEY,)).fetchone()
    prior = json.loads(previous[0]) if previous else None
    read_ms = packet["read_at"]
    same_position = stored is not None and (packet["to"], packet["anchor"]) == (
        stored["byte_offset"],
        stored["anchor"],
    )
    if (
        prior
        and same_position
        and packet["from"] != stored["byte_offset"]
        and read_ms <= prior["read_ms"]
    ):
        # An acknowledged batch whose response was lost can be delivered again from its old start.
        return
    reset = stored is not None and packet["from"] != stored["byte_offset"] and not same_position
    dirty = reset or packet["skipped"] or dropped
    valid_time = 0 < read_ms <= (now + 1) * 1000 - 1
    clean = packet["eof"] and valid_time
    if (
        prior is None
        and stored is None
        and packet["from"] == 0
        and valid
        and valid[0]["type"] == "start"
    ):
        # We read the beginning of the file. A subsequent logged-in session must still span W.
        floor = valid[0]["t"] // 1000
    else:
        floor = prior["floor"] if prior else None
    if dirty:
        floor = None
    if clean and floor is None:
        # A partial/backlog chunk cannot date an unparseable line. The first subsequent clean
        # live-file EOF bounds all missing events that preceded it.
        floor = (read_ms + 999) // 1000
    _store(
        conn, CURSOR_KEY, {"floor": floor, "read_ms": read_ms, "received": now, "live_eof": clean}
    )


def expire_witnesses(conn, now):
    conn.execute(
        "DELETE FROM settings WHERE key GLOB ? AND json_extract(value_json,'$.expires_at')<=?",
        (WITNESS_PREFIX + "*", now),
    )


def _witness_matches(conn, observation, witness):
    at = observation["source_at"] * 1000
    # A later event inside the same truncated second could precede or follow this snapshot.
    row = conn.execute(
        "SELECT t_ms,type,body FROM ge_bridge_events WHERE slot=? AND t_ms < ? "
        "ORDER BY t_ms DESC,event_id DESC LIMIT 1",
        (observation["slot"], at + 1000),
    ).fetchone()
    if row is None or row["t_ms"] > at or row["type"] == "cleared":
        return False
    e = json.loads(row["body"])
    if (e["side"], e["itemId"], e["total"], e["done"], e["spent"], e["state"]) != (
        "buy",
        observation["item_id"],
        witness["qty"],
        witness["filled"],
        witness["spent"],
        witness["state"],
    ):
        return False
    # A fresh positive delta from the same observed episode must have arrived after the
    # preceding counters. Matching a stale trade from an identical prior offer is insufficient.
    if witness["previous_at"] is not None and row["t_ms"] < witness["previous_at"] * 1000:
        return False
    if witness["price"] and e["price"] != witness["price"]:
        return False
    if witness["after"] is not None:
        # A different or empty slot was previously observed. A prior, identical-looking
        # episode does not establish that the newly observed offer's purchases are recorded.
        opened = conn.execute(
            "SELECT offer_id,first_ts FROM event_offers WHERE slot=? AND first_ts<=? "
            "AND (cleared_ts IS NULL OR cleared_ts>=?) "
            "ORDER BY first_ts DESC,offer_id DESC LIMIT 1",
            (observation["slot"], observation["source_at"], observation["source_at"]),
        ).fetchone()
        if opened is None or opened["first_ts"] < witness["after"]:
            return False
        if (
            opened["first_ts"] == witness["after"]
            and conn.execute(
                "SELECT 1 FROM event_fills WHERE offer_id=? AND ts<=? LIMIT 1",
                (opened["offer_id"], witness["after"]),
            ).fetchone()
        ):
            return False
    return True


def covered_to(
    conn: sqlite3.Connection, now: int, window: int, max_age: int, observations, snapshot
):
    """Last verified event read for a current, continuously supported trailing window."""
    from ge_advisor import ge_events

    cur = conn.execute("SELECT value_json FROM settings WHERE key=?", (CURSOR_KEY,)).fetchone()
    if cur is None:
        return None
    state = json.loads(cur[0])
    at = state["read_ms"] // 1000
    if (
        not state["live_eof"]
        or state["floor"] is None
        or state["floor"] > now - window
        or not 0 <= now - at <= max_age
        or not 0 <= now - state["received"] <= max_age
        or (snapshot and snapshot["saved_at"] > at)
        or not ge_events.active(conn)
    ):
        return None
    latest = conn.execute("SELECT max(t_ms) FROM ge_bridge_events").fetchone()[0]
    if latest is None or latest > state["read_ms"]:
        return None
    session = conn.execute(
        "SELECT type,t_ms FROM ge_bridge_events WHERE type IN ('start','login','logout') "
        "ORDER BY t_ms DESC,event_id DESC LIMIT 1"
    ).fetchone()
    if session is None or session["type"] != "login" or session["t_ms"] > (now - window) * 1000:
        return None
    # Unobserved clears and a different offer replacing an occupied slot both cause the fold
    # to mark the previous offer unobserved. Handle an unmatched raw clear as well.
    if (
        conn.execute(
            "SELECT 1 FROM event_offers WHERE unobserved AND cleared_ts>? LIMIT 1", (now - window,)
        ).fetchone()
        or conn.execute(
            "SELECT 1 FROM ge_bridge_events WHERE type='cleared' AND t_ms>? "
            "AND json_extract(body,'$.unobserved')=1 LIMIT 1",
            ((now - window) * 1000,),
        ).fetchone()
    ):
        return None
    for obs in observations:
        witness = conn.execute(
            "SELECT value_json FROM settings WHERE key=?", (WITNESS_PREFIX + str(obs["id"]),)
        ).fetchone()
        if witness is None or not _witness_matches(conn, obs, json.loads(witness[0])):
            return None
    return at
