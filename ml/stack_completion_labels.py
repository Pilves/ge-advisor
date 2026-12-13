"""Whole-stack sales and slot clearance on a physically frozen GE Bridge event archive.

Times use the plugin's milliseconds. The joint target is the observed owner's outcome,
including actual cancellations and collection delays. A caller must supply a physical
snapshot obtained by its training cutoff. Receipt checks cannot authenticate acquisition.
"""

import sqlite3
from collections import defaultdict

from ge_advisor.config import Config

# These folds give identical offer identities, quantities and fill timestamps. Versions 4–6
# changed decant costs, forgotten inventory and bond profit respectively. Review later folds.
OFFER_FILL_VERSIONS = frozenset({3, 4, 5, 6})


def _lifecycles(conn, *, side="sell"):
    """Attach projected offer fields to the fold's slot generations, including same-ms reuse."""
    if side not in ("buy", "sell"):
        raise ValueError("Expected buy or sell")
    c = conn.cursor()
    c.row_factory = sqlite3.Row
    rows = c.execute(
        """
        SELECT e.event_id,e.t_ms,e.type,e.slot,e.received_at,o.offer_id AS head,
               json_extract(e.body,'$.side') AS side,json_extract(e.body,'$.itemId') AS item_id,
               json_extract(e.body,'$.price') AS price,json_extract(e.body,'$.total') AS total,
               json_extract(e.body,'$.done') AS done,json_extract(e.body,'$.spent') AS spent,
               json_extract(e.body,'$.offline') AS offline,json_extract(e.body,'$.since') AS since,
               json_extract(e.body,'$.unobserved') AS unobserved
        FROM ge_bridge_events e LEFT JOIN event_offers o ON o.offer_id=e.event_id
        WHERE e.slot IS NOT NULL ORDER BY e.t_ms,e.event_id
        """
    )
    active = {}
    offers = {}
    epoch_ms = Config().model_epoch * 1000
    for e in rows:
        slot, eid = e["slot"], e["event_id"]
        if e["type"] == "placed" or e["head"] is not None:
            active.pop(slot, None)
            if e["type"] == "placed" and e["side"] == side and e["t_ms"] >= epoch_ms:
                active[slot] = eid
                offers[eid] = []
        if slot in active:
            offers[active[slot]].append(e)
            if e["type"] == "cleared":
                del active[slot]
    return offers


def _fill_counters(conn, *, side="sell"):
    if side not in ("buy", "sell"):
        raise ValueError("Expected buy or sell")
    rows = conn.execute(
        """
        SELECT f.offer_id,f.event_id,sum(f.qty),sum(f.gp),
               sum(CASE WHEN f.basis='exact' THEN f.qty ELSE 0 END),
               sum(CASE WHEN f.basis='offline' THEN f.qty ELSE 0 END),
               min(f.side=o.side AND f.item_id=o.item_id AND f.qty>0 AND f.gp>=0
                   AND f.basis IN ('gap','exact','offline'))
        FROM event_fills f JOIN event_offers o ON f.offer_id=o.offer_id
        WHERE o.side=? GROUP BY f.offer_id,f.event_id
        """,
        (side,),
    )
    result = defaultdict(dict)
    for oid, eid, qty, gp, exact, offline, valid in rows:
        result[oid][eid] = qty, gp, exact, offline, valid
    return result


def _reconciled(events, ledger, fills):
    if ledger is None:
        return False
    p, last = events[0], events[-1]
    identity = ("slot", "side", "item_id", "price", "total")
    if any(ledger[k] != p[k] for k in identity) or ledger["placed_ts"] != p["t_ms"] // 1000:
        return False
    if ledger["opening"] or not (p["total"] > 0 and p["price"] > 0):
        return False
    if (ledger["done"], ledger["spent"]) != (last["done"], last["spent"]):
        return False
    done = spent = 0
    terminal = (None, None)
    seen = set()
    for e in events:
        if any(e[k] != p[k] for k in identity):
            return False
        eid = e["event_id"]
        seen.add(eid)
        qty, gp, exact, offline, valid = fills.get(eid, (0, 0, 0, 0, True))
        if (exact or offline) and (e["type"] != "fill" or bool(e["offline"]) != bool(offline)):
            return False
        if (exact and offline) or (terminal[0] is not None and (qty or gp)):
            return False
        if not valid or (e["done"] - done, e["spent"] - spent) != (qty, gp):
            return False
        done, spent = e["done"], e["spent"]
        if not 0 <= done <= p["total"]:
            return False
        if e["type"] in ("completed", "cancelled"):
            if terminal[0] not in (None, e["type"]) or (
                e["type"] == "completed" and done != p["total"]
            ):
                return False
            terminal = e["type"], e["t_ms"] // 1000
    if terminal != (ledger["ended"], ledger["ended_ts"]) or fills.keys() - seen:
        return False
    if not ledger["unobserved"]:
        clear_s = last["t_ms"] // 1000 if last["type"] == "cleared" else None
        if clear_s != ledger["cleared_ts"]:
            return False
    return True


def _outcomes(events, fills, lost, deadline):
    """Use cumulative units and explicit bounds. An unseen disappearance is never a timed clear."""
    observed = [e for e in events if not e["unobserved"]]
    total = events[0]["total"]
    full = next((e for e in observed if e["done"] == total), None)
    partial = any(e["done"] < total and e["t_ms"] > deadline for e in observed)
    cancelled = any(e["type"] == "cancelled" and e["done"] < total for e in observed)
    clear = next((e for e in observed if e["type"] == "cleared"), None)
    completed = None
    if full is not None and full["t_ms"] <= deadline:
        completed = 1
    elif cancelled or partial or (clear is not None and clear["done"] < total):
        completed = 0
    elif full is not None:
        # An exact final unit after cutoff proves the stack was unfinished at cutoff.
        # An offline batch with a known lower bound can provide the same proof.
        _, _, exact, offline, _ = fills.get(full["event_id"], (0, 0, 0, 0, True))
        if exact or (offline and full["since"] is not None and full["since"] >= deadline):
            completed = 0

    cleared = None
    if not lost and clear is not None:
        if clear["t_ms"] <= deadline:
            cleared = 1
        elif not clear["offline"] or (clear["since"] is not None and clear["since"] >= deadline):
            cleared = 0
    if cleared is None and any(e["t_ms"] > deadline for e in observed if e["type"] != "cleared"):
        # At equality another event at the same millisecond could have cleared the slot.
        cleared = 0

    if completed == 1 and cleared == 1:
        return 1, completed, cleared, "sold_and_cleared"
    if completed == 0 or cleared == 0:
        reason = "incomplete_stack"
        if cancelled:
            reason = "cancelled_with_leftovers"
        elif cleared == 0:
            reason = "slot_occupied_at_horizon"
        return 0, completed, cleared, reason
    return None, completed, cleared, "unobserved_offer" if lost else "timing_unknown"


def offers(conn, horizon=7200, *, as_of=None):
    """Yield one post-epoch posted sell per row. Outcomes are 1, 0 or None.

    `label` requires both `completed` (all units sold) and `cleared` (slot released) within
    the inclusive horizon. Only placement fields belong in predictors. The global receipt guard
    follows ml.policy_fill.labels and refuses a later physical archive at an earlier cutoff.
    """
    if type(horizon) is not int or horizon <= 0:
        raise ValueError("horizon must be a positive number of seconds")
    if as_of is not None and (type(as_of) is not int or as_of <= 0):
        raise ValueError("as_of must be a positive Unix timestamp in seconds")
    raw_id, received = conn.execute(
        "SELECT max(event_id),max(received_at) FROM ge_bridge_events"
    ).fetchone()
    cursor = conn.execute(
        "SELECT covered_to,skipped_lines,updated_at FROM ge_bridge_event_cursor WHERE id=1"
    ).fetchone()
    state = conn.execute(
        "SELECT version,last_event_id FROM event_ledger_state WHERE id=1"
    ).fetchone()
    available = max(received or 0, cursor[2] if cursor else 0)
    if as_of is not None and available > as_of:
        raise ValueError("Archive contains later receipts; use an earlier physical snapshot")
    through = cursor[0] if cursor else None
    if through is not None and as_of is not None:
        through = min(as_of, through)
    cutoff = through * 1000 if through is not None else None

    c = conn.cursor()
    c.row_factory = sqlite3.Row
    ledgers = {
        r["offer_id"]: r
        for r in c.execute(
            "SELECT offer_id,slot,side,item_id,price,total,placed_ts,opening,done,spent,"
            "ended,ended_ts,cleared_ts,unobserved FROM event_offers WHERE side='sell'"
        )
    }
    fills = _fill_counters(conn)
    for oid, events in _lifecycles(conn).items():
        p, last = events[0], events[-1]
        deadline = p["t_ms"] + 1000 * horizon
        label = completed = cleared = None
        if (
            cutoff is None
            or state is None
            or state[0] not in OFFER_FILL_VERSIONS
            or state[1] != raw_id
        ):
            reason = "coverage_unknown"
        elif cursor[1]:
            reason = "skipped_feed"
        elif p["offline"] or p["unobserved"]:
            reason = "placement_time_unknown"
        elif deadline > cutoff:
            reason = "immature"
        elif last["t_ms"] > cutoff:
            reason = "unconfirmed_observation"
        elif not _reconciled(events, ledgers.get(oid), fills[oid]):
            reason = "unreconciled_counter"
        else:
            label, completed, cleared, reason = _outcomes(
                events, fills[oid], ledgers[oid]["unobserved"], deadline
            )
        yield {
            "offer_id": oid,
            "item_id": p["item_id"],
            "price": p["price"],
            "total": p["total"],
            "placed_ts": p["t_ms"] // 1000,
            "placed_ms": p["t_ms"],
            "placed_received_at": p["received_at"],
            "placement_time_known": not (p["offline"] or p["unobserved"]),
            "available_at": available,
            "label": label,
            "completed": completed,
            "cleared": cleared,
            "reason": reason,
        }
