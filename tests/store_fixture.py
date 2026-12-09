"""Connections for synthetic fixtures that seed market prices and personal events together."""

from ge_advisor import db


def seed_connection(cfg):
    """Allow a mixed-data fixture to populate the same two files the routes actually open."""
    if not cfg.db_path.exists():
        db.initialize_storage(cfg)
    conn = db.account_connection(cfg)
    try:
        conn.execute("DETACH DATABASE market")
        conn.execute("ATTACH DATABASE ? AS market", (cfg.db_path.resolve().as_uri() + "?mode=rw",))
        conn.execute("PRAGMA market.synchronous=NORMAL")
        return conn
    except BaseException:
        conn.close()
        raise
