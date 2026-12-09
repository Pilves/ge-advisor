"""`python -m ge_advisor [run]` serves the app with ingest; `python -m ge_advisor quality` prints
the data-quality report from the database at GE_DB_PATH."""

import argparse
import os
import sys
import time
from contextlib import closing

import uvicorn

from ge_advisor import db, quality
from ge_advisor.config import load_config
from ge_advisor.ingest import configure_logging
from ge_advisor.web import render_cache
from ge_advisor.web.app import create_app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ge_advisor")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("run", help="serve the web app and run ingest (the default)")
    sub.add_parser(
        "public", help="serve the account-aware frontend using the existing market ingester"
    )
    sub.add_parser("quality", help="print the data-quality report")
    args = parser.parse_args(argv)
    cfg = load_config()

    if args.command == "quality":
        if not cfg.db_path.exists():
            print(f"no database at {cfg.db_path}", file=sys.stderr)
            return 1
        try:
            market = db.market_connection(cfg, readonly=True)
        except ValueError as e:
            print(f"{e}; start the app once to migrate", file=sys.stderr)
            return 1
        with closing(market) as conn:
            # Migrating is the app's job; a report must not change the schema under it.
            if pending := db.pending_migrations(conn):
                print(
                    f"database schema is behind (missing migrations {pending}): "
                    "start the app once to migrate",
                    file=sys.stderr,
                )
                return 1
            report = quality.quality_report(conn, time.time(), cfg)
        print(quality.render_text(report, cfg.display_tz))
        return 0

    configure_logging(cfg.log_level)
    if args.command == "public":
        import resource

        from ge_advisor.web.public import create_public_app

        # Each player with a page open holds about 20 files (account, stream, sockets); a
        # container's default soft limit of 1,024 runs out near 50 players.
        _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))

        uvicorn.run(
            create_public_app(cfg),
            host=cfg.host,
            port=int(os.environ.get("GE_PORT", "8711")),
            workers=1,
            log_config=None,
            access_log=False,
            timeout_graceful_shutdown=3,
        )
        return 0
    # Exactly one worker: ingest runs inside the app process and SQLite wants a single writer.
    # log_config=None keeps uvicorn from replacing the JSON handler. Open /flip/stream responses
    # never end by themselves, so shutdown waits for them only briefly.
    uvicorn.run(
        create_app(cfg, render_policy=render_cache.PRODUCTION),
        host=cfg.host,
        port=cfg.port,
        workers=1,
        log_config=None,
        timeout_graceful_shutdown=3,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
