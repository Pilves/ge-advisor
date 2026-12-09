"""Keep large visitor ledger rebuilds out of the public web interpreter."""

import multiprocessing
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing

from ge_advisor import db, ge_events

# Include the write-ahead log so a large import is isolated before its first checkpoint.
ISOLATE_BYTES = 8 * 1024 * 1024


def refresh_file(cfg, now):
    with closing(db.account_connection(cfg)) as conn:
        return ge_events.refresh(conn, now=now)


class LedgerWorkers:
    def __init__(self):
        self.pool = None
        self.lock = threading.Lock()

    def close(self):
        with self.lock:
            pool, self.pool = self.pool, None
        if pool is not None:
            pool.shutdown()

    def for_account(self, cfg, store_size):
        # One player can use at most one worker. A second large account has its own slot, and
        # routine requests and smaller ledgers keep using the web service while either is busy.
        account_lock = threading.Lock()

        def refresh(conn, *, now):
            if store_size() < ISOLATE_BYTES:
                return ge_events.refresh(conn, now=now)
            with account_lock:
                with self.lock:
                    if self.pool is None:
                        self.pool = ProcessPoolExecutor(
                            max_workers=2, mp_context=multiprocessing.get_context("spawn")
                        )
                    pool = self.pool
                try:
                    return pool.submit(refresh_file, cfg, now).result()
                except BrokenProcessPool as exc:
                    # Raw events were already committed. The next sync can retry the fold.
                    with self.lock:
                        if self.pool is pool:
                            self.pool = None
                    pool.shutdown(wait=False)
                    raise OSError("The ledger worker stopped; retry the update") from exc

        return refresh
