"""A read-only, time-indexed copy of official bulk bars for repeated offline experiments.

Rows are indexed by bucket *start*. A trade can use a row as a feature only after its
successful receipt. Nominal publication dates for backfilled history require an explicit
training boundary. Catalogue snapshots keep their own receipts, independently of bars.
"""

import argparse
import hashlib
import json
import tempfile
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np

from ge_advisor import quality
from ge_advisor.config import Config
from ml.snapshots import open_snapshot

DAY = 86400
STEP = 300
HOUR = 3600
PERIODS = {"5m": STEP, "1h": HOUR}
EPOCH = Config().model_epoch
# An all-zero row means no trades for the item. Missing market buckets have no receipt.
BAR = np.dtype([("low", "<f8"), ("lv", "<i8"), ("high", "<f8"), ("hv", "<i8")])


def midnight(value):
    return int(datetime.combine(date.fromisoformat(value), datetime.min.time(), UTC).timestamp())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def last_observation(path):
    """First second after the last published market bar in this offline source."""
    if path.is_file():
        with open_snapshot(path, market_only=True) as db:
            stamp = db.execute(
                "SELECT max(fetched_at) FROM fetch_log WHERE http_status=200 AND n_items>0 "
                "AND endpoint IN ('5m', '1h')"
            ).fetchone()[0]
    else:
        market = Market(path)
        stamp = max(int(grid.seen.max()) for grid in (market.five, market.hour))
    if not stamp:
        raise ValueError("No market bars in the checkpoint")
    return stamp + 1


def _receipts(log, step, reconstruct_before):
    """Filter each publication against observations already received at that point.

    A late backfill cannot retroactively mark an on-time bucket suspect. The 12 previous
    good buckets are chosen by market time, restricted to earlier receipts.
    """
    seen = {}
    share = Config().suspect_share
    for start, (received, n, _) in sorted(log.items()):
        if start < reconstruct_before:
            received = start + step + (15 if step == STEP else 600)
        # Match the app's warmup length for judging incomplete publications.
        past = [
            (t, count)
            for t in range(start - 2 * quality.TRAILING_N * step, start, step)
            if t in seen
            for when, count in (seen[t],)
            if when <= received
        ]
        if start not in quality.flag_suspects([*past, (start, n)], share):
            seen[start] = received, n
    return {start: when for start, (when, _) in seen.items()}


def _collect(sources, start, stop):
    catalogues, logs = {}, {p: {} for p in PERIODS}
    for index, source in enumerate(sources):
        with open_snapshot(source, market_only=True) as db:
            items = db.execute(
                "SELECT item_id,name,members,buy_limit,updated_at FROM items ORDER BY item_id"
            ).fetchall()
            if items:
                stamp = max(row[4] for row in items)
                catalogue = [list(row[:4]) for row in items]
                if catalogues.setdefault(stamp, catalogue) != catalogue:
                    raise ValueError("Conflicting catalogues with the same receipt")
            for endpoint, ts, when, count in db.execute(
                "SELECT endpoint,ts,fetched_at,n_items FROM fetch_log "
                "WHERE ts>=? AND ts<? AND n_items>0 AND http_status=200",
                (start, stop),
            ):
                step = PERIODS[endpoint]
                if when < ts + step or ts % step:
                    continue
                log = logs[endpoint]
                # Whole snapshots are tried in priority order, never splice a revised bar.
                log.setdefault(ts, (when, count, index))
    if not catalogues:
        raise ValueError("Supply at least one dated item catalogue")
    return catalogues, logs


def _write_grid(folder, period, sources, ids, log, start, stop, boundary):
    step = PERIODS[period]
    index = {item: i for i, item in enumerate(ids)}
    seen = _receipts(log, step, boundary)
    times = np.arange(start, stop, step)
    receipts = np.array([seen.get(int(t), 0) for t in times], dtype=np.int64)
    np.save(folder / f"{period}-receipts.npy", receipts)
    bars = np.lib.format.open_memmap(
        folder / f"{period}.npy", mode="w+", dtype=BAR, shape=(len(times), len(ids))
    )
    _populate(period, sources, index, log, seen, start, bars)
    bars.flush()
    return len(seen)


def _populate(period, sources, index, log, seen, start, bars, *, subset=False):
    step = PERIODS[period]
    query = f"SELECT item_id,avg_low,low_vol,avg_high,high_vol FROM bucket_{period} WHERE ts=?"
    ids = ()
    if subset:
        ids = tuple(index)
        query += f" AND item_id IN ({','.join('?' for _ in ids)})"
    for source_id, source in enumerate(sources):
        starts = [ts for ts in seen if log[ts][2] == source_id]
        if not starts:
            continue
        with open_snapshot(source, market_only=True) as db:
            db.row_factory = None
            for ts in sorted(starts):
                rows = db.execute(query, (ts, *ids)).fetchall()
                count = len(rows)
                if subset:
                    count = db.execute(
                        f"SELECT count(*) FROM bucket_{period} WHERE ts=?", (ts,)
                    ).fetchone()[0]
                if count != log[ts][1]:
                    raise ValueError(f"{period} bucket {ts} disagrees with its fetch log")
                row = bars[(ts - start) // step]
                for item, low, lv, high, hv in rows:
                    if item in index:
                        row[index[item]] = (low or 0, lv, high or 0, hv)


def prepare(sources, folder, *, start, stop, reconstruct_before=0):
    """Build fresh memory-mapped arrays. Inputs remain immutable, including on failure."""
    if start < EPOCH or start % HOUR or stop % HOUR or stop <= start:
        raise ValueError("Use a positive whole-hour window within the model epoch")
    if reconstruct_before and not start <= reconstruct_before <= stop:
        raise ValueError("Reconstruction boundary must fall inside the archive")
    if folder.exists() or not sources:
        raise ValueError("Choose a new cache directory and supply official snapshots")
    catalogues, logs = _collect(sources, start, stop)
    ids = sorted({row[0] for rows in catalogues.values() for row in rows})
    meta = {
        "start": start,
        "stop": stop,
        "reconstruct_before": reconstruct_before,
        "sources": [digest(path) for path in sources],
        "available": {},
    }
    folder.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        (stage / "items.json").write_text(json.dumps(catalogues, sort_keys=True))
        for p in PERIODS:
            meta["available"][p] = _write_grid(
                stage, p, sources, ids, logs[p], start, stop, reconstruct_before
            )
            print(f"{p} ready with {meta['available'][p]} usable buckets", flush=True)
        (stage / "manifest.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
        stage.rename(folder)
    return meta


class Grid:
    def __init__(self, start, step, bars, seen):
        self.start, self.step, self.bars, self.seen = start, step, bars, seen
        if bars.ndim != 2 or seen.shape != (len(bars),) or bars.dtype != BAR:
            raise ValueError("Invalid cached bars")
        closes = start + (np.arange(len(seen)) + 1) * step
        if ((seen != 0) & (seen < closes)).any():
            raise ValueError("Market receipt precedes bucket close")

    @classmethod
    def load(cls, path, period, start):
        bars = np.load(path / f"{period}.npy", mmap_mode="r")
        seen = np.load(path / f"{period}-receipts.npy", mmap_mode="r")
        return cls(start, PERIODS[period], bars, seen)

    @classmethod
    def recent(cls, source, period, index, log, ts, seconds, *, defer=False):
        """For one advisory decision, read only the required part of the archive."""
        step = PERIODS[period]
        stop = ts // step * step
        start = max(EPOCH, stop - seconds)
        seen = {t: r for t, r in _receipts(log, step, 0).items() if start <= t < stop and r < ts}
        receipts = np.array([seen.get(t, 0) for t in range(start, stop, step)], dtype=np.int64)
        # A deferred grid holds the receipt clock only. The screen selects the
        # subset of hourly columns after testing liquidity on the five-minute grid.
        bars = np.zeros((len(receipts), 0 if defer else len(index)), dtype=BAR)
        if not defer:
            _populate(period, [source], index, log, seen, start, bars)
        return cls(start, step, bars, receipts)

    def index(self, ts):
        return (ts - self.start) // self.step

    def known(self, ts, seconds):
        """Positions of closed and received bars in [ts - seconds, ts)."""
        lo = max(0, self.index(ts - seconds + self.step - 1))
        hi = max(0, self.index(ts))
        stamps = self.seen[lo:hi]
        return lo + np.flatnonzero((stamps > 0) & (stamps < ts))


class Market:
    def __init__(self, folder, *, as_of=None):
        self.as_of = as_of
        if as_of is not None:
            self._snapshot(folder, as_of)
            return
        self.meta = json.loads((folder / "manifest.json").read_bytes())
        self.start, self.stop = self.meta["start"], self.meta["stop"]
        raw = json.loads((folder / "items.json").read_bytes())
        self._catalogues({int(stamp): items for stamp, items in raw.items()})
        self.five = Grid.load(folder, "5m", self.start)
        self.hour = Grid.load(folder, "1h", self.start)
        for grid in (self.five, self.hour):
            if grid.bars.shape != ((self.stop - self.start) // grid.step, len(self.ids)):
                raise ValueError("Market cache shape does not match the manifest")

    def _catalogues(self, catalogues):
        self.catalogues = catalogues
        self.ids = sorted({row[0] for rows in self.catalogues.values() for row in rows})
        self.index = {item: i for i, item in enumerate(self.ids)}

    def _snapshot(self, source, ts):
        from ge_advisor.settings import load_params

        window = int(load_params("session").baseline_days * DAY)
        if ts < EPOCH + 6 * HOUR:
            raise ValueError("Not enough post-epoch data")
        self.start = max(EPOCH, ts // HOUR * HOUR - window)
        self.stop = ts
        self.meta = {"start": self.start, "stop": ts, "reconstruct_before": 0}
        raw, logs = _collect([source], max(EPOCH, self.start - 2 * quality.TRAILING_N * HOUR), ts)
        self._catalogues(raw)
        self.catalogue(ts)
        self.five = Grid.recent(source, "5m", self.index, logs["5m"], ts, 6 * HOUR)
        self.hour = Grid.recent(source, "1h", self.index, logs["1h"], ts, window, defer=True)
        self._source, self._hour_log = source, logs["1h"]

    def hourly(self, positions, indices):
        """Return the same history for a complete archive and a single-decision backup."""
        if self.as_of is None:
            return {j: self.hour.bars[positions, j] for j in indices}
        if not indices:
            return {}
        columns = {self.ids[j]: c for c, j in enumerate(indices)}
        # sqlite3 binds a NumPy integer as a blob. Keep SQL timestamps as Python ints.
        selected = (self.hour.start + positions * HOUR).tolist()
        if not (self.hour.seen[positions] > 0).all():
            raise ValueError("Hourly selection includes unknown prices")
        bars = np.zeros((len(self.hour.seen), len(columns)), dtype=BAR)
        _populate(
            "1h",
            [self._source],
            columns,
            self._hour_log,
            selected,
            self.hour.start,
            bars,
            subset=True,
        )
        return {j: bars[positions, c] for c, j in enumerate(indices)}

    def catalogue(self, ts):
        if self.as_of is not None and ts != self.as_of:
            raise ValueError("A single-decision market must use its requested timestamp")
        stamp = max((u for u in self.catalogues if u < ts), default=None)
        if stamp is None:
            if ts >= self.meta["reconstruct_before"]:
                raise ValueError("Supply a catalogue known before this decision")
            stamp = min(self.catalogues)
        return stamp, self.catalogues[stamp]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+", help="Wiki snapshots, preferred first")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=midnight, default=EPOCH)
    parser.add_argument("--stop", type=midnight, required=True, help="exclusive UTC date")
    parser.add_argument("--reconstruct-before", type=midnight, default=0, help="training only")
    args = parser.parse_args()
    prepare(
        args.sources,
        args.out,
        start=args.start,
        stop=args.stop,
        reconstruct_before=args.reconstruct_before,
    )


if __name__ == "__main__":
    main()
