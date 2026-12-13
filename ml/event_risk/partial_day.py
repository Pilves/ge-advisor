"""Leave the pre-catalogue part of November 17 without new bids in every control."""

import argparse
import json
from pathlib import Path

import pandas as pd

from ml.roundtrip import quotes
from ml.roundtrip.market import DAY, STEP, Market, digest, midnight


def build(tape, folder):
    day = midnight("2026-11-17")
    market = Market(tape)
    stamp = min(market.catalogues)
    token = digest(tape / "manifest.json")
    if market.meta["reconstruct_before"] != day or not day < stamp < day + DAY:
        raise ValueError("Unexpected catalogue coverage")
    if json.loads((folder / "quotes.json").read_bytes()) != dict(market=token, stride=STEP):
        raise ValueError("Unexpected market or sampling interval")
    path = quotes.path_for(folder, day)
    record = folder / "first-catalogue.json"
    if path.exists() or record.exists():
        raise ValueError("Existing day")
    rows = []
    skipped = []
    reader = quotes.Screen(market)
    for t in range(day + 30, day + DAY, STEP):
        if t <= stamp:
            skipped.append(t)
        else:
            rows.extend(reader.rows(t))
    frame = pd.DataFrame.from_records(rows, columns=quotes.FIELDS)
    if not skipped or frame.empty or frame.ts.min() <= stamp:
        raise ValueError("Expected offers only after the actual receipt")
    tmp = path.with_suffix(".partial")
    frame.to_parquet(tmp, index=False)
    read = quotes.read_day(tmp, day, STEP)
    pd.testing.assert_frame_equal(frame, read, check_exact=True)
    tmp.replace(path)
    detail = dict(
        tape=token,
        quotes=digest(path),
        code=digest(Path(__file__)),
        generator=digest(Path(quotes.__file__)),
        first_catalogue=stamp,
        first_opportunity=skipped[-1] + STEP,
        missed=len(skipped),
        times=int(frame.ts.nunique()),
        rows=len(frame),
    )
    with record.open("x") as stream:
        stream.write(json.dumps(detail, sort_keys=True) + "\n")
    print(detail, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("market", type=Path)
    parser.add_argument("folder", type=Path)
    options = parser.parse_args()
    build(options.market, options.folder)
