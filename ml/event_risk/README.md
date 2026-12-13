# Major content releases and order size

Use the [retrospective plan](../../research/r35/merchant-event-protocol.md). The [results](../../research/r35/merchant-event-study.md) are for an active trading session with 100M GP and eight slots. Do not extrapolate these numbers to a person visiting twice per day.

## Inputs and procedure

Use the same pinned October scorer and control receipts as the [earlier incident report](../../research/r35/october-wallet-results.md). ARCHIVE contains the four saved control files, their hashes, fit and score inputs, and the original scorer. WORK contains the public market tape, 30-minute training quotes through November 16, five-minute quotes from November 18 and resale labelling assets. CASE is a private working directory. OUT is a new directory for the summary tables. Use the same ML dependencies and session evaluation helpers as the [round trip experiment](../roundtrip/README.md). Run each original wallet in its own isolated Python process.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$CASE/archive" "$CASE/dense"
for arm in engine frequency warm marked
do
  python -I -B ml/event_risk/october.py "$ARCHIVE" "$arm" "$CASE/archive/$arm.json"
done
python -m ml.roundtrip.fit "$WORK/tape" --panels "$WORK/train" 2026-10-09 2026-10-14 --cutoff 2026-10-15 --execution queue --out "$CASE/queue.json"
python -m ml.resale.fit "$WORK/tape" --reference "$CASE/queue.json" --panels "$WORK/train" 2026-10-09 2026-10-14 --labels "$WORK/resale/labels" --out "$CASE/repriced.json"
python -m ml.roundtrip.quotes "$WORK/tape" --start 2026-10-15 --stop 2026-11-17 --minutes 5 --jobs 1 --out "$CASE/dense"
python -m ml.event_risk.partial_day "$WORK/tape" "$CASE/dense"
python -m ml.event_risk.replay signals "$WORK/tape" "$CASE"
python -m ml.event_risk.replay score "$WORK/tape" "$CASE" --quotes "$CASE/dense" "$WORK/dense" --coarse "$WORK/train"
for part in main week0 week1 week2 week3 week4 week5 week6
do
  python -m ml.event_risk.replay "$part" "$WORK/tape" "$CASE" --quotes "$CASE/dense" "$WORK/dense"
done
python -m ml.event_risk.report "$CASE" "$ARCHIVE" "$WORK/tape" --out "$OUT"
python3 research/r35/verify-merchant-event.py
```

The general quote generator correctly refused to give November 17 morning a catalogue from later in the day. The partial-day command withholds those 114 screens for every account. It uses the original quote function only once a catalogue is available. Screens with stale inputs can still be empty. Pre-November 17 history in the market tape uses nominal receipt times and a later reference catalogue.

The report checks the original orders, closing sale and daily changes, and verifies that repeated days across periods have the same quotes, weights and scores. The separate standard-library verifier checks the released files, balances, calendar dates, contrasts and pause costs. It uses no private data.
