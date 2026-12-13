# A continuous 45-day membership stress test

Read the [prior comparison plan](../../research/r35/merchant-checkin-cycle-protocol.md) and [results](../../research/r35/merchant-checkin-cycle-study.md). The old data use a later catalogue and nominal publication delays before November 17. This package is independent of live recommendations.

## Inputs

Use the ML dependencies, check-in engine and archived public-market panels from the [check-in study](../../research/r35/merchant-visits-study.md). The directory named by STUDY needs the original tape and its fwd-a extension. ROOT contains the original charts, supporting training windows, pair.json and pair.receipt.json. Use an empty, private CYCLE folder. CONTROL is the archived 28M rolling output from [the first-ten replay](../checkin_pilot/README.md). OUT is an empty report directory containing a copy of the comparison protocol under its original name.

## Reproduction

Run from the repository root with its interpreter and source code on the Python path. Use one numerical thread per process. For exact reproducibility, order training windows by integer start, purchase hours and sale hours. Sorting whole filenames as text puts 12 before 4 and changes training row order. A check using alphabetic order did not reproduce the model. Repeating the original numeric ordering reproduced all three exported regressors exactly.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m ml.checkin_cycle.early "$STUDY/tape" "$ROOT" "$CYCLE/early.json"
python -m ml.checkin_cycle.reproduce "$STUDY" "$ROOT" "$CYCLE"
python -m ml.checkin_cycle.replay "$STUDY" "$ROOT" "$CYCLE" "$CYCLE/control.json" --control "$CONTROL"
for capital in 7200000 14000000 28000000 43000000 100000000
do
  python -m ml.checkin_cycle.replay "$STUDY" "$ROOT" "$CYCLE" "$CYCLE/$capital.json" --capital "$capital"
done
python -m ml.checkin_cycle.audit "$STUDY" "$ROOT" "$CYCLE" 7200000 14000000 28000000 43000000 100000000
python -m ml.checkin_cycle.report "$CYCLE" "$OUT"
python -m ml.checkin_cycle.report "$CYCLE" "$OUT" --check
```

The reproduction step rebuilds the one missing evening chart after the first actual catalogue arrived. Missing input forbids new bids at two visits. Every other price uses only bars available before the decision under the stated timing assumptions. The audit reconstructs fills, four-hour resets, tax, inventory, working capital and payments separately from the simulator. The published files contain one record per scenario or deadline. Run `python3 research/r35/verify-merchant-checkin-cycle.py` to check the published tables with the standard library alone.
