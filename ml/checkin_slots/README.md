# Flipping with limited GE slots

[Comparison plan](../../research/r35/merchant-checkin-slots-protocol.md) · [Results](../../research/r35/merchant-checkin-slots-study.md)

Each account starts with a fixed amount of liquid GP. Between one and eight slots can be used for flipping for the whole fortnight. After settling offers, outstanding inventory needs a slot for its next sale. Only the remaining slots are available to fund bids. The app allocates any budget left after funding that board to its eligible orders. A smaller board can therefore have different quantities even where it picks the same items.

## Reproduce the accounts

Use the [price sensitivity run](../checkin_fraction/README.md) to prepare STUDY, ROOT, CYCLE and FRACTION, including all five fourteen-day reference files. Use the same frozen production ranking and weights. Set SLOTS to an empty private directory and OUT to a separate copy of the report directory containing the protocol and reference table. Only public price archives and paper orders are used.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -- main rule learned small large
python -m ml.checkin_slots.replay "$STUDY" "$ROOT" "$CYCLE" "$FRACTION" "$SLOTS" "$@"
python -m ml.checkin_slots.audit "$STUDY" "$ROOT" "$CYCLE" "$FRACTION" "$SLOTS" "$@"
python -m ml.checkin_slots.report "$SLOTS" "$OUT"
python -m ml.checkin_slots.report "$SLOTS" "$OUT" --check
```

The second pass rebuilds the two funding steps from the same model ranking and the archived menus. It verifies capacity before converting the free count to physical slots for the earlier independent ledger check. It separately reconstructs the first ten observations, including pending resales at the deadline. The ledger reads raw prices, verifies quantities and buy-limit windows, then checks intermediate cash, tax and marked balances at every visit.

## Check the released table

Run `python3 research/r35/verify-merchant-checkin-slots.py` from the project root. This checks the source digests, the comparison grid, every closing balance and every eight-slot reference against the published price study. The detailed market replay needs the original price archives.

* **slots** includes both bids and listings. **listings** counts repeat sale windows as well as new sales. **extended** counts bids above one buy allowance.
* **method** is auto for History + ML, rule for Price history and learned for ML. All three enroll in the same trial. **measured** counts fully observed bids. **tested** and **sold** are unit totals for those measured bids, including cancellations. **switched** records the Auto decision.
* **better** and **equal** are thousandths of traded volume per side. The original and gradual treatments are defined in the [price study](../../research/r35/merchant-checkin-fraction-protocol.md).
* **booked** is the realized after-tax gain. **stock** is remaining inventory at cost. **gain** includes any downward adjustment from stock to **marked**. **paid** means both cash and gain could cover the bill. The account closes before any withdrawal.
