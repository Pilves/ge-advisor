# A missed morning or evening

[Plan](../../research/r35/merchant-checkin-missed-protocol.md) · [Results and lunch comparison](../../research/r35/merchant-checkin-missed-study.md)

Use the [price response study](../checkin_fraction/README.md) with its private STUDY, ROOT, CYCLE and FRACTION directories. The archived menus in ROOT include the twelve-hour windows at 08:00 and 20:00 UTC plus the eight-hour buying window at 12:00 UTC followed by a twelve-hour sale. MISSED is an empty local output folder and OUT contains this protocol.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -- original-22 gradual-22 original-10 original-100
python -m ml.checkin_missed.replay "$STUDY" "$ROOT" "$CYCLE" "$FRACTION" "$MISSED" "$@"
python -m ml.checkin_missed.audit "$STUDY" "$ROOT" "$CYCLE" "$FRACTION" "$MISSED" "$@"
python -m ml.checkin_missed.report "$MISSED" "$OUT"
python -m ml.checkin_missed.report "$MISSED" "$OUT" --check
```

With only the released summary files, run `python3 research/r35/verify-merchant-checkin-missed.py`. The control comparison uses the [ordinary price records](../checkin_ticks/README.md) and checks that none of the reference accounts switched to the high-price filter.

## Timing and evidence

Opening a bid commits the full amount. Its original allowance clock runs from the first captured unit, even if the player misses a visit. The next actual visit settles all standing offers. Market observations are read in segments of up to twelve hours to follow the same archive transition as the controls. Volume carries across segments. The first five-minute bar is excluded once per placement. The independent audit reconstructs calendars, uses separate raw-price, allowance and cash arithmetic, and reruns the ordinary funding routine on each visit. Every offer before the first missed visit must agree exactly with the corresponding control.

## Account table

* **start** uses UTC epoch seconds. **offset** identifies the missed visit, counting the opening morning as zero. In a weekly pattern the second absence occurs fourteen visit positions later.
* **visits** counts decisions before the terminal collection. **max_gap** measures hours between visits. **long_gaps** counts intervals over twelve hours. **delayed_hours** counts extra occupied slot-hours beyond twelve within each long wait.
* **ready** counts orders already filled in full after twelve hours during those longer waits. **extra_buys** and **extra_sales** count orders that gained units from waiting longer. **late_buys** and **late_sales** count those additional units.
* **gp** is total gain after markdowns, **basis** is remaining inventory at cost, and **marked** caps each position at cost. Both cash and GP must cover the terminal bill. Prices and balances use GP.
