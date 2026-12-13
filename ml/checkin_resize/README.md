# Reduce the quantity of a funded bid

[Question and decision rule](../../research/r35/merchant-checkin-resize-protocol.md) · [Results](../../research/r35/merchant-checkin-resize-study.md)

The score for a proposed size is expected units bought times the indicative margin plus the probability of selling the entire purchase on the first listing times the value of one 12-hour slot. The probability of buying nothing is constant across positive sizes. The probability of clearing a purchase cannot increase with quantity under these historical volume assumptions, so adjacent predictions are pooled to enforce this. Both queue cases get equal weight in the primary rule.

## Reproduction

Use the same inputs as the [purchase and resale study](../checkin_turnover/README.md) and its audited private TURNOVER directory. HEADROOM supplies the [hindsight curves](../checkin_headroom/README.md). RESIZE is an empty private output directory. OUT contains the comparison protocol. The code only replays simulated orders.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -- main other small large
python -m ml.checkin_resize.replay "$STUDY" "$ROOT" "$CYCLE" "$TURNOVER" "$HEADROOM" "$RESIZE" "$@"
python -m ml.checkin_resize.audit "$STUDY" "$ROOT" "$CYCLE" "$TURNOVER" "$HEADROOM" "$RESIZE" "$@"
python -m ml.checkin_resize.report "$RESIZE" "$OUT"
python -m ml.checkin_resize.report "$RESIZE" "$OUT" --check
```

With only the released summary files, run `python3 research/r35/verify-merchant-checkin-resize.py`. The table carries forward the [older definitions](../checkin_turnover/README.md). Each row represents one account.

* **reduced** counts smaller bids. **affected** counts cuts that actually limited purchases at the available volume.
* **unreserved** sums the GP left out of the revised bids across all visits. The same GP may recur.
* **earlier** counts 12-hour intervals saved when comparing the actual order with the full quantity in the same position. The dates and opportunities of the whole account can also change.
* **relisted** counts sale intervals after the initial listing. **hours** includes both sides of each order.

The policy named perfect sees all the future fills on one ticket and may choose any size up to the funded amount. Profit is linear between consecutive possible sale volumes at a given holding time. The audit evaluates the ends of each such range. The tests also compare that answer to exhaustive enumeration in small cases.
