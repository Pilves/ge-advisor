# Funding up to eight bids together

[Protocol](../../research/r35/merchant-checkin-allocation-protocol.md) · [Results](../../research/r35/merchant-checkin-allocation-study.md)

The live release is unchanged. The dynamic program uses one group per shared limit family. Each state retains the number of slots used, cash spent, exact sum of binary scores and selected candidate indices. At a fixed slot count it discards states costing more for the same or less score. The audit searches complete combinations with an optimistic bound on remaining scores. Both searches prefer cheaper total cost and then earlier indices. Rebuild uses independently reconstructed family, depth and quantity constraints and the same learned scores.

Use the [price sensitivity](../checkin_fraction/README.md) market paths and the two-visit chart environment. QUEUE holds the [earlier ten-day replay](../checkin_queue/README.md), ALLOCATION is a new private directory and OUT contains this protocol and the original paper order JSON. BID_MARKET is the original market-only backup whose SHA-256 digest is in that order file. Do not substitute a later file.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -- main other rule learned small large
python -m ml.checkin_allocation.opening "$BID_MARKET" "$OUT/merchant-visits-bids.json" "$ROOT/pair.json" "$ALLOCATION"
python -m ml.checkin_allocation.replay "$STUDY" "$ROOT" "$CYCLE" "$FRACTION" "$ALLOCATION" "$@"
python -m ml.checkin_allocation.audit "$STUDY" "$ROOT" "$CYCLE" "$FRACTION" "$QUEUE/later.json" "$ALLOCATION" "$@"
python -m ml.checkin_allocation.report "$ALLOCATION" "$OUT"
python -m ml.checkin_allocation.report "$ALLOCATION" "$OUT" --check
python3 research/r35/verify-merchant-checkin-allocation.py
```

In the wallet export, **changed** counts visits where the submitted item or quantity differed from ordinary funding at the exact same account state. **Revised** also includes changes to the chosen pre-extension amounts. **Resized** counts changes to at least one retained item. Those counts can overlap. **Committed** sums GP reserved by bids at each visit. **Reference** sums what ordinary funding would have reserved on those same visits. **Idle** sums liquid cash after bid funding over the visits. Divide by the visit count for a mean.

**Score** and **available** sum the selected and reference objective values under the current policy on each account’s own state. The extension diagnostic credits ordinary funding with every discrete extension that fits within its actual allocated size. These scores cannot be compared directly to GP returns. **Daily** in the contribution table identifies UTC seconds at the start of each trading day. **By_item** identifies the item. These are two decompositions of the same profit. Do not sum them together.
