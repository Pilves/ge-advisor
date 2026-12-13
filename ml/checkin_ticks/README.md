# Changing a bid or ask by one GP

The [comparison plan](../../research/r35/merchant-checkin-ticks-protocol.md) applies a price rule to the existing selection, preserving the original funding ceiling for each item. See [the results](../../research/r35/merchant-checkin-ticks-study.md) before interpreting the difference. These modules run on historical market data only.

## Reproduction

Use the same inputs as the [purchase and resale study](../checkin_turnover/README.md) with its private TURNOVER directory. TICKS is a separate empty directory and OUT contains this protocol.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -- main sensitivity small large
python -m ml.checkin_ticks.replay "$STUDY" "$ROOT" "$CYCLE" "$TURNOVER" "$TICKS" "$@"
python -m ml.checkin_ticks.audit "$STUDY" "$ROOT" "$CYCLE" "$TURNOVER" "$TICKS" "$@"
python -m ml.checkin_ticks.report "$TICKS" "$OUT"
python -m ml.checkin_ticks.report "$TICKS" "$OUT" --check
```

With only the summary files, run `python3 research/r35/verify-merchant-checkin-ticks.py` from the repository root.

## Read the columns

The wallet export uses the [same monetary and date conventions](../checkin_turnover/README.md). The four counters raise, discount, premium and lower refer to higher bids, lower bids, higher asks and lower asks respectively. Higher bids require a smaller request. The more and less columns compare the executed units with the amount available to the original quote and quantity at that same visit. Other visits can differ if the wallet evolves differently. The item export lists the gains allocated to each item by the ordinary and paired policies for a given start, plus the paired gain minus the ordinary gain. Removing one item from those sums keeps the rest of the orders fixed.

The primary policy is paired. The purchase and listing controls restrict its scope to one side. Average takes an unpenalized mean over volume settings. Inside always seeks to buy one GP higher and sell one GP lower where the constraints permit. Raise and lower apply this last rule on purchases or sales alone. Auto is the unchanged plan.

## Checks

The independent routine uses the sum and sum of squares for the uncertainty penalty. It retrieves each historical fill directly from the market tape. It also recomputes when a sequence of ten qualifying purchases would affect the next board. The audit reapplies the existing funding code to the reconstructed account and matches the control orders against the earlier histories. Tests cover tax boundaries, individual cash ceilings, rounding and the latest observation time for the decision.
