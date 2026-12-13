# Forecasts across a purchase and the following sale

Read the [prior plan](../../research/r35/merchant-checkin-turnover-protocol.md) and [comparison](../../research/r35/merchant-checkin-turnover-study.md). The models are offline. Each estimate uses only completed historical windows, the decision chart and hypothetical quantities. Both queue assumptions are applied at every decision.

## Reproduction

Use the same environment and STUDY, ROOT, CYCLE, FRACTION and OUT inputs as in the [price sensitivity study](../checkin_fraction/README.md), with this comparison protocol in OUT. QUEUE contains the [prior queue](../checkin_queue/README.md) ten-day comparator. TURNOVER is a new private directory. Use one numerical thread. Model inputs include historical prices from the two market archives. The later catalogue used for early training and the reconstruction of early receipt times limit interpretation.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for run in first second
do
  python -m ml.checkin_turnover.train "$STUDY/tape" "$ROOT" "$TURNOVER/train-$run" "$TURNOVER/$run.json"
done
python -m ml.checkin_turnover.check_features "$STUDY" "$ROOT" "$CYCLE" "$TURNOVER"
set -- main sensitivity small large remove1 remove10
python -m ml.checkin_turnover.replay "$STUDY" "$ROOT" "$CYCLE" "$TURNOVER" "$FRACTION" "$@"
python -m ml.checkin_turnover.audit "$STUDY" "$ROOT" "$CYCLE" "$TURNOVER" "$FRACTION" "$QUEUE/later.json" "$@"
python -m ml.checkin_turnover.report "$TURNOVER" "$OUT"
python -m ml.checkin_turnover.report "$TURNOVER" "$OUT" --check
```

The feature check rebuilds historical positions, price location and sale targets from raw observations. The accounting check reconstructs the position sizes, purchase limits, after-tax revenue, cash, stock marks and the trial measurements. It matches individual bids and listings to both existing reference periods. The report exposes only simulated public-market observations and summaries. With the published files run `python3 research/r35/verify-merchant-checkin-turnover.py` from the repository root.

## Read the columns

In the wallet export the removed column is empty for the main comparisons. The numbers 556 and 27616 indicate that air runes or ancient essence were removed throughout. The ten-day rows have no payment result. The monetary values use GP. A completion requires buying something and selling all of it on the first listing. This differs from receiving the full requested amount.

The calibration export uses equal-price shares in thousandths. The through-price share is 100 thousandths for both markets. Each probability combines both scenarios by the geometric mean. The two components are available in the scores table. A start of zero aggregates both separate periods. A bin of −1 aggregates all forecasts. Bins 0 through 4 correspond to successive twenty-point probability ranges, with a value of one included in the last bin. The Brier score averages the squared difference between probability and binary outcome. Lower values are better.
