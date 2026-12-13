# Price a sale at the next login

[Summary and limitations](../../research/r35/merchant-checkin-sales-study.md) · [Decision plan](../../research/r35/merchant-checkin-sales-protocol.md) · [Live strategy](../../research/r35/merchant-visits-study.md)

This offline package grades alternatives to the current Check-ins ask. It cannot change a production plan. It uses the same `ge_advisor.engine` entry code as Check-ins and the continuous wallet in `ml.checkin_study`. Use the repository's ML environment and the same dated market archives. The supported historical study stores the primary archive under `$STUDY/tape` and the later December 12 checkpoint under `$STUDY/fwd-a`. `$WORK` should be an empty local output folder.

## Reproduce the baseline ranking and the sales model

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m ml.checkin_study.charts "$STUDY/tape" "$WORK/charts" \
    --start 2026-10-18 --stop 2026-11-18 --layouts twice lunch
python -m ml.checkin_study.charts "$STUDY/tape" "$WORK/charts" \
    --start 2026-11-18 --stop 2026-12-12 --layouts twice lunch optional four earlier
python -m ml.checkin_study.train "$STUDY/tape" "$WORK" "$WORK/pair.json"
python -m ml.checkin_exit.sample "$STUDY/tape" "$WORK/examples" "$WORK/charts"
python -m ml.checkin_exit.train "$STUDY/tape" "$WORK/examples" "$WORK/sales.json"
cmp "$WORK/sales.json" ml/artifacts/checkin-exit-20261118.json
sha256sum "$WORK/pair.json"
```

The expected bid model digest is `1727079f097202740138ccb86b9e43c3c633580fa90b430224315926511bdf67`. Training ends before November 18 UTC. Earlier reconstructed publication times and the first catalogue after the simulated evening can be used only in the training part. The feedback for a particular sale starts after the decision. A rising ask must never raise the predicted sale fraction or lower the predicted write-down.

## Compare the prices

```sh
python -m ml.checkin_exit.replay "$STUDY" "$WORK" "$WORK/sales.json" "$WORK/select.json" select
python -m ml.checkin_exit.replay "$STUDY" "$WORK" "$WORK/sales.json" "$WORK/later.json" later
python -m ml.checkin_exit.replay "$STUDY" "$WORK" "$WORK/sales.json" "$WORK/full.json" full
python -m ml.checkin_exit.replay "$STUDY" "$WORK" "$WORK/sales.json" "$WORK/rolling.json" rolling
python3 research/r35/verify-merchant-checkin-sales.py
```

Keep each output path unique. Select the fixed rule on the first result before scoring later dates. `quartile` is the current ask. `quartile_floor` is the earlier fixed winner and `learned` the proposed model. All settings are pairs of thousandths for strictly better and exactly equal public volume. The primary is `100-100` and the crowded-price check is `100-10`. Add `--static` for constant sizing capital, `--higher` to skip bids under 50 GP, or `--layout lunch` to add the lunch visit. The starting capital defaults to 28M GP.

The main outputs carry cash, quantities, buy limits and occupancy between visits. `paired` separately grades alternatives on the old holdings at each listing. Those hypothetical sales do not affect decisions or replenish cash. The optional `oracle` is an upper bound only. Only one summary per distinct wallet should be included when aggregating results. The eleven rolling fortnights overlap.

For a new board, `forward.snapshot` loads only the necessary public bars for the issued items. `forward.prices` requires the original quantities, prices and limit groups. Save the decisions before looking up sale outcomes. `settlement.grade` expects an object with the correct effective `begin` and `end`, a `mark(item)` returning an after-tax liquidation price and a `sell(item, ask, qty, rates)` returning the eligible volume capped to the purchase. Retain the issue time and verify it precedes the first sale bar separately.
