# Training on feasible order sizes

The [quantity study](../../research/r35/merchant-stacks-protocol.md) keeps the ranker, entry times and repricing policy fixed. It changes which quantities have supervised outcomes. Each new order in the 100M GP test can cost at most 25M GP. All five policies rank the same eligible orders at evaluation time.

## Inspect a paper board

From the repository root, use the optional ML dependencies and an immutable OSRS Wiki price backup or a prepared archive. Supply `latest` or a decision timestamp with a UTC offset. The loader verifies the [recorded inputs](../../research/r35/merchant-stacks-protocol.md). The board assumes eight unused slots, full purchase allowances and no existing holdings. It cannot place trades.

```sh
py=.venv/bin/python
"$py" -m ml.merchant_stacks "$MARKET" --at latest --variant all_sizes --json
```

Choose `original`, `capped`, `exact`, `nearest` or `all_sizes`. The first uses the original resale model. The other four refit all four prediction targets for 110 rounds each. Capped and exact retain eligible original quantities. Nearest and all sizes use new isolated order outcomes.

## Rebuild the samples and compare accounts

Use the [original feature study](../merchant_groups/README.md) matrices and the [repriced outcomes](../../research/r35/resale-protocol.md). In the commands below `RUN` is the private archive root, `GROUPS_DIR` holds the two matrices and original account replays, `EARLY` points to the original November 18 resale model and `OUT` is a fresh directory. Set `LAB_ROOT` to the checkout of the original execution manager. The script checks training clocks and matches every earlier row to the corresponding prefix of the longer sample. Each dated panel records the input fingerprints and counts needed for a safe restart.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$LAB_ROOT"
mkdir -p "$OUT"
full=ml/artifacts/merchant-20261202/resale.json
"$py" -m ml.merchant_stacks.prepare "$RUN/tape" "$GROUPS_DIR/final.parquet" \
  "$full" "$RUN/resale/labels" "$OUT/grid" --quotes "$RUN/train" "$RUN/dense" \
  --start 2026-10-09 --stop 2026-12-02
for period in early final
do
  ref="$EARLY"
  start=2026-11-26T00:00:00Z
  stop=2026-12-02T00:00:00Z
  if [ "$period" = final ]
  then
    ref="$full"
    start=2026-12-02T00:00:00Z
    stop=2026-12-12T00:00:00Z
  fi
  "$py" -m ml.merchant_stacks.fit "$GROUPS_DIR/$period.parquet" "$ref" \
    "$RUN/resale/labels" "$GROUPS_DIR/final.parquet" "$OUT/grid" "$OUT/$period" \
    --policies all_sizes nearest exact capped
  trial="$OUT/$period-replay.json"
  "$py" -m ml.merchant_stacks.replay "$RUN/tape" --reference "$ref" --models "$OUT/$period" \
    --quotes "$RUN/dense" --start "$start" --stop "$stop" --scales g0b 0.5 1.0 --out "$trial"
  "$py" -m ml.merchant_stacks.report "$period" "$trial" \
    "$GROUPS_DIR/$period-replay.json" "$OUT/$period-result.json"
done
```

The replay also accepts `--records` with the private owner placements in place of the quote panel and scales. Use November 18 or December 2 as the start and the same end dates as above. These checks cover only observed bids with resolved three-day outcomes. Keep private records outside the repository.

Run `python3 research/r35/verify-merchant-comparisons.py stacks` to check the model receipts, order counts and public session totals with only the standard library.
