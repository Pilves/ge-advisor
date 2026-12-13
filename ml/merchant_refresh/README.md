# Updating the repricing model

The [comparison plan](../../research/r35/merchant-refresh-protocol.md) keeps the number of boosting rounds at 110 and moves the training cutoff forward. The separate [length comparison](../merchant_training/README.md) holds the cutoff fixed. Both use the same 174 inputs, four targets and active management policy.

## Preview an order board

Run from the repository root on a saved, read-only OSRS Wiki market checkpoint or prepared archive. Install the optional ML group first. Decisions must be on or after December 12, 2026 at 00:00 UTC. An old checkpoint can have stale prices and limits.

```sh
uv sync --frozen --group ml
py=.venv/bin/python
"$py" -m ml.merchant_refresh "$MARKET" --capital 100m --variant both --at latest
"$py" -m ml.merchant_refresh "$MARKET" --capital 100m --variant original --at latest --json
```

Choose `original`, `table`, `trees` or `both`. The output records the cutoff used for training the trees and the date of the item table. Every option uses the same member account restrictions. Pass `--cash`, `--free`, `--used ITEM=QTY` and `--exclude ITEM` for current constraints, or use `--account-db` with paired backups. A default board assumes eight free slots, all capital available and no existing holdings. Nothing is sent to the game.

## Repeat the fits

Use the [original matrices](../merchant_groups/README.md) as `GROUPS_DIR`, the November 18 repriced weights as `EARLY`, and the study directory with its tape, 30-minute and five-minute panels and labels as `RUN`. Set `LAB_ROOT` to the root containing the original pinned engine lab and `OUT` to a new directory. No account data enters either fit.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$LAB_ROOT"
mkdir -p "$OUT"
base=ml/artifacts/merchant-20261202/resale.json
history=ml/artifacts/merchant-20261202/recent.json
"$py" -m ml.merchant_refresh.history "$RUN/tape" "$GROUPS_DIR/early.parquet" \
  "$GROUPS_DIR/final.parquet" "$EARLY" "$base" "$RUN/resale/labels" "$OUT/nov26.json" \
  --quotes "$RUN/train" "$RUN/dense"
"$py" -m ml.merchant_refresh.extend "$RUN/tape" "$RUN/dense" \
  "$base" "$history" "$OUT/extra.parquet"
"$py" -m ml.merchant_refresh.fit "$GROUPS_DIR/final.parquet" "$RUN/resale/labels" \
  "$base" "$OUT/extra.parquet" "$history" "$OUT/model.json"
cmp "$OUT/model.json" ml/artifacts/merchant-refresh-20261212.json
```

The November 26 fit checks that the original November 18 targets and all 174 inputs are an exact prefix of the longer training data. It reconstructs both control lookup tables, then builds a November 26 table using only earlier results. The historical December 2 refit already exists as `$base`.

The December 12 fit starts with the 233,350 original rows. It appends 40,577 orders from the next ten dates. It leaves out any previously excluded late order from December 1, even if the outcome became available later. Each added row uses the history known at the beginning of that date. All outcomes clear the two-hour embargo before the cutoff.

## Reproduce the two historical comparisons

```sh
for period in early final
do
  first=2026-11-26
  last=2026-12-02
  fresh="$OUT/nov26.json"
  if [ "$period" = final ]
  then
    first=2026-12-02
    last=2026-12-12
    fresh="$base"
  fi
  "$py" -m ml.merchant_refresh.replay "$RUN/tape" --quotes "$RUN/dense" \
    --reference "$EARLY" --newer "$fresh" --scales g0b 0.5 1.0 \
    --start "${first}T00:00:00Z" --stop "${last}T00:00:00Z" --out "$OUT/$period-replay.json"
  "$py" -m ml.merchant_refresh.report "$period" "$OUT/$period-replay.json" \
    "$GROUPS_DIR/$period-replay.json" "$OUT/$period-result.json"
done
```

The historical control is the older model in the first comparison and the fully updated model in the second. For subsequent starts pass `$base` as the reference and the registered December 12 weights as the newer model. Use the exact time range from the [receipt](../../research/r35/merchant-refresh-freeze.json), omit `--quotes` and use only `--scales g0b`. This reconstructs the new menus from their dated market evidence. No other study's result is a separate sample of those starts.
