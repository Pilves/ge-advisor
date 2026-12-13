# Training length for the repricing ranker

The [experiment plan](../../research/r35/merchant-training-protocol.md) specifies how we compare more boosting rounds with more supervised training dates. All 16 variants use the original 174 inputs, four targets and cash constraints. The account manager remains unchanged.

## Inspect a paper board

Use the project root and an immutable OSRS Wiki market backup or a prepared archive with observed receipts. The optional ML dependency group is required. The initial setting uses the original full-history fit with 110 rounds.

```sh
uv sync --frozen --group ml
py=.venv/bin/python
"$py" -m ml.merchant_training "$MARKET" --capital 100000000 --at latest
"$py" -m ml.merchant_training "$MARKET" --capital 100000000 --at latest --window all --rounds 220 --json
```

Set `--window` to `7`, `14`, `28` or `all` and `--rounds` to `55`, `110`, `220` or `440`. The time can also be a dated timestamp with a UTC offset. The loader checks the four sets of fitted trees and the original resale model against the study receipt. Use only a decision after December 2, 2026 at 00:00 UTC. Historical prices and limits may have changed.

The board assumes a member account. You can restrict available funds with `--cash`, free slots with `--free`, family allowances with `--used ITEM=QTY` and already-held items with `--exclude ITEM`. A paired account checkpoint can supply restrictions with `--account-db`. Without account information the default is eight free slots with all capital and allowances available. No game interaction or write to a market or account database takes place.

## Repeat the comparison

Use the [original group matrices and unmodified manager](../merchant_groups/README.md). In these examples `RUN` holds the private archive and labels, `GROUPS_DIR` holds both original matrices and the 32-group replay outputs, and `OUT` is a fresh research directory. `EARLY` points to the resale weights fitted before November 18. The two support directories for training are the 30-minute and five-minute panels from the original study. Labels are needed to verify the identity and maturity of the supervised rows and to recalculate weights on the shorter windows. The latest 28 included dates may span more than 28 calendar days.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$LAB_ROOT"
mkdir -p "$OUT"
for period in early final
do
  ref="$EARLY"
  start=2026-11-26
  stop=2026-12-02
  earlier=()
  if [ "$period" = final ]
  then
    ref=ml/artifacts/merchant-20261202/resale.json
    start=2026-12-02
    stop=2026-12-12
    earlier=(--earlier "$OUT/early-result.json")
  fi
  "$py" -m ml.merchant_training.fit "$GROUPS_DIR/$period.parquet" \
    --reference "$ref" --labels "$RUN/resale/labels" --out "$OUT/$period"
  "$py" -m ml.merchant_training.replay "$RUN/tape" --quotes "$RUN/dense" \
    --reference "$ref" --models "$OUT/$period" --scales g0b 0.5 1.0 \
    --start "${start}T00:00:00Z" --stop "${stop}T00:00:00Z" --out "$OUT/$period-replay.json"
  "$py" -m ml.merchant_training.report "$period" --trials "$OUT/$period-replay.json" \
    --control "$GROUPS_DIR/$period-replay.json" "${earlier[@]}" --out "$OUT/$period-result.json"
  "$py" -m ml.merchant_training.learning "$GROUPS_DIR/$period.parquet" \
    --reference "$ref" --models "$OUT/$period" --labels "$RUN/resale/labels" \
    --out "$OUT/$period-learned.json"
  "$py" -m ml.merchant_training.diagnostics "$RUN/tape" --quotes "$RUN/dense" \
    --reference "$ref" --models "$OUT/$period" --start "$start" --stop "$stop" \
    --out "$OUT/$period-errors.json"
done
```

For the matched placement check, substitute `--records` and the corresponding private 72-hour outcome file for `--quotes` and its path in the last command, choose a new output path and start the earlier placement check on November 18. The real trades are selected by the player. These observations cannot establish the return on trades the player did not try.

The in-sample and later prediction errors use the capped two-hour training target. The profit comparison uses separate three-hour wallets, including tax, management actions and conservative closing marks. Never sum simulated returns from different model settings or participation assumptions.

## Reproduce the diagnostic breakdown

The [historical study](../../research/r35/merchant-training-study.md) includes two later checks. The first matches each hypothetical test order against the quantities the planner would actually consider with 100M GP. The second compares errors on fixed and independently selected eight-slot boards. Both use the same two-hour isolated targets as the original fits. Neither changes any forecast.

```sh
for period in early final
do
  ref=$EARLY
  if [ "$period" = final ]
  then
    ref=ml/artifacts/merchant-20261202/resale.json
  fi
  "$py" -m ml.merchant_pick_support "$RUN/tape" "$RUN/dense" "$ref" \
    "$OUT/$period" "$OUT/$period-support.json" --period "$period"
  "$py" -m ml.merchant_pick_check "$RUN/tape" "$RUN/dense" "$ref" \
    "$OUT/$period" "$OUT/$period-picks.json" --period "$period"
done
python3 research/r35/verify-merchant-training.py
```

In the [audit](../../research/r35/merchant-training-audit.json), `predictions` contains both checks for each evaluation period. The `support` section holds errors on the capped target, the uncapped mark, exact quantities and all orders under the 25M GP ceiling. The `picks` section shows errors on the original choices, each model's choices and those same choices scored by 110 rounds. Incomplete two-hour outcomes are excluded for every model at the same clock. The verification command checks the exported totals using the Python standard library.
