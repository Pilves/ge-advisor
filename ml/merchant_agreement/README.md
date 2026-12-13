# Combining scores across training lengths

The [study plan](../../research/r35/merchant-agreement-protocol.md) specifies one primary rule. Rank each order by its lowest expected GP per charged slot-hour across 55, 110, 220 and 440 trees per prediction. The secondary rule uses the arithmetic mean. All four estimates share a training run and inputs. Their range does not measure statistical confidence.

## Inspect a paper board

Use the repository root with the optional ML dependencies installed. Set `MARKET` to an immutable price backup or prepared market archive. Replace `latest` with a timestamp that includes its UTC offset to inspect a saved decision.

```sh
py=.venv/bin/python
"$py" -m ml.merchant_agreement "$MARKET" --at latest --variant minimum
"$py" -m ml.merchant_agreement "$MARKET" --at latest --variant mean
```

The other choices are `alld_55`, `alld_110`, `alld_220` and `alld_440`. The output gives all four scores on every chosen order. The account has 100M GP, eight free slots, no inventory and full purchase allowances. The command checks the study receipt, reads the saved prices and returns JSON. It cannot place trades.

## Reproduce the historical comparisons

Use the [full training grid](../merchant_training/README.md) with its unmodified reference model. In the example, `RUN` holds the market tape and five-minute panels, `GRID` contains the training study's `early` and `final` directories and replay files, and `EARLY` points to the resale weights trained before November 18. Use a fresh `OUT` directory. The account replay requires the same historical manager as the original study. Point `LAB_ROOT` at that checkout.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$LAB_ROOT"
mkdir -p "$OUT"
for period in early final
do
  ref="$EARLY"
  start=2026-11-26T00:00:00Z
  stop=2026-12-02T00:00:00Z
  if [ "$period" = final ]
  then
    ref=ml/artifacts/merchant-20261202/resale.json
    start=2026-12-02T00:00:00Z
    stop=2026-12-12T00:00:00Z
  fi
  trial="$OUT/$period-replay.json"
  "$py" -m ml.merchant_agreement.replay "$RUN/tape" "$ref" "$GRID/$period" "$trial" \
    --quotes "$RUN/dense" --start "$start" --stop "$stop" --scales g0b 0.5 1.0
  "$py" -m ml.merchant_agreement.report "$period" "$trial" \
    "$GRID/$period-replay.json" "$OUT/$period-result.json"
  "$py" -m ml.merchant_removal "$RUN/tape" "$RUN/dense" "$ref" "$GRID/$period" \
    "$trial" "$OUT/$period-remove.json" --period "$period" --item 28924
done
```

The report requires identical outcomes, including the account for each item, for every individual training length. The optional last command is a separate historical diagnostic. It first reproduces every calibrated account, then removes all candidate sizes of the specified item at every entry clock. The other orders can use the released cash and slots. It does not retrain the ranker or alter the saved prices.

For a separate placement check, use `--records` with the original private placement table instead of `--quotes` and the three scales. Start at November 18 or December 2 and use the same end dates as above. Only owner attempts with observed placement times and resolved three-day outcomes qualify. A comparison on these attempts cannot establish what an unplaced order would have earned.

Run `python3 research/r35/verify-merchant-comparisons.py agreement` to check the published aggregates and original controls without access to the private account or market archive.
