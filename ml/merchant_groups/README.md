# Isolating what each group of trader signals contributes

The [strategy review](../../research/r35/merchant-strategies.md) suggested five groups of inputs. This experiment trains the same [repriced model](../merchant/README.md) with all 32 combinations. Each refit can change the items, quantities, funding and later orders. The [study](../../research/r35/merchant-groups-study.md) reports after-tax marked GP, time and inventory. The [interactive explorer](../../research/r35/merchant-explorer.html#signals) lets you toggle a group and compare the resulting portfolios.

## Use the saved choices

Set `MARKET` to an immutable Wiki database with a dated catalogue and five-minute and hourly price receipts. The three variants are **base** for the original 122 predictors, **all** for all 174 and **selected** for the subset chosen using the six earlier dates. The earlier period selected **set_23** with 168 inputs. It keeps direction, exit support, calendar and history. The size ladder, shared purchase limits and the original size predictors still apply. The selected subset was fixed before measuring the December accounts.

```sh
uv sync --frozen --group ml
py=.venv/bin/python
"$py" -m ml.merchant_groups "$MARKET" --capital 100m --variant selected --at latest
"$py" -m ml.merchant_groups "$MARKET" --capital 14m --variant base --at latest --json
"$py" -m ml.merchant_groups "$MARKET" --capital 100m --cash 12m --free 2 --variant all --at latest
```

The planner maps each tree split back to the same named input in the original design. Full predictions must match `ml.merchant --variant repriced`. Removing a column means fitting a new tree without that input. Assigning zero to the old model’s input would be a different experiment.

The command reads only the given backup and model files. Use `--capital` for the whole sizing budget and `--cash` for cash still free. Repeat `--used ITEM=QTY` for allowance already consumed and `--exclude ITEM` for holdings. Use `--account-db` with a contemporaneous account backup. `--at latest` evaluates the backup at its own last observation. Omit it to require a recent market. The attribution study covers 100M GP and eight members’ slots. It does not establish results on other budgets.

## What the numbers mean

Each model always includes the original 122 predictors in their original order. In `set_NN`, add the following integers for the desired groups.

| Value | Group | Extra columns |
| ---: | --- | ---: |
| 1 | Direction and market movement | 9 |
| 2 | Evidence for resale | 14 |
| 4 | Calendar patterns and recurring prices | 16 |
| 8 | Proposed size against repeat volume | 6 |
| 16 | Earlier order outcomes on this item | 7 |

For example, `set_10` combines exit support and stack size. `set_31` uses all five and must reproduce the existing four ensembles exactly. `pool` averages predicted GP and charged hours separately over all 32 fits. The [group definitions](groups.py) preserve the feature order used in training.

## Reproduce the historical comparisons

Prepare the archive, eligibility panels, managed outcomes and historical simulator described in the [merchant guide](../merchant/README.md). Use a new directory for the training matrix and fits. The full pool requires all 32 files. The repository bundles only the fits needed for the prospective check. The commands below assume `RUN` points to those private research inputs and the same pinned manager is on the Python import path.

```sh
queue=ml/artifacts/roundtrip-20261202.json
base=ml/artifacts/merchant-20261202/resale.json
"$py" -m ml.merchant_groups.prepare "$RUN/tape" --labels "$RUN/labels" \
  --queue "$queue" --reference "$base" \
  --panels "$RUN/train" 2026-10-09 2026-11-17 \
  --panels "$RUN/dense" 2026-11-18 2026-12-02 --out "$RUN/groups.parquet"
"$py" -m ml.merchant_groups.fit "$RUN/groups.parquet" --reference "$base" --out "$RUN/groups"
```

For the earlier selection, use the November 18 queue and repricing fits, omit the second panel range and set new destinations. Denote the earlier repriced weights by `EARLY_BASE`, the folder of 32 earlier fits by `EARLY_MODELS` and the saved earlier merchant results by `EARLY_SESSIONS`. Run the earlier selection before the December replay. Each interval ends just before its stop. A single control file may cover all execution settings. Multiple files can be supplied when their settings are disjoint.

```sh
"$py" -m ml.merchant_groups.replay "$RUN/tape" --reference "$EARLY_BASE" \
  --models "$EARLY_MODELS" --quotes "$RUN/dense" --scales g0b 0.5 1.0 \
  --start 2026-11-26T00:00:00Z --stop 2026-12-02T00:00:00Z --out "$RUN/earlier.json"
"$py" -m ml.merchant_groups.report --period early --trials "$RUN/earlier.json" \
  --controls "$EARLY_SESSIONS" --out "$RUN/chosen.json"
"$py" -m ml.merchant_groups.replay "$RUN/tape" --reference "$base" \
  --models "$RUN/groups" --quotes "$RUN/dense" --scales g0b 0.5 1.0 \
  --start 2026-12-02T00:00:00Z --stop 2026-12-12T00:00:00Z --out "$RUN/later.json"
"$py" -m ml.merchant_groups.report --period final --trials "$RUN/later.json" \
  --controls "$RUN/sessions-100000000.json" --earlier "$RUN/chosen.json" \
  --out "$RUN/effects.json"
```

Use `--masks` on a replay to restrict it to specific fits and omit `--quotes` to reconstruct the screens from the market. The attribution report requires every fit. `ml.merchant_groups.placements` can check the selected models on a separate private, resolved placement table. It emits aggregate statistics only. Recorded bids cover a selection made by the player. There is no recorded fill for an alternative order that was never attempted.

[Protocol](../../research/r35/merchant-groups-protocol.md) · [Frozen choices](../../research/r35/merchant-groups-freeze.json) · [Tests](../../tests/test_merchant_groups.py)
