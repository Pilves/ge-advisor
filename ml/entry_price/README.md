# Choosing the first bid

The [strategy review](../../research/r35/merchant-strategies.md) links stack size to the volume a player can actually buy and sell. On a stack of 10,000, saving one GP adds 10,000 GP to the potential margin. It can also leave the offer empty. This extension of the [repriced ranker](../merchant/README.md) learns how the first bid changes both outcomes on the same historical orders. It leaves the later price manager alone.

[Results](../../research/r35/entry-price-study.md) · [Interactive comparison](../../research/r35/merchant-explorer.html#pricing) · [Protocol](../../research/r35/entry-price-protocol.md) · [Frozen choices](../../research/r35/entry-price-freeze.json)

## Inspect an opening board

Set `MARKET` to an immutable backup with the dated item catalogue, five-minute and hourly price receipts. Run from the repository root.

```sh
uv sync --frozen --group ml
py=.venv/bin/python
"$py" -m ml.entry_price "$MARKET" --capital 100m --at latest --rule joint
"$py" -m ml.entry_price "$MARKET" --capital 100m --at latest --rule original
"$py" -m ml.entry_price "$MARKET" --capital 100m --at latest --cash 12m --free 2 --json
```

The command only reads the backup and model files. `--at latest` sets the decision clock to the final market observation in the backup. Omit it to require recent data. `--cash` describes uncommitted cash within the full sizing budget. Use `--free` for currently free slots, `--exclude ITEM` for existing positions and `--used ITEM=QTY` for purchases that count against four-hour limits. A paired immutable `--account-db` can also restrict the budget. The evaluation covers 100M GP and eight members’ slots.

| Rule | Prices considered |
| --- | --- |
| `original` | Regular bid and repriced forecasts |
| `lower` | One GP less wherever eligible |
| `higher` | One GP more wherever eligible |
| `price_only` | All feasible bids, holding the predicted fractions and duration fixed when ranking |
| `joint` | All feasible bids with learned changes in profit, damage, occupied time and residual stock |

The original ladder of quantities stays fixed. Only bids from 2 to 998 GP can move, and all prices must retain a positive net margin at the original ask. The changed order must fit the individual cap, the remaining purchase limit and the funded board. At a given size the joint rule retains the original price on a score tie. Only one order per shared limit family can be selected. JSON includes the original bid, signed difference, chosen bid, ask, after-tax profit per unit, break-even ask, expected GP and estimated occupation. The forecasts displayed for `price_only` include the learned changes even though its ranking ignores them.

## What was fitted

For every eligible reference stack the label builder first reproduces the original outcome under both execution assumptions. It then changes just the bid and measures the result over the same two hours. An absent fill contributes zero profit. Changing the bid changes both the unit margin and capital at risk. Four models for each direction predict changes in the following quantities.

- Fraction of the quoted profit captured, capped at one.
- Damage as a fraction of the stack cost.
- Hours spent in the slot.
- Probability of leftover stock at two hours.

Each model uses the 174 features available at the original bid. The scorer adds the predicted changes to the repriced forecasts, bounds each value and calculates GP at the proposed terms. The portfolio optimizer maximizes the sum of expected marked GP per occupied hour, charging an extra 15 minutes weighted by the probability of stock remaining. This calculation depends on a simulated queue. Quote and volume observations cannot establish the fills of a bid a player never sent.

## Repeat the historical test

First prepare the private market, price panels, managed outcomes and pinned simulator described in the [merchant guide](../merchant/README.md). Prepare `$RUN/groups.parquet` as in the [feature group guide](../merchant_groups/README.md#reproduce-the-historical-comparisons). This uses the shared training matrix and needs no feature subset fits. Use new paths for results.

```sh
export PYTHONPATH="$PWD:$LAB" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=ml/artifacts/merchant-20261202/resale.json
"$py" -m ml.entry_price.labels "$RUN/tape" --labels "$RUN/labels" \
  --reference "$base" --out "$RUN/responses"
"$py" -m ml.entry_price.fit "$RUN/groups.parquet" --labels "$RUN/labels" \
  --reference "$base" --responses "$RUN/responses" --out "$RUN/bids.json"
"$py" -m ml.entry_price.replay "$RUN/tape" --reference "$base" \
  --weights "$RUN/bids.json" --quotes "$RUN/dense" --scales g0b 0.5 1.0 \
  --start 2026-12-02T00:00:00Z --stop 2026-12-12T00:00:00Z \
  --continuous --delays 153 221 --out "$RUN/bid-accounts.json"
```

Use the November 18 reference and training matrix to fit the earlier model first. Its response files are a subset of the same archive. The earlier evaluation runs from November 26 up to December 2 without the placement delays. Pass `--check-earlier EARLIER_BIDS EARLIER_BASE REPORT` during the December fit to compare its predecessor with predicting zero change, using the earlier frozen item histories. To check three-hour starts directly on a dated tape, omit `--quotes`, `--continuous` and `--delays` and set the start and stop to full three-hour boundaries. See [the tests](../../tests/test_entry_price.py) for the price, alignment and integrity checks.

## Check the purchase assumptions

The [fill sensitivity check](../../research/r35/merchant-fill-check.md) repeats each short start for twelve selectors. It changes just the volume credited when the bid lies below the rounded-down low-side market average on an item priced below 1,000 GP. The original bids, sales rules, patience and all rankers stay fixed. The comparator must reproduce each existing account before the changes can be interpreted.

```sh
"$py" -m ml.merchant_fill_check "$RUN/tape" --quotes "$RUN/dense" \
  --scores "$RUN/scores/100000000" --weights "$RUN/bids.json" --reference "$base" \
  --start 2026-12-02 --stop 2026-12-12 --out "$RUN/fill-check.json"
```

Use the earlier rankers and stored decisions for November 26 through December 1. The dates and market archive must match the inputs used by the [strategy comparison](../merchant/README.md). Every simulated account makes its own later decisions, so a change to the first fill can affect the entire path.
