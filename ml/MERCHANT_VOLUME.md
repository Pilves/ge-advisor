# Replay a smaller share of the market

[Results](../research/r35/merchant-volume-study.md) · [Compare](../research/r35/merchant-explorer.html#volume) · [Study plan](../research/r35/merchant-volume-protocol.md) · [Initial bid study](../research/r35/entry-price-study.md) · [Repricing model](merchant/README.md) · [Signal groups](merchant_groups/README.md)

The [volume check](merchant_volume.py) keeps the standing market, menu, fitted rankers and player constraints fixed. A simulated account may buy or sell fewer units. Subsequent funding, exposure and offer decisions follow the new history. All results are after-tax paper trades. The model cannot infer a player’s actual queue position.

Use the same pinned engine lab and market archive as the [earlier replay](roundtrip/README.md). Place the current checkout first on the Python path. The historical comparison also requires the matching [dense score panels](merchant/README.md), all 32 [signal refits](merchant_groups/README.md) and the [one GP responses](entry_price/README.md). All model files for a run must have the same training cutoff. The command checks the quote, price, market and model digests.

To verify the published results without the private archive, run `python3 research/r35/verify-merchant-volume.py` from the repository root. This checks account balances and reconstructs the earlier choice and paired comparisons. Replaying historical orders requires the research inputs described below.

## Evaluate a complete period

Set `RUN` to an offline working directory, `GROUPS_DIR` to the appropriate set of signal fits and `SCORES` to the corresponding 100M score directory. Use a new output file. The end timestamp is exclusive.

```sh
py=.venv/bin/python
"$py" -m ml.merchant_volume "$RUN/tape" --quotes "$RUN/dense" --scores "$SCORES" \
  --reference ml/artifacts/merchant-20261202/resale.json --models "$GROUPS_DIR" \
  --bids ml/artifacts/entry-price-20261202.json \
  --start 2026-12-02T00:00:00Z --stop 2026-12-12T00:00:00Z \
  --out "$RUN/volume.json"
```

For the earlier 48 starts, supply the November 18 fits and score panels, beginning November 26 and stopping at December 2. First reproduce calibrated GP for each strategy, comparing all 32 refits and the price alternatives with the existing study. Group the eight starts on each UTC date. Pass a dictionary by execution setting, then by policy, containing six daily integer GP sums to `earlier_pick`. Each setting must include native. This calculation selects the highest minimum median daily difference relative to native, then the higher calibrated GP and finally the alphabetically first key.

The forward test omits `--quotes` and `--scores`. It reconstructs the menus from dated market receipts and uses the frozen December scores. Supply `--only` followed by the chosen policy, native, repriced, set_00, set_23, priority and public, removing duplicates. A prepared market archive must include the observations needed to form prices and value remaining inventory. Runs may be partitioned on three-hour boundaries. No two partitions may reuse a start.

The price alternatives use their own expanded ladder of initial bids. The unmodified bids must reproduce the same starting prices and scores as the other policies. The sensitivity settings apply to new per-account copies of the purchase and sale participation curves. The crossing test filters execution on just the tickets that lack the required price evidence. The manager continues to observe elapsed time and the full history of published prices.

## Compare actual first fills

The optional [owner check](merchant_volume_owner.py) consumes paired offline snapshots. Use a physically earlier account checkpoint for the first period and `--frozen` to enforce its date. The December comparison uses the later checkpoint without that flag. Use the same definition of known first units as in [the earlier owner study](../research/r35/roundtrip-evidence.md).

```sh
"$py" -m ml.merchant_volume_owner "$RUN/tape" --snapshot "$MARKET_DB" \
  --account "$ACCOUNT_DB" --start 2026-12-02 --stop 2026-12-12 \
  --out "$RUN/first-units.json"
```

No order rows or identifiers leave the check. It reports counts and bounds. Posted prices and actual offer lifetimes are observations. This descriptive comparison must stay separate from a bid forecast, which cannot know how long a player will keep a future offer open.

## Check whole stacks as well as first units

Run the same two periods with `ml.merchant_units` in place of `ml.merchant_volume_owner`, changing the output filename each time. The [quantity check](../research/r35/merchant-volume-units.md) uses [reconciled buy and sell counters](owner_quantity_labels.py) and the [same exposure windows](merchant_volume_owner.py). It caps each predicted amount at the submitted quantity. Every first-unit prediction must agree with the first check. The program writes only aggregate amounts, errors and ranges, each measured as a fraction of a stack.

The [tests](../tests/test_merchant_units.py) check same-slot reuse at a shared timestamp, the exact ten-minute cutoff, partial intervals, quantity caps, uncertain outcomes and paired errors. The last check enumerates all admissible quantities and prediction pairs on a six-unit stack and compares the extrema with the endpoint formula.
