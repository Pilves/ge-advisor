# Pick a flipping schedule

The [paper planner](flip_plan.py) gives one funded board for the way you intend to play. Its output includes the item, quantity, starting bid, planned ask, break-even ask, committed GP and expected net GP. The choice of schedule matters. A free slot has different value when you intend to place another order.

| What you will do | Use | How the planner chooses |
| --- | --- | --- |
| Keep checking offers and placing replacements | `active` | [Repriced](../research/r35/merchant-study.md) estimates GP per occupied hour under later management. It penalizes the risk that stock remains. |
| Place one board and handle sales without replacing finished trades | `single` | [GP only](../research/r35/slot-time-study.md) uses the same gain and damage estimates. It gives no extra credit for time saved. |
| Keep bid and sale prices fixed | `fixed` | [Joint passive model](../research/r35/ask-choice-study.md) chooses the stack and sale price together. It compares the original ask with an alternative retaining at least half the unit profit. |
| Bid at 20:00 UTC, return at 04:00 and handle sales until 06:00 | `overnight` | [Overnight ranker](../research/r35/overnight-ml-study.md) retains the original 5% discount and uses ML to select the items. |

These choices were made from historical experiments. The four schedules use different assumptions, so the planner never chooses a schedule by comparing their raw forecasts. The public application and the game receive no instructions from this command.

## Run locally

Use a read-only, checkpointed Wiki market backup with a dated item catalogue, five-minute and hourly receipts. Set `MARKET` to its path. Run these commands from the repository root.

```sh
uv sync --frozen --group ml
py=.venv/bin/python
"$py" -m ml.flip_plan "$MARKET" --capital 100m --style active --at latest
"$py" -m ml.flip_plan "$MARKET" --capital 100m --style single --at latest
"$py" -m ml.flip_plan "$MARKET" --capital 14m --style fixed --at latest --json
"$py" -m ml.flip_plan "$MARKET" --capital 100m --style overnight --evening 2026-12-11
```

`--at latest` scores the backup at its own last observation. The prices may be old. Omit `--at` for a current-time freshness check or use an instant with a UTC offset. The market must have sufficient recorded history. Fitted weights use a December 2, 2026 UTC cutoff. The overnight style uses a specific UTC date and needs 15 days of hourly market history.

For a partly committed account, set `--capital` to total capital, `--cash` to spendable GP, `--slots` to total slots and `--free` to the slots still open. Use `--exclude ITEM` for stock already owned and `--used ITEM=QTY` for purchases that count against a four-hour limit. These flags can repeat. The example uses item IDs 561 and 453.

```sh
"$py" -m ml.flip_plan "$MARKET" --style active --capital 100m --cash 12m \
  --free 2 --exclude 561 --used 453=500 --at latest
```

An optional `--account-db` uses restrictions from a contemporaneous account backup. The overnight research assumes a fresh eight-slot members’ board with 14M, 100M or 250M GP and two purchase windows. It rejects partial accounts. The other plans support `--f2p`, with three slots by default. Published wallet results cover members’ accounts with eight slots.

## Read the numbers

- **Full sale** is the arithmetic profit if every unit buys and sells at the quoted prices, after the correct unit tax. It is an optimistic scenario when fills are incomplete.
- **Model estimate** allows for unsuccessful attempts, partial execution and damage from remaining inventory. Each forecast is for an individual offer. Actual competing orders can use cash needed by later revisions.
- **Uncommitted GP** is cash after reserving the proposed bids. Any later increase must still fit the wallet. A cancellation can free a slot without earning GP.
- **Fixed** uses a twenty-minute purchase timeout in the test. **Single** still allows later management of the initial orders. It does not assume that a purchase also sells while the player is away.

A public price average cannot establish your queue position or whether a bid would have filled. The [matched actual attempts](../research/r35/merchant-study.md#the-owners-own-placements) gave mixed results. Keep checking quotes, limits and stock. Use the [interactive comparison](../research/r35/merchant-explorer.html), [source notes](../research/r35/merchant-strategies.md) and [tests](../tests/test_flip_plan.py) to inspect the choices.

## Use a browser

Open the [saved paper planner](../research/r35/merchant-planner.html) to view four schedules at 14M, 100M and 250M GP. Each active, single or fixed-price plan was computed separately for one through eight free slots. The three overnight boards require all eight slots. These 75 choices assume no other holdings or previously used allowances. Changing the number of free slots can change which items and stacks the model selects.

The page shows the time of each historical snapshot. Its initial estimates do not include profits from subsequent replacement trades. Check the actual price and remaining buy limit before treating a historical order as relevant. No account data or game connection is required to open the page.

Use the [exporter](plan_export.py) to make a new standalone HTML file. The evening market archive must include a catalogue already known at the chosen evening and at least 15 days of earlier hourly history. An earlier backup can meet this condition when the more recent one has replaced its catalogue. Choose an output path that does not already exist.

```sh
.venv/bin/python -m ml.plan_export "$MARKET" --at 2026-12-12T18:10:00Z \
  --evening-source "$EARLIER_MARKET" --evening 2026-12-11 --out "$RUN/planner.html"
```

The embedded data contain public item terms and expected outcomes. The links back to research refer to the adjacent study files in this repository.
