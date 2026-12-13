# Manual GE check-ins

Open **More → Check-ins** in a browser connected to GE Bridge. The two-visit schedule uses 10:00 and 22:00 in the configured display zone. Select the lunch schedule before the morning visit if you plan to check at 14:00.

1. Open the GE and choose **Refresh plan**. Collect completed trades, cancel unfilled portions of bids that have reached their review time and refresh again. Only apply this process to inventory you intend to flip.
2. List collected stock using the new ask. Confirm your cost before accepting a loss. A break-even price can leave a slot occupied for longer.
3. Enter the new bids manually. Use **Allow resets** to leave a single funded bid in place across [GE buy-limit resets](https://oldschool.runescape.wiki/w/Grand_Exchange/Buying_limits). **One limit** uses smaller orders. Keep the GE open while entering offers and refresh whenever cash or slot use changes.
4. Return at the next visit. Check **Did my larger bids fill?** for actual purchases and linked resales. This includes other strategies. The 14-day profit total includes recorded after-tax sales with known costs across the account. It excludes unrealized gains and losses.

A paper preview ignores the account's active commitments and has no copy buttons. The synchronized screen pauses when the GE, inventory or cash is unavailable. It never credits uncollected proceeds. Bank cash needs a recent observation, and the screen shows how much to withdraw if needed. No game actions are automated.

## Checking one-GP trades

At an hourly average equal to your own price the public feed cannot tell how much of the queue is ahead of you. **Bid price → 50 GP and up** skips the cheapest bids and fills available slots from the remaining candidates. This applies only to new bids. Retain the normal exit checks on inventory.

To measure your own fills, open a live two-visit **History + ML** plan with **Allow resets**. Choose **Track these bids** before you enter the suggested bids with a 1 GP after-tax spread. This is optional and applies to this displayed plan only. The button requires a current trade log. The account saves the eligible items, unit prices, order quantities, time windows and a log continuity check. Match the exact price and full quantity before the countdown expires. A match must be placed in a later second than the save. A skipped bid and an order placed before saving never count. When you need a new plan, refresh and check which suggestions are saved.

The test uses the first ten fully observed matching buy orders in placement order. It includes cancelled bids and orders that bought nothing. For each bid the numerator counts only units bought and resold by the end of the next selling window. The denominator is all units requested. For the total, sum units across the ten bids before dividing. Results use linked transactions.

Open the GE just before the scheduled collection time and let the trade log sync through the hour. An offline sale can happen only after the sell order is placed. If the order was placed after the deadline, the sale was late. When the remaining possible times fall on both sides of the deadline, the bid stays unscored. These exclusions can change the mix of bids measured.

The test shows the after-tax profit from the on-time linked resales of measured bids. A missing cost or unknown proceeds on any of these sales makes total profit unknown. Late sales and the value of unsold units are excluded. The account-wide 14-day figure can include other trades.

Below 20% completion, **Auto** starts new live plans at 50 GP. At exactly 20% it keeps all prices. The threshold is a practical warning. It says nothing about the profitability of completed trades. **All prices** overrides the filter. Paper previews stay separate and use all prices on Auto.

**Clear this test** deletes the saved plans for the current account and restores Auto to all prices. It preserves the trade log and other settings. Up to 64 plans can be retained. No test starts from simply opening a page. An expired form, changed set of bids or server restart can require a refresh before saving.

## How the ranking works

The same price rule applies across the three rankings. Each bid uses the lower quartile of the past 24 closed hourly low prices. The ask uses the upper quartile of the highs, adjusted at tax boundaries when a lower price has the same proceeds. The bid list's ask is indicative. Recompute it when listing.

Price history replays the last 14 complete buy and sale windows for this clock. It ranks the estimated return less one standard error by GP per occupied hour. The learned score estimates net GP from three boosted tree ensembles for upside, downside and unsold stock. Remaining stock extends the time charge. History + ML takes the lower score and accepts only positive results. The model was fitted offline on 532,426 market examples with targets ending before November 18, 2026 UTC. It uses no account identifier or individual order history.

The first pass funds one stack per eligible buy-limit family. An expanded order requires a full unused allowance, enough time and spare cash after the first pass. Quantity stays within three allowances, one quarter of working capital in value and 10% of the lower quartile of historical qualifying exit volume. These are size limits. Public prices show no position in the trading queue. Even heavy trading at your exact bid may leave you with zero purchases. The membership line is a budget target.

## Operating the feature

The application registers the read-only page at `/check-ins` and two optional same-origin POST actions under `/check-ins/trial/` only with `GE_CHECKIN_DIR` configured. The private service uses its own account. The service for signed-in accounts additionally requires an empty opt-in file, provisioned by the operator under `accounts/` within that directory. Its name is the lowercase SHA-256 digest of the UTF-8 bytes of `check-ins/v1/` followed by the internal store key. Use a separate marker per approved account. The registry still authenticates requests and selects the database. Restart the service after changing the opt-in list.

The two trial actions use a short-lived form bound to the current account app. Saving rechecks the full set of eligible live bids on the server. Only these actions modify the single account setting `checkins.one-gp.v1`. No migration is required. The trial leaves existing recommendation records and GE Bridge events intact.

Mount the directory read-only to the application. The offline model must be a JSON file named after its SHA-256 digest followed by `.json`. The current digest is `1727079f097202740138ccb86b9e43c3c633580fa90b430224315926511bdf67`. The application validates the exact bytes, feature schema, tree shape and training cutoff. Absent or incompatible weights select Price history with a visible message. Withdraw the feature by unsetting the directory and restarting. The existing active-session planner is independent of this setting.

Smoke-test the private route, the signed-in route and an anonymous request. A healthy market with no recent account data gives a paused page. A positive `preview` amount requests an example. Check the model digest under **How the plan works**. Anonymous requests must never display plans. Tests use synthetic accounts and a synthetic model.
