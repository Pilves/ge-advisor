# ml/: the model study

Published for reference. The commands below read market archives, account snapshots,
research reports (`research/rNN`) and pinned checkouts that exist only on the
author's host, and the files fitted on one account's own bids are left out.

[Check your pace and test earlier payment](checkin_payment/README.md). All 572 original wallets were replayed, comparing available cash and realized gains with the value of remaining stock. Use the private calculator.

[Choose all eight bids together](checkin_allocation/README.md). Exact optimization changed one of 4,988 decisions at the original scores. Extra weight on resets missed two renewals at the 2.2% exact-price assumption.

[Recovering a missed visit](checkin_missed/README.md) measures the value of returning four hours late compared with waiting until evening. The live guide explains the first ten bids and membership check.

[Test one-GP changes to a funded offer](checkin_ticks/README.md). Small historical gains depended on a handful of items. Coverage stayed the same.

[Try smaller bids after choosing the board](checkin_resize/README.md). At 1% exact-price volume, none of the primary cuts actually changed a purchase.

[Measure the gap to a picker with perfect information](checkin_headroom/README.md) and check the upper bound. These calculations are offline and deliberately see future prices.

[Predict the purchase and first resale together](checkin_turnover/README.md). Estimated completion probabilities improved, but the new ranking missed four payments the incumbent covered at 2.2% of equal-price volume.

[Check the effect of five-minute averages](checkin_fraction/README.md) near the posted price. At 7.2M GP the assumption changed payment counts.

Try five starting budgets and seven schedules or [compare the two ways of sizing crowded orders](checkin_queue/README.md). The calculator uses 4,235 historical wallets, including [optional lunch visits](checkin_lunch/README.md). Run `python3 research/r35/build-merchant-membership.py --check` to validate the input grid, GP totals and generated HTML.

[Check the launch calendar](event_risk/README.md) against the original five-day incident, a continuous 27-day account and six comparison weeks. This concerns the active engine.

[Compare earlier orders with the simulated volumes](checkin_observed/README.md). Cancellations limit what can be inferred about low-price orders left open overnight.

[Rehearse the full 45-day payment](checkin_cycle/README.md) with one continuous account. The October portion uses reconstructed receipt times. Check the smaller of cash and profit after any prior payments.

[Compare the first ten measured bids](checkin_pilot/README.md) with the full-account result. The completion warning can improve some weak fills without changing membership coverage.

**Morning and evening.** The two-visit study follows the same wallet through filled bids, re-listing, tax, remaining stock and a bond withdrawal. Run `python3 research/r35/verify-merchant-visits.py` to reconcile the public summaries. The [return-time sale study](checkin_exit/README.md) reruns the same bids and account rules with new asks.

[Pricing the morning sale](morning_exit/README.md) holds overnight purchases constant and compares listings on return. See the outcomes and checks before interpreting the short sales window.

[Rules without fitting](merchant_rules/README.md) runs the price-only formulas on a dated market checkpoint. The comparison checks the same quantities, outcomes and cash constraints against the learned controls.

Keeping an account active checks whether freeing slots with the four-model combination helps when proceeds can be recycled every five minutes. Run `python3 research/r35/verify-merchant-accounts.py` to reconcile the short starts and continuous comparisons.

**How long to train.** Compare 16 training settings or separate new trades from newer item history. The [training guide](merchant_training/README.md) includes a reproducible eight-slot paper board and prediction checks. The [refit guide](merchant_refresh/README.md) explains how to add only completed orders before a new cutoff.

Compare five ways to choose training quantities or [run the experiment](merchant_stacks/README.md).

[Combine four estimates](merchant_agreement/README.md) to require every training length to give a bid a positive score. Compare the six rules and what replaced the Sunfire bids.

**Try a funded paper board.** [Choose a playing schedule](FLIP_PLAN.md) and run `python -m ml.flip_plan "$MARKET" --capital 100m --style active --at latest` on a checkpointed Wiki market backup with the ML environment installed. Use `single` for one managed board, `fixed` for standing prices, or `overnight` with an evening date. The command checks cash, slots and shared allowances. It has no connection to the game.

Test seven fill assumptions · Check actual stack quantities · December 12 progress from the first prompt · Test all 32 signal combinations · [Time and slot use](slot_time/README.md) · [Initial bids](entry_price/README.md) · Why lower bids can look too profitable

**Flipping strategies, December 12.** Open the interactive study locally to compare GP, inventory, losing starts and the effect of removing a strong day. The research notes map guides and video segments to the features. [Rank a board](merchant/README.md) using price history, past outcomes for an item or the expected effect of later price changes. Separate models cover [passive ask prices](ask_choice/README.md), [overnight bids](overnight/README.md) and [raising an existing bid](revision/README.md). All are offline experiments. Historical evidence and limitations

**Round-trip planner, December 12.** Run `python -m ml.roundtrip "$MARKET" --capital 14m --free 3 --at latest` on a checkpointed Wiki market backup with the ML environment installed. It recommends a funded set of items, quantities, bids and asks. It estimates partial sales, stock left over and after-tax GP per occupied slot-hour. Select `--market-only` for another player's session or `--passive` for fixed-price offers. The live advisor is unchanged. [Planner and training guide](roundtrip/README.md) · Funded comparisons and limitations

Model fitting and evaluation run offline on checkpointed copies. The standalone hourly archive
service retrieves official historical Wiki bars into the ML data folder. Its setup and rate limits
appear under [Bounded official hourly pilot](#bounded-official-hourly-pilot). The research
hypotheses, controls, outcomes and decisions live in the study ledger. The Docker
image holds only the Rust binary, not this folder or any Python. The app only stores two **shadow scores** next to each row it shows (see
[Shadow scores in the app](#shadow-scores-in-the-app)), so real outcomes can judge them.

The December two-part ranker forecasts marked GP per occupied hour from the original ticket and its price history. The offline study includes fitted weights, a scorer for new tickets, matched comparisons with item frequency and a direct regressor, and a continuous funded replay against native ordering. Results and reproduction commands

The study starts from R22 (`~/.local/share/ge-advisor/dev/research/r22/REPORT.md`). That study
fitted models to simulated outcomes. This one checks them against **real outcomes**: your buys in
the GE Bridge event log, each linked to the row the app showed when you placed it.

## Frozen components for the combined engine scorer

These offline calls load fixed assets and accept data available when the decision is made. The engine owns funding, acquired stock, buy limits, slot occupancy, actual GP arithmetic and the fallback on `None`. Use November 18–19 for development. The shared scorer grades the reserved combination on the November 20–26 tape after November 27 at 06:00 UTC.

**Units sold on a posted ask.** `ml.frozen_ask.predict(conn, decision_ts, item_id, ask, quantity, horizon_seconds)` returns expected units sold from stock available at issue. It accepts 5–120 minutes and includes the execution discount and stack cap. The ML host keeps the verified asset at `~/.local/share/ge-advisor/ml/frozen-components/ask-20261111.npz`. The default loader validates SHA-256 `e4e38eeff95bf2061682cb8bb6ebd24f0814e5d6eb0d702f5c7436c44d9fcbe0`. Before the fit physically existed use `allow_retrospective=True` only in a declared historical reconstruction. The SQLite adapter reads prior receipts and prices from the caller’s market copy. A bulk scorer can load `FrozenAsk.load()` once and call `model.units(ts, item_id, ask, quantity, horizon_seconds, known, bars, allow_retrospective=True)`. Pass the sorted usable five-minute market starts among the previous 12 nominally published buckets, and the corresponding item’s ascending engine `Bucket` rows. An absent trade for that item in a valid market bucket is distinguishable from a missing market bucket. At 90 minutes it reduced error against the hand session sell estimate on both development dates. It still overestimated selling and its account earnings are unmeasured. Test definition · Dated metrics

For a planned 30-minute bid followed by a 90-minute sale, call `ml.frozen_ask.predict_delayed(conn, decision_ts, item_id, planned_ask, planned_quantity, 5400, start_after_seconds=1800, allow_retrospective=True)`. The reusable `model.scenario_units` takes the same fixed issue-time prices, quantity, coverage and rows as `units`, plus the delay. This projects sales strictly within minutes 30–120. Set the hypothetical available quantity before calling it and preserve the native fallback. The delayed projection uses the same frozen paths. It awaits the funded evaluation reserved for r48 V3. Integrator notes

A development replay used the frozen quantity estimates to choose the ask for native funded orders. The price change improved on the native engine over two dates but missed its prespecified opportunity gate. With closing inventory valued at the lower of cost and after-tax market price, the earlier warm ranker retained the higher return at both fill settings. Funded outcomes

**Warm ranking.** Load the phase once with `ranker = ml.ranker_refit.load_ranker("sealed")` or `ranker = ml.ranker_refit.load_ranker("validation", allow_reconstructed=True)`. Use `ranker.score_at(candidate_row, decision_ts)` to require prior local availability of the exact weights. The caller also verifies the issue-time receipts of the candidate features. A missing model or a `None` score uses the native fallback, and the issue stays in the time denominator. A registered historical reconstruction uses `ranker.score_at(candidate_row, decision_ts, allow_retrospective=True)`. Both modes require the issue's Unix UTC second to be at or after the phase start (Nov 11 or Nov 20 00:00 UTC) and to agree with `candidate_row["ts"]` when present. Existing `ranker.score(candidate_row)` remains available for untimed component diagnostics.

The sealed weights used only labels received before Nov 19 22:00 UTC. They were fitted Nov 20 at 03:12:18 UTC. The first verified immutable **local** publication of both the pinned weights and manifest on r49's shared host is the research-branch commit `738b3cb7dafe2db9216c13d54cf4a523f6a967b4` recorded at **03:19:03 UTC**. Strict scoring requires that timestamp to be earlier than the issue. The first eligible whole-hour issue was 04:00 UTC, and the first scheduled half-hour was 03:30 UTC (r49's 30-second decision offset makes its regular tick 03:30:30 UTC). An older decision can be labeled retrospective with explicit opt-in. The November 11 fit uses historical bars through its embargo and a projected November 17 catalogue. Strict scoring abstains when no immutable publication receipt exists for those specific bytes. Training windows · [Sealed training manifest](ranker_refit_assets/sealed/manifest.json)

**Drop risk and first bid fill.** For reproduction, `ml.frozen_drop.load_drop(allow_reconstruction=True).probability(item, decision_ts)` estimates a 3% decline in either of the next two hourly seller means. Supply a receipt-trimmed engine `ItemData` with hourly coverage at a whole-hour decision. The routine returns `None` on missing coverage or an unsupported clock. Its November 11 fit uses public market time with later actual acquisition. Lower error from item frequency on both dates rules out promoting the new risk model. The engine’s stress quote remains the priced downside scenario. The original bid price and first observed fill time are missing for all pre-cutoff owner bids, so the engine keeps its own first-fill statistic. Drop comparison · Bid evidence

## Half-hour sell-price outlook

Market → Price outlook shows experimental price projections computed offline on the host. The first model estimates the lowest five-minute average instant-sell price over a half-hour. A second paper study tests advance warning of a new 3% decline. Individual sellers and queued orders are unobservable. See the validation results, two-week trial and operator instructions.

## Learning which funded item to pick

The native pick model can replace the first of the engine's top five session offers when it expects more after-tax GP after charging for slot time. Native bids, asks, quantities and funding are preserved. On the initial 45 matched decisions it earned 12,967 simulated GP per occupied hour against 8,653 for the engine and 7,930 for frequency. All the switches occurred on one date. Three fire-rune trades accounted for the pooled improvement. With one shared 2.5M-GP bankroll per strategy, four-hour buy allowances and a single occupied slot, ML earned 28,417 GP/occupied hour and the engine earned 32,743. The registered November 20–26 evaluation tests whether the improvement recurs across days. Trading results and run command

## Hourly advance warnings with technical indicators

The research model estimates the chance that sellers will accept at least 3% less after a full hour of lead. It can learn a separate starting risk for each item, then adjust that risk using price momentum, moving averages, persistent selling and weakness across other items. In the first dated replay the technical version issued more accurate probabilities, while earning fewer simulated GP per occupied slot-hour than the same model without technicals. Results and trade comparisons

To score an hour, supply a complete official market checkpoint and a whole-hour UTC Unix timestamp. The dated replay uses only records received before that hour. To preserve a genuine forecast, use a unique file path in the ML data folder before the hour begins. The seal records all seven rankings and the proposed orders once.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m ml.technical_forecast "$market_copy" "$issue" --include-item-effects
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m ml.technical_forecast "$market_copy" "$issue" --seal "$ml_dir/technical-signals/forecasts/$issue.json"
```

Grade a pre-issued file from a later official checkpoint with `.venv/bin/python -m ml.technical_settlement "$later_market_copy" "$sealed_forecast"`. Hourly warning labels, two-hour trades and six-hour trades each report their own maturity and missing observations.

The locked comparison covers November 20–26, 2026 UTC. Grade it after the last six-hour trade window has settled at November 27 05:00 UTC. The test compares the technical version with the same model without technicals, item frequency and the session engine. Protocol and scoring instructions

## Commands

Run them from the repository root. The engine exists only in Rust, so `ge_advisor` comes from the
`ge-py` wheel: `scripts/setup-rust-ml` builds `target/rust-ml` with the `ml` group and the wheel.
Use `target/rust-ml/bin/python` wherever a command below or in an older report says `.venv/bin/python`
or `uv run`.

```sh
scripts/setup-rust-ml                                     # numpy, pandas, pyarrow, scikit-learn + wheel
target/rust-ml/bin/python -m ml.build <db copy>           # tables -> ~/.local/share/ge-advisor/ml/data/<db name>/
target/rust-ml/bin/python -m ml.results                   # results page: stdout + ~/.local/share/ge-advisor/ml/results/
target/rust-ml/bin/python -m ml.example_own_model         # the worked example (see "Try your own model")
target/rust-ml/bin/python -m ml.retest <db copy>          # is R22's pre-registered re-test possible yet?
target/rust-ml/bin/python -m pytest                       # the whole suite, ML tests included
```

- **The database copy.** The build opens it read-only. Use a consistent copy, such as the
  snapshots in `~/.local/share/ge-advisor/dev/`. Never point it at the live database.
- **Run time.** `ml.build` takes about a minute on a 380 MB copy: 324 buys, 5,000 shown rows and
  150,000 synthetic market bids. `--no-market` skips the market bids and takes about 25 s.
  `ml.results` takes about two minutes, most of it resampling the market bids.
- **Reproducible.** The same copy and the same arguments give the same tables and the same page.
  Seeds are fixed (28), and every split and interval is stated on the page. `manifest.json` in
  each build folder records the copy, the git revision, the table versions and the row counts.

## Historical market check

Eight dated Wiki buckets supplied independent market prices. The frozen score ranked which hypothetical bid prices the next bucket reached, including one bucket beyond the local archive. Use the actual order-log holdout to judge execution. The study also measures how fill predictions changed as more earlier orders became available. Market check and reproduction · Training sample sizes

## Reading backups after the account split

The build and the five-minute training and evaluation commands accept either an older combined
SQLite backup or an explicit pair of checkpointed backups. For split storage, pass the shared
market file as the positional database and the matching private file with `--account-db`.
The reader opens both files read-only. It checks file roles, refuses missing files, and reports
a pending WAL or rollback journal because SQLite's immutable reader would skip that data.
Use a matched pair from the same backup operation. Verify its manifest with
`ge-advisor backup verify BACKUP_DIR` before selecting the files. File roles
alone cannot establish that two independently copied databases share a capture time.

```sh
python -m ml.build market.db --account-db private.db --out dataset
python -m ml.policy_fill.study train market.db model.json --account-db private.db
python -m ml.policy_fill.study evaluate market.db model.json holdout.json --account-db private.db
python -m ml.retest market.db
```

The A8 replay readiness check uses public five-minute coverage and can read a market-only backup.
The parquet evaluator consumes the builder's output directly. Running the older one-file commands
on a historical combined backup preserves the prior study format and metrics.

## Five-minute fills under the owner's cancellation policy

Can the frozen R22 market model predict whether a placed buy receives its first unit within five
minutes? The November 19 holdout contained **27 fills in 92 resolved bids**, across 64 items.
The three directly comparable models below all saw the same bids. Lower Brier and log loss are
better. A single log-odds correction changes probabilities while preserving the ordering.

| Model | Predicted fill rate | Brier | Log loss | AUC |
|---|---:|---:|---:|---:|
| Pace thirds fitted on earlier buys | 37.0% | 0.2146 | 0.6185 | 0.563 |
| Frozen market LR8 | 36.2% | 0.1736 | 0.5241 | 0.786 |
| LR8 with an intercept fitted on earlier buys | 33.6% | 0.1704 | 0.5165 | 0.786 |

The fit used 311 resolved bids, including 123 fills, before the 06:40 UTC archive freeze on
November 19, 2026. It shifted log odds by −0.1363. The held-out slice began after the freeze
and a 65-minute embargo from the last mature training bid. Of 98 new placements, five lacked
five minutes of follow-up and one had a fill interval across the deadline. The observed fill rate
was 29.3%. Adjusted minus frozen Brier was −0.0032, with a 95% item-resampling interval of
−0.0082 to +0.0022. The interval for the −0.0442 difference versus pace was −0.0744 to −0.0175.
This partial trading day measures fill probability on placed orders. Future-day stability and
after-tax earnings remain unmeasured. The held-out report includes the pooled-rate baseline,
the full paired metrics and bounds for the unresolved bid. Fitted model and training counts
and held-out metrics and time boundaries.

Run the fixed study from the repository root against consistent, offline SQLite copies.

```sh
python -m ml.policy_fill.study train earlier-copy.db model.json
python -m ml.policy_fill.study evaluate later-copy.db model.json holdout.json
python -m ml.policy_fill.study evaluate next-copy.db ml/policy_fill/results/model.json next.json --from-day 2026-11-20
```

The project environment is sufficient. The commands use the standard library and the project's
engine. The inputs require the folded GE Bridge event log, cursor and offer/fill tables introduced
in schema 25, plus market buckets and their fetch log. A confirmed, gap-free cursor governs
maturity. An exact or time-bounded fill inside the deadline is a hit. A reconciled cancellation
with zero purchases is a miss. A fill whose timing straddles the deadline stays unknown.
The module reads a fixed SQLite file with immutable read-only access. Its output holds cohort
counts, dates, model parameters and aggregate measurements.

The base coefficients are the committed R22 LR8 table `r22-owner1117`, trained on market
observations from November 10 at 12:20 UTC through November 17 at 11:55 UTC. Prices enter
features only after the model's publication delay and a successful contemporaneous fetch.
Re-polling a bucket can erase evidence of when its earlier value was available because
`fetch_log` retains its last observation. The 324 placements common to the original two
snapshots had identical reconstructed scores. [Frozen coefficient table](tables/fill5_lr8.json).

## What is in this folder

| file | what it does |
|---|---|
| `build.py` | database copy → `offers`, `rows` and `market` parquet tables, plus `manifest.json` |
| `split.py` | walk-forward folds by UTC day with an embargo (pure Python, tested) |
| `outcomes.py` | outcome labels: first fill within a horizon, crossing labels for market bids (pure Python, tested) |
| `evaluate.py` | the evaluation every model goes through: walk-forward predictions, AUC / Brier / Spearman with item-resample intervals, calibration by decile, R22's LR8 fit, the hand rules |
| `results.py` | the results page |
| `retest.py` | stub for R22 §11's pre-registered re-test |
| `example_own_model.py` | the worked example, about 70 lines |
| `tables/` | the committed tables: `ranker_points_a8.json` (A8) and `fill5_lr8.json` (fill LR8) |

The features are **not** computed here. They come from `ge_advisor.engine.shadow`, the
same pure functions the app runs for its shadow scores. A model studied here therefore sees
exactly the numbers it would see in the app. The study also uses the app's own code for:

- the shipped fill rule (`fill_record`);
- where an offer's clock stops (`fill_record.clock_stop`);
- the engine's quote and flow numbers (`score.evaluate`).

## Leakage rules, in plain words

1. **A feature only reads data that existed at the decision time.**
   - A 5-minute bucket counts from 315 s after it starts: it closes after 300 s and the app
     fetches it about 15 s later.
   - An hourly bucket counts from 70 min after it starts.
   - Anything newer is never read. It is not merely ignored: the window functions cannot reach
     it.
   - The decision time is the placement for a buy, the first showing for a row, and 15 s past
     the hour for a market bid.
2. **An outcome only reads what happened after the decision.**
   - A buy's outcomes come from its own fills, which all happen after it was placed.
   - A market bid's outcome starts with the first 5-minute bucket that begins after the decision
     time. This skips the bucket in progress and every bucket a feature read.
3. **A model is only tested on days after the data it was fitted on.**
   - Each test day trains on rows whose outcome window had closed before the day began. This is
     the embargo: 65 min for fill labels, 6 h 5 min for profit at 6 h.
   - Settings such as the LR8's 8 terms are chosen on the training rows only.
4. **No account names.** Nothing reads one. The event tables hold item ids, prices, quantities and
   times only. Test fixtures are synthetic.
5. **Only data from the model epoch on** (2026-09-30T08:00Z). Suspect buckets (partial
   publications, `quality.suspect_buckets`) count as no trades.

Tests enforce rules 1 to 3; they do not merely assert them. See `tests/test_engine_shadow.py`,
`tests/test_ml_split_outcomes.py` and `tests/test_ml_build.py`. The last one rebuilds a database
with every bucket after the decision replaced by wild values and checks that the tables do not
change.

**Known limits**

- **Revisions.** Stored buckets are the final version. A bucket re-polled after the decision
  could have changed, but only suspect buckets are re-polled.
- **Late fetches.** In the app, a bucket the 315 s rule allows but that was fetched late counts
  as no trades for those few seconds.
- **Censored labels.** You cancel slow bids, so labels that are known lean fast. A first-fill
  label is unknown when the offer's clock stopped earlier: a cancellation, a logout, a clear, or
  the end of the log.

## The tables

Times are UTC unix seconds and prices are gp. "At t" means it is known at the decision time t;
"after" means it is an outcome.

### Features (at t), shared by all three tables

These are computed by `engine/shadow.py` from R22's `feat22`. The study checked them against
R22's own numbers on your 283 buys. They are identical, except that the hourly features differ
on 1 buy, because R22 rounded the placement time down to a 5-minute boundary.

| column | unit | meaning |
|---|---|---|
| `lv12`, `hv12` | units | instant-sell / instant-buy volume over the 12 newest known 5m buckets (one hour) |
| `ofi12`, `ofi3` | −1..1 | order-flow imbalance (hv − lv) / (hv + lv), 12 and 3 newest buckets |
| `since_low`, `since_high` | buckets | since the newest bucket with instant-sells / -buys (of 24; 24 = none) |
| `nbuck_low12`, `nbuck_high12` | count | buckets of the 12 with instant-sells / -buys |
| `persist12` | share | buckets of the 12 with both sides and avg_high > avg_low, ÷ 12 |
| `sig5`, `sig5h` | bp | std of 5m log changes of avg_low / avg_high over 24 buckets (consecutive traded pairs) |
| `move15` | log | the shipped flag's move: std of changes between traded lows of the 12, × √3 |
| `newest_low`, `med_low`, `med_high` | gp | newest instant-sell average; medians of the 12's lows / highs |
| `dev6h`, `dev24h` | log | log(med_low ÷ median low of 72 5m buckets / of 24 hourly buckets) |
| `trend24_7d` | log | log(24 h hourly median low ÷ 168 h hourly median low) |
| `turn24h_gp`, `log_turn24` | gp, log10(1+gp) | gp traded over the 24 newest known hours (both sides) |
| `min_vol`, `liq` | units, log10(1+units) | the thinner side's units in the hour |
| `touch12`, `log_touch` | units | units the touch curve (engine/fill.py) credits the bid with over the hour |
| `cross12`, `log_cross` | units | instant-sell units at or under the bid over the hour |
| `pos_new_bp`, `pos_med_bp` | bp | the bid's distance above `newest_low` (clipped ±500) / `med_low` (±1000) |
| `q_rel` | log10 | order quantity ÷ `touch12` |
| `log_bid` | log10 gp | the bid |
| `pace_h`, `dip` | hours, bool | the shipped fill rule's pace (fill_record.pace_h) and its dip flag |
| `fill5_table` | 0..1 | the committed fill LR8's probability at this bid |
| `eng_bid`, `eng_ask`, `eng_unit_profit` | gp | the engine's fresh quote at t (`score.evaluate` on the buckets known at t) |
| `eng_e_buy_rank`, `eng_e_sell_rank` | units | the engine's ranking flow (crossing volume × time-of-day × phase × 0.1) |
| `quote_rule` | | which rule priced the row's control bid: `fresh` (newest low + 1), `median` (median low + 1, the app before 2026-11-18 ~18:00Z) or `other` |
| `a8_*` | | A8's eight inputs at the row's control quote (see A8 below) |
| `a8` | gp | A8's points score: expected 6 h profit of one 3.75M slot |
| `rank_ep` | gp | the live rank score (EP2 at crossing flow) at that same slot: the hand rule A8 would replace |

The engine numbers (`eng_*`, `a8`, `rank_ep`) use the engine in the checkout, run on the
buckets known at t. `market` has no `eng_*`, `a8`, `rank_ep`, `quote_rule`, `dip` or
`fill5_table`.

### `offers.parquet`: one row per real buy offer (placed in the event log, not an opening balance)

| column | unit | when | meaning |
|---|---|---|---|
| `offer_id`, `item_id`, `placed_ts`, `day` | | at t | identity, placement time, its UTC date |
| `price`, `total`, `exempt` | gp, units | at t | your bid, order size, tax exemption |
| `link` | | at t | `app` (placed from a shown row), `none` (nothing matching was shown), `unknown` (before the exposure record), `unlinked` (no link row) |
| `rec_id`, `link_mode`, `shown_ts`, `rec_bid`, `rec_ask`, `rec_qty` | | at t | the shown row it came from |
| `expected_sold_qty`, `liquidity_tier`, `bid_arm`, `bid_ref`, `bid_test` | | at t | that row's forecast and bid-test arm |
| `stored_a8`, `stored_fill5` | | at t | the shadow scores the app stored with that row (schema 29 on; else empty) |
| `limit_source` | | at t | A8's remaining buy limit: from the shown `row`, or the `catalog` limit (limit used unknown, taken as 0) |
| feature columns | | at t | see above; the bid is `price`, the order `total` |
| `as_of` | | | the timestamp through which the collector confirmed event coverage |
| `stop_ts`, `stop_reason`, `watched_s` | | after | where the offer's clock stopped (cancelled, logout, cleared, log_end), and how long after placing |
| `first_fill_ts`, `wait_first_s`, `wait_complete_s` | s | after | first fill seen as it happened (before the stop), time to it, time to the last unit |
| `fill5`, `fill15`, `fill60` | 1/0/empty | after | first fill within 5/15/60 min; empty = censored (clock stopped first, no fill) |
| `share_60` | share | after | units filled within 60 min ÷ order; empty unless watched 60 min or completed by then |
| `share_final` | share | after | units filled by the log's end ÷ order |
| `bought_units`, `sold_units`, `held_units` | units | after | bought by the log's end; sold from this buy (FIFO trips); still held |
| `sold_cost_gp`, `sold_gross_gp`, `sold_tax_gp`, `sold_profit_gp` | gp | after | the sold units' cost, sale, tax and profit after tax |
| `quoted_unit_profit`, `kept_share` | gp, share | after | net(shown ask, or the engine's ask) − price; realised profit per sold unit ÷ that |
| `profit_6h` | gp | after | **the realised profit per pick**: units sold by 6 h at their profit, unsold units marked at the newest instant-sell price after tax, less cost; 0 for a buy that never filled; empty until the cursor covers 6 h, or when interval timing, mixed units or cost prevent valuation (shadow_scores.realised) |
| `still_open`, `still_held`, `unobserved`, `logout_within_6h` | bool | after | censoring flags. A logout within 6 h means sales while logged out are dated at the next login. |

### `rows.parquet`: one row per recommendation the app recorded as shown

- **Taken.** `taken` is true when one of your buys links to the row. Use `logged_in` to compare
  rows you could have taken: shown while you were logged in. That makes selection studiable.
- **Columns:** `rec_id`, `mode`, `item_id`, `created_ts` (the first showing, which is t), `day`,
  `last_seen_ts`, `exposures` (how many times it was recorded on screen), `rec_bid`, `rec_ask`,
  `rec_qty`, `liquidity_tier`, `buy_limit`, `remaining_limit`, `expected_sold_qty`, `bid_arm`,
  `bid_ref`, `capture`, `stored_a8`, `stored_fill5`, `logged_in`, `taken`, and the feature
  columns at the shown bid and size.
- **Retention.** The app keeps unlinked rows for 2 days only (`offer_ledger`). Each build
  therefore sees the last 2 days of rows, and older rows survive only if a buy linked to them.

### `market.parquet`: synthetic bids (R22 T2's market data)

- **When and which items.** Every hour, 15 s past the hour, on items two-sided in at least 9 of
  the 12 newest known 5m buckets. Roughly the engine's persistence gate.
- **Sample.** A third of the (time, item) pairs, drawn with a fixed seed.
- **Bids.** R22's six positions around the newest instant-sell price: `fresh` (+1 gp), `join`,
  `m25` and `m50` (25/50 bp under), `p25` (25 bp over) and `med` (the median + 1 gp).
- **Columns:** `t`, `day`, `item_id`, `position`, `bid`, `q` (one 3.75M slot capped by the buy
  limit), the features, and `fill5` / `fill15` / `fill60`.
- **Labels.** 1 when a 5m bucket starting after t traded at or under the bid within 1 / 3 / 12
  buckets; empty past the data. This label is strict: it under-counts fills near the touch.

## The two baselines and their hand rules

**Fill within 5 / 15 min** (R22 T2). Each model is scored against the hand rule it would replace:
the pace thirds the app ships (`fill_record`), refitted on the training days.

- **On your bids.** Walk-forward by day. Compared there:
  - R22's committed LR8 (`tables/fill5_lr8.json`, fitted before your log began);
  - that LR8 recalibrated on your earlier days;
  - LR8 refitted on the market bids up to 65 min before each test day;
  - an LR8 fitted on your own earlier bids, once a day has 200 labelled bids before it.
- **On the market bids.** LR8 and the thirds, refitted per day.

**Pick quality** (R22 T1's A8 points table). The question is whether a higher score goes with a
higher `profit_6h` on your linked picks.

- **Hand rule.** The live rank score (`rank_ep`).
- **Measures.** Spearman correlation with an item-resample interval, the paired difference, and
  realised profit by quintile.
- **Out of sample by time.** A8 was fitted on market data through 2026-11-17 17:55Z, and the
  links begin on 11-18.

**Intervals and verdicts.**

- **Intervals.** 95%, from resampling items: an item's offers move together.
- **"Too small to say".** A verdict says so whenever the interval of the difference includes
  zero. No gp value is claimed for the fill model: nothing in the plan reads a fill probability
  yet (R22 §5).

**What A8 is, exactly.**

- **The table.** `tables/ranker_points_a8.json` is the fit behind R22's
  `out/t1_additive_table.md`. It was exported from R22's own code and checked against R22's
  predictions: the integer points reproduce LightGBM within 2.4 gp. Its score is a base plus one
  step per feature.
- **Its inputs** are those of R22's training rows, at the row's control quote (the +1 gp quote
  before any bid-test arm):
  - one slot of `slot_cash_gp` (3.75M, R7's 30M over 8 slots), capped by the remaining buy limit;
  - `rank_ep`, the engine's EP2 at that size from its crossing-volume flow;
  - the item record κ fixed at its no-record value 1.0, a constant. R22 noted that an A8 without
    κ is untested.
- **Its domain.** A bid above 3.75M has no score.
- **On rows from before 2026-11-18 ~18:00Z.** The app then priced rows at the median quote, not
  the fresh one, while A8 was fitted at fresh quotes (see `quote_rule`).

**A simulator-based refit of A8 is out of scope here.** It needs the research replay harness:

1. R7's engine-pool replay over the new period;
2. sim4 labels;
3. R22's `t1_additive` fit;
4. the walk-forward against live.

That harness lives outside this repository and vendors engine code. Any change to the live
score, the quoting or the filters means a refit (R22 §11).

## Shadow scores in the app

- **What is scored.** When the cockpit records a shown row, `ge-ledger`'s `shadow_scores` scores it
  with the two tables. The tables are embedded from `src/ge_advisor/data/shadow/` and scored
  through the pure `ge-core` shadow module.
- **What is stored.** Migration 0029 adds, to `screener_recommendations`:
  - `shadow_a8` (integer gp), `shadow_fill5` (0..1);
  - `shadow_a8_version`, `shadow_fill5_version`.

  A row keeps the scores of its first showing, so a score never reads the market after it. A buy
  linked to the row gets the same four columns in `event_offer_links`.
- **When a score is NULL.** A table that is missing or malformed, or any error while scoring,
  gives NULL scores and nothing else: the page and the recorded row are otherwise unchanged
  (tested).
- **The ranking never reads them.** `tests/test_shadow_scores.py` checks that importing the
  screener, the trade log and every other engine module never loads the shadow modules.
- **On /calibration**, the "Shadow models" panel shows, for each model:
  - the scored buys;
  - realised profit per pick by third of A8;
  - the observed first-fill rate by third of the predicted chance (the same Kaplan–Meier clock as
    the bid test).

**Changing a table**

1. Commit the new JSON in `ml/tables/` with a new `version`.
2. Copy it to `src/ge_advisor/data/shadow/`. A test fails while the two copies differ.

Only promote a table you mean to shadow: the owner decides (DECISIONS 140). `ml.evaluate.lr8`
returns a fit in the table format.

## The pre-registered re-test (R22 §11)

The procedure and the decision rule were written down before the data exists. **Do not re-tune
them.**

1. Take a database snapshot whose 5m buckets cover at least two new weeks after 2026-11-18:
   2026-11-19 00:00Z to 2026-12-03 06:05Z, including A8's 6 h label window. 5m retention is 30
   days, so one snapshot taken after 2026-12-03 06:05Z holds it.
2. Re-run R22's `t1_build`, `t1_model`, `t1_additive` and `t1_shipped` on it, with A8 exactly as
   in `t1_additive.py`: the same 8 features, the same monotone signs, 16 bins, the label
   touch:0.5 with the ask resting 6 h, and inner early stopping. Change nothing.
3. Judge it on the new weeks alone.

> **Decision rule (R22 §11, verbatim):** "Approve if, on the new weeks alone, A8 beats live under
> both touch models by more than 2 day-SEs with the plan's sizing, and loses no more than 10K per
> session under r2:0.2."

`python -m ml.retest <db copy>` checks whether a copy and the harness are ready and prints the
rule. It exits 1 until they are. It does not run the replay: that needs the research harness,
which this repository does not hold.

The live `profit_6h` check of A8 on your picks (the results page) is a separate, additional
check. It is not the pre-registered test.

## Try your own model

`example_own_model.py` is the whole path from an idea to an honest number:

1. it loads `offers.parquet`;
2. it fits a 4-feature logistic in `fit_predict(train, test)`;
3. `evaluate.walk_forward` runs it day by day on earlier days only;
4. `evaluate.compare_classifiers` prints it next to the shipped rule and R22's LR8, with
   intervals and calibration.

To try an idea:

1. Copy the file.
2. Change `FEATURES` or the body of `fit_predict`. Any scikit-learn model works.
3. Run it.

**Things that keep the number honest**

- Only use columns marked "at t", never outcome columns.
- Keep `walk_forward`'s embargo at least as long as your label's window.
- If you tried ten variants, the best one's interval is optimistic. Say how many you tried, as
  R22 §10 does.

The second selloff study compares longer item histories, incomplete sell-price charts and after-tax paper orders at two exit horizons. It documents the four primary watches and the secondary historical-frequency comparison for the 14-day forward test. Selloff research and reproduction

## Bounded official hourly pilot

The user unit downloads only the predeclared 168 hours immediately before the feed change. It writes to its own SQLite file. The post-epoch grading archive and production databases stay separate. Only the configured official Wiki dated bulk hourly endpoint is requested. The same `GE_USER_AGENT`/Config default as the app is used; the unit reads the same optional user release environment as the app updater. The job maintains a single writer, waits at least 3.2 seconds after a success, and honors a restart-safe delay of at least ten minutes on 429/5xx, including longer upstream Retry-After values. Freeze and seed

After creating the pilot using the seed command in the study, install this unit from the ML checkout:

```sh
archive_dir="$HOME/.local/share/ge-advisor/ml/official-bulk-v1"
pilot="$archive_dir/pre-epoch-hourly-pilot.db"
mkdir -p "$archive_dir/src" "$HOME/.config/systemd/user"
git archive HEAD pyproject.toml uv.lock src/ge_advisor ml/__init__.py ml/snapshots.py ml/official_archive.py | tar -x -C "$archive_dir/src"
uv sync --project "$archive_dir/src" --frozen --no-dev
install -m 0644 deploy/ge-advisor-ml-hourly-pilot.service "$HOME/.config/systemd/user/"
.venv/bin/python -m ml.official_archive --store "$pilot" acquisition active
systemctl --user daemon-reload
systemctl --user enable ge-advisor-ml-hourly-pilot.service
systemctl --user start --no-block ge-advisor-ml-hourly-pilot.service
```

For progress or resumption use `python -m ml.official_archive --store "$pilot" status` and the final systemctl start command. Set `acquisition paused` to suspend, or `acquisition active` before resuming. If neither pre-epoch arm beats post-only on common post-epoch folds, use `acquisition stopped`. That decision is permanent for the pilot. All stored observations keep their real fetch times. A download performed today permits historical reconstructed training and future prospective use, with no claim it was available at an earlier decision.

### Hourly public-market checkpoint for the native trial

The timer fires at minute 50 UTC and starts its single read after :50:20, allowing the :50:15 market receipt to arrive. The host captures the shared market hourly and keeps the three newest verified copies under `~/.local/share/ge-advisor/ml/market-checkpoints/`. The JSON sidecar records UTC completion, the latest five-minute bucket, the latest price receipt, the source hash and market WAL size before and after. The service runs once per UTC hour, including manual attempts. Its read-only SQLite URI selects the named public market file and requires the six-table market schema. Each transfer has a timeout inside the throwaway private-image container.

Install the research worker and user units on the host from this checkout.

```sh
checkpoint_runtime="$HOME/.local/share/ge-advisor/ml/market-checkpoint-runtime"
unit_dir="$HOME/.config/systemd/user"
install -d -m 700 "$checkpoint_runtime" "$unit_dir"
install -m 600 ml/market_checkpoint.py "$checkpoint_runtime/market_checkpoint.py"
install -m 644 deploy/ge-advisor-ml-market-checkpoint.service deploy/ge-advisor-ml-market-checkpoint.timer "$unit_dir/"
systemctl --user daemon-reload
```

For the registered native observer, install `ml/market_checkpoint_feed.py` beside the original R35 `pick-study/prospective/watch.py` and apply the source adapter once to that observer. Its source SHA-256 before the patch is `f3d45a31f3fdb9bd2e9351c301005e3a67423265085d8290c3459060b21f3261`. The adapter carries the actual completion and hash into the sealer. The observer uses its existing 915-second age limit, actual pre-issue witness and registered forecasts. Historical inputs continue to use their own dated catalogue receipts.

Before enabling the timer, use a fresh UTC hour for the manual check. From this checkout run the following verification and enable only if it succeeds. It polls the private and public loopback health endpoints every second, captures their status and latency, and reports the transfer duration and WAL sizes. Record the results in R35 `FOR_CLAUDE.md`.

```sh
python3 -m ml.market_checkpoint_health && systemctl --user enable --now ge-advisor-ml-market-checkpoint.timer
systemctl --user list-timers ge-advisor-ml-market-checkpoint.timer
```

The final native issue is November 26 at 23:00 UTC. After that hour the timer waits without taking more copies. It disables itself once the native and dependent day-low grading jobs finish, with a final expiry on November 28 at 05:30 UTC. To retire it manually, run `systemctl --user disable --now ge-advisor-ml-market-checkpoint.timer`.
