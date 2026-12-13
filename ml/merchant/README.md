# Testing flippers’ strategies in the ranker

This is an offline OSRS Grand Exchange experiment. It keeps the session engine’s initial prices and tries to predict whether different stack sizes will buy, resell at a profit or leave stock in a slot. The [strategy review](../../research/r35/merchant-strategies.md) links the trading ideas to the calculations. The [results](../../research/r35/merchant-study.md) compare them with the original [round-trip planner](../roundtrip/README.md) and native allocation.

## Try a paper plan

Set `MARKET` to an immutable Wiki market database backup with a dated item catalogue, five-minute receipts and hourly history. Run from the repository root. No client access or live database writes occur.

```sh
uv sync --frozen --group ml
py=.venv/bin/python
"$py" -m ml.merchant "$MARKET" --capital 14m --free 3 --variant memory --at latest
"$py" -m ml.merchant "$MARKET" --capital 100m --variant combined --market-only --at latest --json
"$py" -m ml.merchant "$MARKET" --capital 100m --variant repriced --at latest
```

`--at latest` scores the backup at its own last observation. Omit it for a current-time check that rejects stale data. Supply a dated time with an explicit UTC offset to replay a particular decision. The public and personal fits stop at December 2, 2026 UTC. These weights were built on December 12. Earlier results are retrospective.

| Variant | What enters the forecast |
| --- | --- |
| `memory` | Seven measurements of past results for the same item, added to the 122 original inputs. |
| `recent` | The memory model with the latest *earlier* daily table. Bundled updates end at December 12 at 00:00 UTC. The final table stays fixed thereafter. |
| `charts` | 45 additional inputs on recurring volume, adverse price moves, alternative exits, trends and stake size. |
| `combined` | All 174 inputs. This is the default and the main comparison specified in the [protocol](../../research/r35/merchant-protocol.md). |
| `resting` | A separate four-predictor estimate of gain, damage, slot time and stock when prices stay fixed. |
| `repriced` | The same four predictions learned with an order manager that may change the offer. This reports the initial terms only. |

The first four variants apply the study owner’s ten-minute fill estimate as a ceiling. Add `--market-only` to remove it, especially for a different account. Both direct-value variants already use public data alone. The fixed-price control here is a different fit from `ml.roundtrip --passive`, which uses a twenty-minute bid timeout and omits the partially elapsed first bar.

Use `--capital` for total bankroll and `--cash` for what remains available. `--slots` is the board size and `--free` the number still open. Repeat `--exclude ITEM` for held items and `--used ITEM=QTY` for purchases that still count against four-hour limits. The planner blocks shared allowance families. `--f2p` selects eligible items and up to three slots. A paired immutable `--account-db` can restrict cash, free slots, exposures and observed limits using the [same safeguards as the original planner](../roundtrip/README.md).

The displayed expected GP includes estimated tax and the cost of unsold stock. Occupation time includes empty bids. The ranking divides expected net GP by expected hours with an extra 15 minutes weighted by the probability of residual stock. The score is a comparison between offers. It cannot guarantee either price or a two-hour exit. Keep the shown sizes and prices together and allow cash for any later bid increase.

## Reproduce the comparison

The full study requires the private dated inputs. Follow [historical preparation](../roundtrip/README.md#reproduce-the-historical-study) to create the tape and the two quote directories under a new `RUN`. The fitted source hashes identify the required panels. Set `LAB` to an archived checkout at `d5fdfd1cc3d430eb507c93986e5e7cd13b317d84`. The managed simulator verifies its external code and calibration files. Use the repository root first on the import path.

### Build all five assets

These commands start from the original eight-predictor model. The first training command refits all eight original tree ensembles and checks equality before fitting the three new variants. The item table uses one scheduled stack per item every two hours. Both the outcome horizon and its publication must precede the lookup date. Item IDs locate evidence and never enter the trees.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$LAB"
py=.venv/bin/python
ref=ml/artifacts/roundtrip-20261202.json
fills=ml/artifacts/roundtrip-fills-20261202.json
"$py" -m ml.merchant.fit "$RUN/tape" --reference "$ref" --check-control \
  --panels "$RUN/train" 2026-10-09 2026-11-17 \
  --panels "$RUN/dense" 2026-11-18 2026-12-02 --out "$RUN/models"
"$py" -m ml.merchant.recent "$RUN/tape" --quotes "$RUN/dense" \
  --first 2026-12-02 --last 2026-12-12 --out "$RUN/models/recent.json"
"$py" -m ml.resale.labels "$RUN/tape" --reference "$ref" \
  --panels "$RUN/train" 2026-10-09 2026-11-17 \
  --panels "$RUN/dense" 2026-11-18 2026-12-02 --out "$RUN/labels"
"$py" -m ml.resale.fit "$RUN/tape" --reference "$ref" --labels "$RUN/labels" \
  --panels "$RUN/train" 2026-10-09 2026-11-17 \
  --panels "$RUN/dense" 2026-11-18 2026-12-02 --out "$RUN/models/resale.json"
sha256sum "$RUN/models/"*.json ml/artifacts/merchant-20261202/*.json
```

Compare the digests with the [freeze record](../../research/r35/merchant-freeze.json). The [item update](../../research/r35/merchant-memory-protocol.md) and [repricing](../../research/r35/resale-protocol.md) checks have separate protocols. They do not modify the main model. The repricing fit learns from isolated offers at half and full execution scales. During evaluation each account must fund all its own revisions.

### Score and fund the offers

The bundled files allow evaluation without repeating training. `compare` shares calculations across wallets for identical item, time and size combinations. Each policy manages its own positions. Output paths must be fresh. All dates are UTC with an exclusive stop.

```sh
models=ml/artifacts/merchant-20261202
"$py" -m ml.merchant.compare "$RUN/tape" --quotes "$RUN/dense" \
  --reference "$ref" --fills "$fills" --models "$models" \
  --updates "$models/recent.json" --resale "$models/resale.json" \
  --start 2026-12-02 --stop 2026-12-12 --budgets 14000000 100000000 250000000 \
  --out "$RUN/scores"
for cash in 14000000 100000000 250000000
do
  "$py" -m ml.merchant.replay "$RUN/tape" --quotes "$RUN/dense" \
    --actions "$RUN/scores/$cash" --capital "$cash" --sessions \
    --start 2026-12-02 --stop 2026-12-12 --settings g0b 10 0.5 1.0 \
    --out "$RUN/sessions-$cash.json"
  "$py" -m ml.merchant.replay "$RUN/tape" --quotes "$RUN/dense" \
    --actions "$RUN/scores/$cash" --capital "$cash" \
    --start 2026-12-02 --stop 2026-12-12 --settings g0b 10 0.5 1.0 \
    --out "$RUN/continuous-$cash.json"
done
"$py" -m ml.merchant.audit "$RUN/tape" --quotes "$RUN/dense" \
  --actions "$RUN/scores/100000000" --start 2026-12-02 --stop 2026-12-12 \
  --out "$RUN/audit.json"
```

The published runs split `g0b 10` and `0.5 1.0` into separate calls for each wallet. The calibrated manager uses `g0b`. The fixed-price account takes at most 10% of qualifying volume. The other settings change the manager’s participation. Continuous results include a separate half-hour liquidation sensitivity. To check real 72-hour results add `--records "$PRIVATE_OWNER_LABELS"` to the audit, using a local output of `ml.owner_winner_labels`. Keep the account data outside the repository.

### Check the prospective period

The prospective archive starts on November 27 and contains the morning and evening December 12 checkpoints followed by the December 13 morning checkpoint, with an exclusive stop of December 14. It requires no reconstruction of receipt times. The locked planner reconstructs only decisions supported by earlier data on that tape.

```sh
"$py" -m ml.merchant.forward sessions "$RUN/forward" \
  --start 2026-12-12T18:00:00Z --stop 2026-12-13T06:00:00Z \
  --out "$RUN/fresh.json"
"$py" -m ml.merchant.forward settle "$RUN/forward" \
  --receipt research/r35/merchant-issued.json --sha256 "$ORIGINAL_ISSUE_SHA256" \
  --out "$RUN/settled.json"
```

The original offer digest must come from the pre-issue record. For a separate new experiment, `ml.merchant.forward issue` accepts a checkpoint, `--at` for a future five-minute boundary and `--out` for a fresh JSON file. It refuses to seal a late board. Never count that overlapping two-hour board as a fifth independent session.

### Recheck earlier dates, slower entry and bid changes

The [earlier comparison and entry delay study](../../research/r35/merchant-transfer.md) separates slower manual entry from restricting new offers to the opening board. These commands use the same archived manager and the score files above. The risk output contains per-order contributions for the continuous account. Keep these full diagnostic files in the private run directory.

```sh
for kind in sessions continuous risk
do
  "$py" -m ml.merchant_stress "$RUN/tape" --kind "$kind" --quotes "$RUN/dense" \
    --actions "$RUN/scores/100000000" --out "$RUN/stress-$kind.json"
done
```

For the earlier transfer check use the November 18 market cutoff, the October 9–November 16 panels, the November 26 personal adjustment and the November 26–December 1 evaluation dates. Omit daily updates from this comparison. The [revision study](../revision/README.md) follows the same orders after a price increase. The [passive ask study](../ask_choice/README.md) and [overnight study](../overnight/README.md) have their own purchase and sale clocks.

## Check each decision without later observations

The chronological audit uses the archived price panels and the 100M score files from the comparison above. At each of the 960 decision times it constructs independent arrays with only the preceding market history. Intervals whose receipts came at or after the decision get zero volume. It retains only the catalogue available then and the item-history table for that UTC day.

```sh
"$py" -m ml.merchant_clock_check "$RUN/tape" --quotes "$RUN/dense" \
  --scores "$RUN/scores/100000000" --out "$RUN/clock.json"
```

The check requires identical menus, terms, sizes and rankings including ties. It allows only floating point rounding in the score comparisons. Use `--start` and `--stop` to run consecutive UTC dates within December 2–11. The stop is exclusive. This tests decision timing. Simulated trade outcomes still depend on the assumed queue and market participation.
