# Round-trip planner

This offline planner chooses OSRS Grand Exchange items **and quantities** for the cash and slots available. It keeps the session engine's bid and ask, tries several order sizes and accounts for the time, tax and inventory risk of each attempt. A recommendation reserves its full bid cost. No game input, order placement or live advisor setting changes occur.

[Study and results](../../research/r35/roundtrip-study.md) · [Evaluation protocol](../../research/r35/roundtrip-protocol.md) · [Frozen source and model hashes](../../research/r35/roundtrip-freeze.json)

## Get a paper plan

From the repository root, set `MARKET` to a checkpointed Wiki market database. The ML group is only needed in this offline environment.

```sh
uv sync --frozen --group ml
.venv/bin/python -m ml.roundtrip "$MARKET" --capital 14m --free 3 --at latest
```

Omit `--at latest` to score at the current time. The planner refuses stale prices. Use `--at 2026-12-10T12:00:30Z` for a specific historical decision only when the backup contains a catalogue known before that time. The bundled fits have a training cutoff of December 2, 2026 UTC. They were built on December 12. Earlier evidence in this study is retrospective.

**Keep the displayed price and quantity together.** The forecast assumes those exact terms. A higher bid can fill far more of the stack and reserve more cash. On a December 4 paper order, the manager raised a potion bid and bought another 1,914 units. That position took almost 50 hours to exit. If terms change, check the full purchase cost and score a fresh menu before relying on the estimate. The two-hour horizon does not guarantee an exit.

| Choice | Effect |
| --- | --- |
| Default | Session estimate with a ten-minute empty-bid timeout and the study owner's purchase probability as a ceiling. |
| `--market-only` | Omit the personalized ceiling. Use this for another player's session. |
| `--passive` | Use the separate fixed-price fit. Allow twenty minutes for the bid and exclude its partially elapsed first five-minute bar. |
| `--capital 14m --cash 6m --slots 8 --free 3` | Size against 14M total, spend at most 6M and use at most three of the eight slots. Cash and free slots default to the full budget and board. |
| `--exclude ITEM` | Block an item and any verified siblings that share its buy limit. Repeat for other exposures. |
| `--used ITEM=QTY` | Deduct purchases still counting toward a four-hour allowance. Repeated entries add within each family. |
| `--account-db PATH` | Read a paired, contemporaneous owner checkpoint. Apply active buys, held-item exclusions, ignores, observed limit usage, slots and known cash. |
| `--f2p` | Restrict the menu to non-member items and at most three slots. The study's primary wallet uses members and eight slots. |
| `--json` | Include machine-readable order terms, assumptions, probabilities, remaining allowances and expected quantities. |

Use an immutable backup with no pending WAL or journal. Do not pass a running service's SQLite file. The optional account backup must precede the requested decision. Manual quantities and the account record are alternative estimates of total use. The larger total per family applies. Enter the complete amount if the log is missing purchases. Check actual inventory, prices and remaining limits before acting.

The Python API loads the same pinned JSON assets. For repeated decisions, `Market` also accepts a prepared archive directory without `as_of`.

```python
from pathlib import Path
from ml.roundtrip.advise import Budget, load, plan
from ml.roundtrip.market import Market, last_observation

source = Path("checkpoint.db")
t = last_observation(source)
model, fills = load()
budget = Budget(capital=14_000_000, cash=6_000_000, slots=8, free=3)
result = plan(Market(source, as_of=t), t, model, budget, fills=fills)
```

## How it chooses orders

The planner reconstructs the native quotes using only earlier receipts. It measures flow on both sides, queue pressure, concentration in isolated prints, adverse moves relative to the margin and how often the low price preceded enough high-side demand in the same half hour. The 122 features also describe the proposed stack relative to recent flow. Item IDs, future availability and native rank are excluded from the trees.

Each fit has eight boosted regressions. They estimate purchase probability, quantity given a purchase, shares of acquired units sold and left over, loss on those leftovers, extra time after a fill, and the probabilities of a sale and of remaining stock given a purchase. The planner reconciles those numbers so a seller must have acquired stock, a partial exit must leave at least one unit, and a position with stock at two hours must occupy a slot for the full horizon. An empty attempt also uses time.

For a proposed quantity `q`, let `s` and `h` be the unconditional fractions sold and held, and `m` the expected fractional markdown on held stock. The active score uses the following quantities.

```text
expected GP = q × (s × after-tax unit profit − h × bid × m)
priority    = expected GP / (expected occupied hours + 0.25 × probability of stock at two hours)
```

The owner adjustment can reduce purchase probability where the placement history is supported. It preserves the estimated path after a first fill and the ten minutes spent on a miss. A sell probability for an offer posted now is a separate diagnostic. It does not predict the market at a future sale.

The optimizer maximizes the sum of positive scores on a finite sizing ladder. It retains nondominated cash and score combinations for each number of slots. Integer GP, free slots and one position per shared allowance family are hard constraints. It can leave cash or slots unused. The optimum applies to this menu and these estimates. Later opportunities, queue positions and current prices remain uncertain. Large orders warrant extra attention when one bid uses more than an equal share of capital.

## Reproduce the historical study

These commands need the original private, read-only inputs. Use new output paths. Dates are UTC and stops are exclusive. The [freeze record](../../research/r35/roundtrip-freeze.json) identifies the six market inputs in the order below. Supply the December 12 morning backup, the November 26 checkpoint, the authorized post-epoch five-minute archive, the November 17 catalogue, the November 19 market and the December 5–6 checkpoint. The first source containing a bar has priority. The reconstruction option is restricted to training.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
"$py" -m ml.roundtrip.market --out "$RUN/tape" --stop 2026-12-13 \
  --reconstruct-before 2026-11-17 "$DEC12" "$NOV26" "$WIKI_5M" "$NOV17" "$NOV19" "$DEC06"
"$py" -m ml.roundtrip.quotes "$RUN/tape" --out "$RUN/train" \
  --start 2026-10-09 --stop 2026-11-17 --minutes 30
"$py" -m ml.roundtrip.quotes "$RUN/tape" --out "$RUN/dense" \
  --start 2026-11-18 --stop 2026-12-12 --minutes 5

for execution in queue cross
do
  "$py" -m ml.roundtrip.fit "$RUN/tape" --execution "$execution" \
    --panels "$RUN/train" 2026-10-09 2026-11-17 \
    --panels "$RUN/dense" 2026-11-18 2026-12-02 \
    --cutoff 2026-12-02 --out "$RUN/$execution.json"
done
"$py" -m ml.roundtrip.owner "$RUN/tape" --market-db "$DEC12" \
  --train-account "$OWNER_DEC01" --start 2026-11-18 --cutoff 2026-12-02 \
  --model "$RUN/fills.json"
```

The pre-cutoff owner file is a physical December 1 snapshot taken at 18:07 UTC. A later account backup cannot reconstruct the earlier event revisions. Compare fitted assets as parsed JSON objects. The bundled files use sorted keys, compact separators and a trailing newline. For a custom fitted model, use `--model PATH` and explicitly provide `--fill-model PATH` for personalization.

### Funded comparisons

The fixed-price simulator runs entirely from this tree. The independent managed replay additionally needs the archived engine lab at commit `d5fdfd1cc3d430eb507c93986e5e7cd13b317d84`. Set `LAB` to that checkout's root. The adapter verifies its manager and calibration files. Use the same model, market and quote directory for scoring and grading. Score files are fingerprinted per day.

```sh
model=ml/artifacts/roundtrip-20261202.json
fills=ml/artifacts/roundtrip-fills-20261202.json
"$py" -m ml.roundtrip.score "$RUN/tape" --quotes "$RUN/dense" \
  --model "$model" --fill-model "$fills" --out "$RUN/entries" \
  --start 2026-12-02 --stop 2026-12-12 --capital 100000000 --slots 8
PYTHONPATH="$PWD:$LAB" "$py" -m ml.roundtrip.grade "$RUN/tape" \
  --quotes "$RUN/dense" --model "$model" --actions "$RUN/entries" \
  --start 2026-12-02 --stop 2026-12-12 --managed g0b 0.5 1.0 \
  --closing-sale --out "$RUN/managed.json"
"$py" -m ml.roundtrip.grade "$RUN/tape" --quotes "$RUN/dense" \
  --model "$model" --actions "$RUN/entries" --start 2026-12-02 --stop 2026-12-12 \
  --capture 2 10 20 50 --sessions --out "$RUN/fixed-sessions.json"
```

Switch between `--sessions` and `--closing-sale` for each simulator. Repeat from December 7 with the same score files to restart the wallet on the later dates. For passive orders use `roundtrip-passive-20261202.json` without `--fill-model`, a fresh score folder and `--capture`. For public forecast calibration, score without owner weights and run `ml.roundtrip.reliability` with that market, model, actions, start, stop and a fresh output. The overlapping forecast windows must never be added up as wallet earnings.

To evaluate the real ten-minute outcomes, add `--test-account "$OWNER_DEC12" --stop 2026-12-12 --strategy "$model" --report "$RUN/arrivals.json"` to the owner fit above, writing a fresh fit file. For the 72-hour association use the private parquet from `ml.owner_winner_labels` as `--records` to `ml.roundtrip.observed`, with the same market, model, fill model and test dates. Keep the underlying owner files outside this checkout.

### Forward checks

`ml.roundtrip.forward` reconstructs three-hour sessions from a prepared tape, with the archived manager on `PYTHONPATH`. It expects a session model, fill model, start and stop with time zones, and a new output file. The [passive check](../../research/r35/roundtrip-passive-protocol.md) runs its own fixed-price wallets without the external manager. `ml.roundtrip.paper` also supports issuing one board in advance. Use a recent checkpoint and select a future five-minute boundary while its data is still fresh.

```sh
"$py" -m ml.roundtrip.paper issue "$MARKET" --at "$BOUNDARY" \
  --capital 100m --out "$RUN/issued.json"
PYTHONPATH="$PWD:$LAB" "$py" -m ml.roundtrip.paper settle "$FOLLOW_UP_TAPE" \
  --receipt "$RUN/issued.json" --sha256 "$ISSUE_HASH" --out "$RUN/settled.json"
```

Save the printed hash before the window starts. The follow-up tape must include the original source and two hours of subsequent receipts. Both the original board and native control are locked. The settlement simulates management and leaves freed slots empty. This is paper evidence and cannot verify that a real player would have received the same fills.
