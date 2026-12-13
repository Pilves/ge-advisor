# Choosing a passive sale price

This research ranker selects an item, quantity and sale target before placing the bid. It uses the [original passive model](../roundtrip/README.md) with three learned adjustments for an alternative asking price. Only offline proposals and paper comparisons are produced.

[Study](../../research/r35/ask-choice-study.md) · [Method](../../research/r35/ask-choice-protocol.md) · [Frozen source and models](../../research/r35/ask-choice-freeze.json)

## Preview an order

Use an immutable OSRS Wiki market database backup as `MARKET`. From the repository root, run the following in the offline environment.

```sh
uv sync --frozen --group ml
py=.venv/bin/python
"$py" -m ml.ask_choice "$MARKET" --capital 14m --free 3 --at latest
"$py" -m ml.ask_choice "$MARKET" --capital 100m --cash 35m --free 4 --at latest --json
```

The first line per item gives the chosen price. The comparisons below it hold the bid and stack fixed. The proposed ask must retain at least half of the original net unit profit. The model counts the margin lost on any units that would have sold at the higher price. A shorter wait can justify lower expected GP if the slot can be reused.

`--at latest` scores the backup at its own last market observation. Omit the option for a current-time freshness check. Existing inventory and allowance restrictions use the same `--exclude`, `--used`, `--account-db`, `--slots` and `--f2p` options as the [reference planner](../roundtrip/README.md#get-a-paper-plan). Check current prices, cash and actual four-hour limits before acting. The estimates cannot guarantee either price.

## Reproduce the comparison

Follow the [round-trip preparation](../roundtrip/README.md#reproduce-the-historical-study) for the private tape and two quote directories. The commands below use a fresh output directory under `RUN`. No external manager is needed. The replay verifies the original passive weights, market, input quotes and daily score hashes. Repeating the fit is optional. Its output SHA-256 should match the registered model before comparing results.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -m ml.ask_choice.fit "$RUN/tape" \
  --panels "$RUN/train" 2026-10-09 2026-11-17 \
  --panels "$RUN/dense" 2026-11-18 2026-12-02 --out "$RUN/choice.json"
sha256sum "$RUN/choice.json" ml/artifacts/ask-choice-20261202.json
for cash in 14000000 100000000 250000000
do
  "$py" -m ml.roundtrip.score "$RUN/tape" --quotes "$RUN/dense" \
    --model ml/artifacts/roundtrip-passive-20261202.json \
    --out "$RUN/passive-$cash" --capital "$cash" --slots 8 \
    --start 2026-12-02 --stop 2026-12-12
  "$py" -m ml.ask_choice.replay historical "$RUN/tape" --quotes "$RUN/dense" \
    --actions "$RUN/passive-$cash" --start 2026-12-02 --stop 2026-12-12 \
    --out "$RUN/choice-$cash.json"
done
"$py" -m ml.ask_choice.replay forward "$RUN/forward" \
  --start 2026-12-12T18:00:00Z --stop 2026-12-13T06:00:00Z \
  --out "$RUN/choice-fresh.json"
```

The prospective archive is shared with the [merchant test](../merchant/README.md#check-the-prospective-period). The four starts overlap that test. The original passive account on each must agree with the separate [passive check](../../research/r35/roundtrip-passive-protocol.md).
