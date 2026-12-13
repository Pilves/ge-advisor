# Overnight paper ranker

This experiment asks which morning exits might justify leaving an offer for eight hours. It is separate from the [active ranker](../merchant/README.md) and uses the existing overnight screen. [Results](../../research/r35/overnight-ml-study.md) · [Protocol](../../research/r35/overnight-ml-protocol.md) · [Evidence and dates](../../research/r35/overnight-ml-audit.json)

## Inspect an evening

Run from the repository root with a dated read-only Wiki market backup in `MARKET` or a prepared archive. Supply the date of the evening in UTC. The snapshot must have a catalogue dated before 20:00 UTC, with historical hourly receipts. The planner ignores later receipts.

```sh
uv sync --frozen --group ml
py=.venv/bin/python
"$py" -m ml.overnight "$MARKET" --evening 2026-12-11 --capital 100000000
```

All boards assume eight free member slots, unencumbered funds and fresh buy allowances. The bank choices in GP are 14000000, 100000000 and 250000000. The ranker has no connection to game input or owned inventory. It cannot infer whether a displayed stack fits a particular account’s remaining allowance.

- `native` uses the existing overnight order and ranking at 5% below the evening low reference. The morning schedule in this experiment is 04:00–06:00 UTC.
- `one`, `three` and `eight` keep those names and use the stated percentage below the reference. If that offer is infeasible they keep its native bid.
- `ml_rank` keeps the native 5% offers and scores their expected GP.
- `depth_only` keeps the selected native names and chooses a price for each. `joint` selects both the bid and the names. The two ranking policies can leave a slot free.

The fields `purchase`, `held` and `markdown` estimate fractions of offered units bought, purchased units left over and residual cost lost. The expected GP equals quantity times expected purchase fraction times the expected net return per purchased unit. The return is after-tax profit on a sale weighted by the sold fraction, less cost times the expected markdown on the fraction left over. A displayed number is a model estimate. The tool never sends orders.

## Reproduce the fits

Follow [archive preparation](../roundtrip/README.md#reproduce-the-historical-study) for the private input snapshots. The archive must include the final morning, the preceding fifteen days for every screen and dated five-minute receipts for settlement. These commands create new outputs in an existing private `RUN` directory. The active manager and personal order history are unnecessary.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -m ml.overnight.train "$RUN/tape" --cutoff 2026-11-18 --out "$RUN/november.json"
"$py" -m ml.overnight.train "$RUN/tape" --cutoff 2026-12-02 --out "$RUN/december.json"
sha256sum "$RUN/december.json" ml/artifacts/overnight-20261202.json
"$py" -m ml.overnight.grade "$RUN/tape" --model "$RUN/november.json" \
  --start 2026-11-18 --stop 2026-12-02 --out "$RUN/november-results.json"
"$py" -m ml.overnight.grade "$RUN/tape" --model "$RUN/december.json" \
  --start 2026-12-02 --stop 2026-12-12 --out "$RUN/december-results.json"
```

The stop date excludes that evening. Results contain paired totals, per-evening wallets, coverage, marked stock and item contributions. Every training path must finish and be received before its cutoff. At evaluation, a missing or late interval supplies no units. A morning mark can use earlier receipts from the preceding day. No item or its buy-limit family can occupy a second slot on the same board.
