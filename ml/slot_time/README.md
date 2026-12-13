# Ranking when the player will stop placing bids

The [study](../../research/r35/slot-time-study.md) asks how much a quick sale is worth when the opportunity to place a replacement order is about to end. This paper tool reuses the [repriced model](../merchant/README.md) for gain and damage. Eleven additional regressions estimate when a slot will become free. A cancellation also frees the slot. Neither a release nor an earlier price touch guarantees profit.

## One paper board

Set `MARKET` to an immutable Wiki database backup with the item catalogue and recent five-minute and hourly receipts. These fits use a December 2, 2026 UTC cutoff. A dated decision earlier than training, an unsupported horizon or a stale market is rejected.

```sh
uv sync --frozen --group ml
py=.venv/bin/python
"$py" -m ml.slot_time "$MARKET" --capital 100m --entry-minutes 60 --at latest
"$py" -m ml.slot_time "$MARKET" --capital 100m --cash 12m --free 2 \
  --entry-minutes 15 --rule release --at latest --json
```

Include the current opportunity in `--entry-minutes`. Five means this is the last chance to buy. Sixty means the current board and another eleven five-minute opportunities. This controls the **buying window** only. The gain estimates allow two hours of management from the initial bid. The user still has to handle sales, cancellations and changes to prices. Only initial paper terms are shown.

| Rule | Quantity optimized for the funded board |
| --- | --- |
| `release` | Expected net GP plus the value of replacements while new orders are allowed. The default. |
| `mean` | The same score, treating the mean occupied time as an exact release time. |
| `profit` | Expected gain less expected damage, ignoring when the slot clears. |
| `hourly` | The original expected GP per occupied hour, with a charge for leftover stock. |

All use whole GP bids, tax and stack sizes, the same allowance families and a hard cash limit. Positive scores are forecasts. The value of possible future replacements is used for ranking only. It is never credited to the account. The model approximates later markets with the current menu. A later board must still have a real eligible quote and enough cash.

Use `--free` for available slots, `--slots` for total slots, repeated `--exclude ITEM` for holdings and `--used ITEM=QTY` for purchases. The optional `--account-db` applies restrictions from a contemporaneous account backup. These weights were tested on eight members’ slots. Omit `--at` for a current-time freshness check. `--at latest` intentionally evaluates the last receipt in a backup. The program cannot place or change a game order.

## Reproduce the comparison

Follow the [merchant preparation](../merchant/README.md) for the private market archive, quote panels, resale outcomes and pinned historical manager. Use the same `RUN` path and Python import path. Test sessions need the manager. Scoring a paper board uses the bundled weights alone.

```sh
queue=ml/artifacts/roundtrip-20261202.json
owner=ml/artifacts/roundtrip-fills-20261202.json
base=ml/artifacts/merchant-20261202/resale.json
weights=ml/artifacts/slot-time-20261202.json
"$py" -m ml.slot_time.replay "$RUN/tape" --quotes "$RUN/dense" \
  --weights "$weights" --reference "$base" --queue "$queue" --owner "$owner" \
  --start 2026-12-02T00:00:00Z --stop 2026-12-12T00:00:00Z \
  --capital 100000000 --scales g0b 0.5 1.0 --out "$RUN/slot-time-100m.json"
```

Omit `--quotes` to recompute each board from dated receipts. Use new output files for 14M and 250M. The replay runs both the first hour of bids and the one-board comparison. Each three-hour start has a fresh account.

```sh
"$py" -m ml.slot_time.labels "$RUN/tape" --reference "$base" \
  --labels "$RUN/labels" --out "$RUN/times"
"$py" -m ml.slot_time.fit "$RUN/tape" --queue "$queue" --reference "$base" \
  --times "$RUN/times" --panels "$RUN/train" 2026-10-09 2026-11-17 \
  --panels "$RUN/dense" 2026-11-18 2026-12-02 --out "$RUN/release.json"
sha256sum "$RUN/release.json" "$weights"
```

For the earlier fit use the archived November 18 queue and repricing weights and omit the second `--panels` argument. Pass `--check-earlier EARLY_RELEASE EARLY_RESALE NEW_REPORT` to the December fit for the subsequent probability test. It uses the earlier model’s item history. Each five-minute deadline compares the same predicted probability against both half and full execution outcomes. The two paths are alternatives on the same market.

[Decision rule and clocks](../../research/r35/slot-time-protocol.md) · [Frozen files](../../research/r35/slot-time-freeze.json) · [Tests](../../tests/test_slot_time.py)
