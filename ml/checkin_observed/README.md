# Earlier orders and a twelve-hour standing bid

[Read the comparison](../../research/r35/merchant-checkin-orders-study.md) and its [plan](../../research/r35/merchant-checkin-orders-protocol.md). The earlier ten-minute work uses different windows. Here the account-side counters, possible waiting time after a cancellation and observed market activity are kept separate.

## Reproduction

Use an archived public tape, the paired checkpointed December 12 market and account databases, and a private empty output directory. Database reads use immutable connections. With the repository and its source directory on the Python path, run the following using the ML environment.

```sh
python -m ml.checkin_observed.report "$TAPE" "$MARKET_DB" "$ACCOUNT_DB" research/r35/merchant-checkin-orders-protocol.md "$OUT"
python -m ml.checkin_observed.report "$TAPE" "$MARKET_DB" "$ACCOUNT_DB" research/r35/merchant-checkin-orders-protocol.md "$OUT" --check
python3 research/r35/verify-merchant-checkin-orders.py
```

The standard library verifier checks consistency of the published files without access to the private inputs. Reports contain aggregate percentages and counts only. Rates are thousandths of eligible public volume. In the table of comparisons, edges is true when overlapping boundary bars are included in full. Below and above compare with the possible standing range. Recorded error is the average distance in percentage points to the recorded quantity range. Standing error allows extra units after cancellation. Timely means every interior bucket met the 30-second cutoff. Sensitive marks orders whose simulated quantity varies with the share of exactly matching trades. These groups overlap.
