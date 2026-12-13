# Checking progress and buying a bond

[Protocol](../../research/r35/merchant-checkin-payment-protocol.md) · [Study](../../research/r35/merchant-checkin-payment-study.md) · [Private calculator](../../research/r35/merchant-renewal.html)

The study starts from the [first-ten comparison](../checkin_pilot/README.md) and its private Auto records in PILOT. Use the same STUDY, ROOT and CYCLE archives as the [quantity comparison](../checkin_fraction/README.md). PAYMENT is a fresh private directory and OUT contains this protocol.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -- rolling denser two-sides small half large hundred
python -m ml.checkin_payment.replay "$STUDY" "$ROOT" "$CYCLE" "$PILOT" "$PAYMENT" "$@"
python -m ml.checkin_payment.audit "$STUDY" "$ROOT" "$CYCLE" "$PILOT" "$PAYMENT" "$@"
python -m ml.checkin_payment.report "$PAYMENT" "$OUT"
python -m ml.checkin_payment.report "$PAYMENT" "$OUT" --check
python3 research/r35/verify-merchant-checkin-payment.py
python3 research/r35/verify-merchant-renewal.py
```

The final two verifiers use only the exported reports. The calculator verifier calls Node to execute the page’s arithmetic on the recorded balances, observations, pre-payment balances and synthetic cases. The page has no external data, storage or account access. Its sample is the 28M account starting November 18, at day seven, with 10% through-price volume and 2.2% at the quote.

## Tables

* **Wallets.** The rate columns are in thousandths. Each visit advances by 12 hours from the starting morning. Visit 28 is the deadline. Paid GP is deducted before any new bids. Available is the cash after that debit and the final collection. Gain is trading profit after markdowns before subtracting the bond. Remaining is the GP amount above starting capital after payment. Low is the smallest such amount observed from the purchase through the deadline. Fields specific to a payment stay blank when no bond was purchased.
* **Observations.** The trial flag remains blank until the full ten-bid measurement is available. The pace checks use the quote at that visit. The buffer flag uses 105% of the current straight-line target. The realized flag ignores remaining stock losses. All forecasts use only the unchanged reference wallets.
* **Quotes.** The first price is the latest usable instant-buy average rounded up. The reference uses the prior 24 hours weighted by traded volume. Checks use two minutes after each decision hour as the publication cutoff.

The analyzer recomputes quantities with separate arithmetic, checks cash before the next purchases, verifies each sale against inventory, marks remaining units conservatively, calculates when the first debit is due and reconciles every account to its initial stake.
