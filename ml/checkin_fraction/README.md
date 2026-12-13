# Prices within one GP of a five-minute average

See the [comparison plan](../../research/r35/merchant-checkin-fraction-protocol.md) and [results](../../research/r35/merchant-checkin-fraction-study.md). This package tests execution assumptions with the same ranking, limits and bills. It has no production dependency in the other direction.

Use the archived STUDY, ROOT and CYCLE inputs described in [checkin_cycle](../checkin_cycle/README.md). Place the original 14-day histories small.json, rolling.json and hundred.json in ROOT/step-down. FRACTION is an empty private output directory. OUT contains a copy of the fraction protocol and the published check-in order checks. MARKET_ARCHIVE and USER_ARCHIVE are the same approved snapshots used in [checkin_observed](../checkin_observed/README.md). Keep them outside version control.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for days in 14 45
do
  for capital in 7200000 28000000 100000000
  do
    for method in auto rule learned
    do
      if [ "$capital" != 28000000 ] && { [ "$days" != 14 ] || [ "$method" != auto ]; }
      then continue
      fi
      file="$FRACTION/$days-$capital-$method.json"
      python -m ml.checkin_fraction.replay "$STUDY" "$ROOT" "$CYCLE" "$file" "$days" "$capital" "$method"
      python -m ml.checkin_fraction.audit "$STUDY" "$ROOT" "$CYCLE" "$file"
    done
  done
done
python -m ml.checkin_fraction.observations "$STUDY/tape" "$MARKET_ARCHIVE" "$USER_ARCHIVE" "$OUT/merchant-checkin-orders-checks.csv" "$FRACTION/observed.csv"
python -m ml.checkin_fraction.report "$FRACTION" "$OUT"
python -m ml.checkin_fraction.report "$FRACTION" "$OUT" --check
```

With only the published files, run `python3 research/r35/verify-merchant-checkin-fraction.py` from the repository root. The full audit additionally reads each interval of trade volume from the archived market and repeats the payment calculations. The observations command also accepts `--check` to validate an existing file.
