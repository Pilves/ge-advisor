# Simulate the first ten orders

[Audit results](../../research/r35/merchant-checkin-auto-study.md) · [Test design](../../research/r35/merchant-checkin-auto-protocol.md) · [Original warning](../../research/r35/merchant-visits-pilot.md)

The simulation has no GE Bridge connection. The tracker verification uses the production code with synthetic events in isolated in-memory SQLite databases. It never writes to the original market archive or an account database.

Use the same ML environment, dated snapshots, model and two-visit chart inputs as the [optional lunch test](../checkin_lunch/README.md). Place the earlier control account files in `$WORK/lunch`. Choose a fresh directory for this study.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RESULTS="$WORK/warning"
mkdir -p "$RESULTS"
python -m ml.checkin_pilot.replay "$STUDY" "$WORK" "$RESULTS/rolling.json" regular \
    --control "$WORK/lunch/rolling.json" --higher "$WORK/lunch/higher.json"
python -m ml.checkin_pilot.replay "$STUDY" "$WORK" "$RESULTS/denser.json" denser
python -m ml.checkin_pilot.replay "$STUDY" "$WORK" "$RESULTS/two-sides.json" two-sides
for row in small:7200000 half:14000000 large:43000000 hundred:100000000
do
    name=${row%:*}
    python -m ml.checkin_pilot.replay "$STUDY" "$WORK" "$RESULTS/$name.json" regular \
        --capital "${row#*:}" --control "$WORK/lunch/$name.json"
done
python -m ml.checkin_pilot.trial "$RESULTS/checked.json" "$RESULTS"/*.json
python -m pytest -q tests/test_checkin_pilot.py
python3 research/r35/verify-merchant-checkin-auto.py
```

All market rates are in thousandths. Each new order keeps the same original full cost and buy-limit family. A warning can change only future bids, never the active sell quotes. The recorded comparison holds every earlier order constant up to the point where the chosen policy would act. The production integration check uses the complete sequence of buys, cancellations and sale listings for each measurement period. Individual event times inside the corresponding windows are synthetic. The test verifies attribution and the response to known outcomes. It cannot infer when a real player's offline sale took place.
