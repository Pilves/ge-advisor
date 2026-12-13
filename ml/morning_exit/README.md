# Reproduce the overnight sale study

The [study](../../research/r35/merchant-morning-study.md) changes one asking price per purchased position after the overnight bid ends. It is an offline experiment. It does not submit offers, alter a trade log or configure the Check-ins page.

## Price an already issued board

Use the repository's ML environment, a local read-only market snapshot or archive, and a CSV with the exact header `item_id,bid,qty,bought`. Include every order on the selected evening board once, even if it bought zero units. Quantities must match the issued bids. Arbitrary personal offers cannot be substituted. Use the UTC date of the evening, which precedes the listing date. The default models were fitted for the December 2 cutoff.

```sh
python -m ml.morning_exit "$ARCHIVE" --evening 2026-12-11 \
    --capital 100000000 --board ml_rank --fills "$COUNTS"
```

The boards are `ml_rank`, `native` and `joint`. Only observations strictly before 04:00 UTC enter the public feature panel. The separate counts describe the units actually acquired at cancellation. The first possible sale starts at 04:05. Replaying a historical evening with market data that lacks the dated catalogue may fail.

## Repeat the historical evaluation

`ARCHIVE` is the dated archive directory produced by `ml.roundtrip.market`. `STUDY` is its parent with the archive under `tape/`. Choose new output paths for each run. Keep the primary weights and the evening model matched to the same cutoff. Use `--sensitivities` only with the complete matching directory of alternative model exports. The primary comparison works without those exports.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m ml.morning_exit.recipe "$STUDY" --cache "$OUT/cache" \
    --cutoff 2026-12-02 --out "$OUT/fit" --variants primary
cmp "$OUT/fit/primary.json" ml/artifacts/morning-exit-20261202.json
python -m ml.morning_exit.replay "$ARCHIVE" \
    --evening-model ml/artifacts/overnight-20261202.json \
    --model "$OUT/fit/primary.json" --start 2026-12-02 --stop 2026-12-12 \
    --out "$OUT/period.json"
python -m ml.morning_exit.report "$OUT/period.json" --out "$OUT/summary"
python3 research/r35/verify-merchant-morning.py
```

For the earlier comparison use the November 18 cutoff and evening model, and the half-open date range from November 18 to December 2. The replay writes an adjacent parquet file of position rows. The paired CSV records the total GP change and intervals in GP per night. Multiply interval endpoints by the number of nights for the period comparison. The report's hindsight alternative cannot be used to list a position.

The [protocol](../../research/r35/merchant-morning-protocol.md) explains why the final five-minute purchase interval can influence the purchased count but its publicly reported price cannot inform the sale. Precutoff training may use the earliest recorded catalogue when the dated catalogue is unavailable. The issued boards use only contemporaneous catalogues. The corrected fit has price-dependent columns, an invariant evening margin and explicit monotone sale and markdown tests.
