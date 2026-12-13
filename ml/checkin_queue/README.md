# Rank quantities at a crowded GE price

The [results](../../research/r35/merchant-checkin-queue-study.md) fall short of the [planned comparison](../../research/r35/merchant-checkin-queue-protocol.md). The weights are for offline comparisons only.

## Reproduction

Use the ML environment with the public price snapshots, saved chart inputs and baseline models from the [sale study](../checkin_exit/README.md). In that study's instructions, keep the same values of `STUDY` and `WORK`. The higher-price reference uses the same policy with the low bids removed. Each new comparison needs a fresh result path.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
RESULTS="$WORK/competition"
mkdir -p "$RESULTS/training"
python -m ml.checkin_queue.train "$STUDY/tape" "$WORK" "$RESULTS/training" "$RESULTS/trees.json"
cmp "$RESULTS/trees.json" ml/artifacts/checkin-queue-20261118.json
for phase in select later full rolling
do
    python -m ml.checkin_queue.replay "$STUDY" "$WORK" "$RESULTS/trees.json" "$phase" \
        "$RESULTS/$phase.json" --control "$WORK/$phase.json"
done
python -m ml.checkin_exit.replay "$STUDY" "$WORK" "$WORK/sales.json" "$WORK/higher.json" rolling --higher
python -m ml.checkin_queue.replay "$STUDY" "$WORK" "$RESULTS/trees.json" rolling \
    "$RESULTS/higher.json" --higher --control "$WORK/higher.json"
python -m ml.checkin_queue.replay "$STUDY" "$WORK" "$RESULTS/trees.json" rolling \
    "$RESULTS/minus-essence.json" --exclude 27616
python -m pytest -q tests/test_checkin_queue.py
python3 research/r35/verify-merchant-checkin-queue.py
```

The SHA-256 digest of the training output is `8e3eeb47a74073e94acaffa76fd5f70b900c28f90187975945cd0508df6d76b1`. The two archive references are `tape` for historical inputs and `fwd-a` for the last day. The last training observation is strictly before November 18 UTC. Reconstructed publication times and the early catalogue are limitations of the training data.

## Interpreting the files

The rate fields are thousandths of qualifying volume. For example, `100-10` credits 10% at strictly better averages and 1% at the offer price. Each of five rankings makes its own decisions and carries its own inventory. The ranking called `both` is the primary proposal. The other new rankings are `history`, `model` and `ordinary`. The reference `live` means the deployed rules replayed offline. Actual user orders are outside this dataset.

The outputs contain each account's net gain, realizations, cash, remaining inventory, daily changes, contribution by item, earlier decision inputs and individual order records. Only aggregate comparisons on public market inputs are in the study tables. The standard library verifier checks all scenario keys, capital and mark identities, daily and item totals and file digests.
