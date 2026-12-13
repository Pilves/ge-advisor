# When the bid price changes

This offline experiment ranks two actions on an existing buy offer. It compares paying a higher price with cancelling the remaining quantity and keeping any units already acquired. The [entry ranker](../merchant/README.md) chooses the original board. A second decision is possible only when the archived manager proposes a higher price.

[Results](../../research/r35/bid-raises.md) · [Decision rule](../../research/r35/bid-raises-protocol.md) · [Model design](../../research/r35/revision-protocol.md) · [Frozen source and weights](../../research/r35/revision-freeze.json)

## Five treatments

| Name | What the paper account does |
| --- | --- |
| `standard` | Accepts the archived manager’s choice. |
| `decline` | Cancels a buy’s unfilled part at the first increase. |
| `supported` | Checks the original ask and lower median buyer price before entry. Both must still meet the engine’s net profit floor. |
| `learned` | Uses the predicted additional GP of the change less 15,000 GP per additional occupied slot-hour. Accepts only a positive difference. |
| `unpriced` | Uses the predicted additional GP alone. |

The manager reserves the new cost before buying anything at the new price. A refusal restores the original price, fills and cash, cancels once and refunds only the unspent reservation. Price reductions and subsequent sales are unchanged. The account must continue to fit its cash and buy limits. A refusal may change later offers on the same board.

## Reproduce the fits

Start with the [dated market, quote, training and ranking files](../merchant/README.md#reproduce-the-comparison) in `RUN`. Use the same hash-checked archived manager on `PYTHONPATH`. Its constant execution scales provide training examples. Owner calibration is used separately in evaluation.

```sh
export PYTHONPATH="$PWD:$LAB" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
ref=ml/artifacts/merchant-20261202/resale.json
"$py" -m ml.revision.pairs "$RUN/tape" --labels "$RUN/labels" \
  --reference "$ref" --out "$RUN/pairs"
"$py" -m ml.revision.fit "$RUN/pairs" --reference "$ref" \
  --out "$RUN/revision.json"
sha256sum "$RUN/revision.json" ml/artifacts/revision-20261202.json
```

The pair generator can be split into disjoint file lists using `--parts 3` and `--shard 0`, `--shard 1` or `--shard 2` with the same destination. Run all three shards before fitting. For the earlier comparison, use the reference resale model trained at the November 18 cutoff. The fitter selects only that reference’s prior panels from the paired folder.

Each observation describes a price increase before any additional trade occurs. On the accept path the manager retains control for the rest of the two-hour outcome. On the cancel path a partially filled bid is replayed to the same decision and the earlier acquired units keep their normal sales process. An empty cancellation releases its slot immediately. One order can produce several possible decisions. These rows should never be summed as an account profit.

## Reproduce the funded comparison

```sh
"$py" -m ml.revision.replay "$RUN/tape" --quotes "$RUN/dense" \
  --actions "$RUN/scores/100000000" --capital 100000000 --mode g0b \
  --start 2026-12-02T00:00:00Z --stop 2026-12-12T00:00:00Z \
  --out "$RUN/raises-100m.json"
"$py" -m ml.revision.replay "$RUN/forward" \
  --start 2026-12-12T18:00:00Z --stop 2026-12-13T06:00:00Z \
  --out "$RUN/raises-forward.json"
```

Set `--capital` and `--actions` together for 14M or 250M. The other manager settings are `--mode 0.5` and `--mode 1.0`. Use `--model` for the earlier fit and the corresponding earlier score files. A forward window without daily score files reconstructs its menus on the bundled market models. The separate `ml.bid_replay` command accepts the same account and archive options for the first three controls alone.

Continuous rows are cumulative from the start of the account. Each short session has fresh money, allowances and slots. Only changes in GP may be added across independent starts. The output also records price increases and refusals, unsold stock at cost and at the terminal mark, maximum drawdown, occupied seconds and individual item contributions.
