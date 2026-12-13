# A paper board from prices alone

[Results](../../research/r35/merchant-rules-study.md) · [Procedure](../../research/r35/merchant-rules-protocol.md)

Use the repository's ML environment for the numerical and table packages. `ml.merchant_rules` reads a dated market checkpoint and uses no fitted predictor for the four formula scores. The extended evaluation supplies separate learned controls.

```sh
python -m ml.merchant_rules "$ARCHIVE" --at 2026-12-12T17:55:30Z \
    --capital 28m --score repeat --json
python3 research/r35/verify-merchant-rules.py
```

Choose `same_sizes`, `flow`, `all_paths` or `repeat`. Supply `--cash`, `--slots`, `--free`, `--used` and `--exclude` to represent existing commitments on a hypothetical board. See `python -m ml.merchant_rules --help` for the argument formats. The output is advisory and reads no account unless a local account database is explicitly supplied.

The historical comparison needs the same dated market archive, original five-minute menus, the original quantity and score cache, the market and repricing model files and the original evaluation results. Use the complete control files for the same capital and period. The last argument takes a list. The code checks all shared original controls and cache digests.

```sh
python -m ml.merchant_rules.replay final "$ARCHIVE" "$MENUS" "$PUBLIC_MODEL" \
    "$REPRICED_MODEL" "$ORIGINAL_SCORES" "$CACHE" "$OUTPUT" \
    --capital 100000000 --controls "$MAIN" "$SCALES" "$CONTINUOUS" "$CONTINUOUS_SCALES"
```

For later starts, `replay.prospective` takes the archive, UTC start and exclusive stop as whole epoch seconds, the paths to both fitted controls, and the capital. The returned accounts each represent one complete three-hour session. Passing precomputed quotes requires strictly equivalent decision clocks and the same dated market inputs.
