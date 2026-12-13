# What future knowledge could buy

See the [comparison plan](../../research/r35/merchant-checkin-headroom-protocol.md) and [results](../../research/r35/merchant-checkin-headroom-study.md). This package uses future outcomes deliberately. Keep it separate from production and from training inputs.

## Reproduce the comparison

Use the Python environment with ML dependencies including SciPy. Set STUDY, ROOT, CYCLE and FRACTION as in [the price treatment replay](../checkin_fraction/README.md). OUT contains the comparison protocol. HEADROOM is a private work directory. All order paths and solver certificates stay in this directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -- original-10 original-0 original-22 original-100 gradual-10 gradual-22
python -m ml.checkin_headroom.panel "$STUDY" "$ROOT" "$CYCLE" "$HEADROOM" "$@"
python -m ml.checkin_headroom.validate "$STUDY" "$ROOT" "$CYCLE" "$HEADROOM" "$@"
python -m ml.checkin_headroom.picker "$STUDY" "$ROOT" "$CYCLE" "$HEADROOM" "$FRACTION" "$@"
python -m ml.checkin_headroom.solve "$HEADROOM" "$@"
python -m ml.checkin_headroom.audit "$STUDY" "$ROOT" "$CYCLE" "$HEADROOM" "$FRACTION" "$@"
python -m ml.checkin_headroom.report "$HEADROOM" "$OUT"
python -m ml.checkin_headroom.report "$HEADROOM" "$OUT" --check
```

The keys express exact-price shares in thousandths. Each uses 100 thousandths through the price. The solver skips existing cases on resume. The audit reconstructs the program and checks every receipt. Integer search can return a different feasible schedule on another solver version. With just the repository, run `python3 research/r35/verify-merchant-checkin-headroom.py` to validate released summaries. Full certificate verification uses the archived prices and volumes.

## Why the ceiling holds

For each item and bid date, the entry volume and subsequent listing volumes follow a fixed path of quotes. A request can fill partially. A position with unsold stock at the end can be replaced, for the purpose of an upper bound, by one that acquired exactly the units ultimately sold. These units follow the same first-come sale path. This change only frees slots and committed cash and drops any terminal markdown. The original account never marks stock above cost. A request that bought nothing or sold nothing contributes at most zero.

Consider ending the position after each successive nonempty sale. A quantity between two such endpoints is a mixture of the neighboring completed quantities. Include the option of zero units. On every date, sale proceeds, working capital and inventory at cost interpolate exactly. The mixed position can use a fraction of a slot or of a family restriction, which makes the model more permissive. A position with cumulative earnings no higher than its earlier peak can be replaced by the shorter position that reached that peak. Up to that peak, its cash commitment was no larger. After that peak it has released its slot and has at least as much realized gain at every remaining step. A later profitable endpoint still includes all earlier losses.

For each decision, first bound the working balance using the opening GP plus the gains available through that decision. Treat any intermediate position as closed on its best prefix so far. Ignore cash and family conflicts for this preliminary calculation, keeping at most eight intervals active. For each identical start and finish, only the eight largest gains can help. The solver assigns nonnegative prices to occupied intervals. Eight times their sum plus every positive excess of an opportunity's gain over those prices certifies the optimistic balance. This induction starts with the opening GP. It supplies a safe upper limit for the one-quarter cap at each new bid.

In the main linear program each profitable endpoint has a weight between zero and one. For each check-in constrain total active weight to eight and active weight per shared family to one. The total cost of unsold units and new bids must fit the current balance, and new exposure per family must fit one quarter of it. Balance at cost can grow only by realized sales collected since the previous visit. These rules relax the full funded bid and permit dividing positions. A player can only do worse than or equal to this optimum under the same menu, calendar and fill assumptions.

For exact integer rows `Ax ≤ b`, objective `cᵀx` and box `0 ≤ x ≤ 1`, every nonnegative multiplier vector `u` gives the bound

```text
cᵀx ≤ bᵀu + sum(max(0, c − Aᵀu)).
```

The price estimates from the solver are rounded to billionths. Python integers evaluate the formula before division, including the contribution from every residual. A small optimization error can loosen this ceiling. It cannot turn the ceiling into a lower bound. Only the final bound is rounded down because real trade gains use integer GP.

## A schedule that actually fits the simulation

A second search starts with the 280 opportunities with the lowest opportunity cost under the relaxation and adds its entire positive support. A binary decision reserves a slot until a chosen listing clears. An integer quantity can vary within the last selling interval. Stop the search at a relative gap of 0.05% or 300 nodes. The resulting schedule needs no optimality claim. Check every quantity, family, payment and return visit using integer arithmetic, then resubmit it to the ordinary simulation and independently reconstruct all orders. Require no remaining stock and exact agreement between the cash gain and the proposed schedule. The amount is attainable only with the benefit of future knowledge in this model.
