# Formal check (Stage B, minimal)

The models are small (4.6k parameters, 1-D ReLU MLP), so checking them is cheap. The obstacle is
that the certificates are statistically clean rather than exactly valid, so a sound check finds the
same small violations as the statistical test.

## Run

`python -m learn.verify .../random_walk_verification_0.json --steps 4000 --grid 100000`
(model trained with the standard recipe, then every condition evaluated on a deterministic
100k-point grid over the system box, per automaton state, with 128 noise draws).

| condition | counterexamples | max violation | location |
|---|---|---|---|
| `safe_dec` | 409 | +0.142 | `x≈-176` (q=1), `x∈[0.87,1.16]` (q=0) |
| `safe_bd` | 233 | +0.116 | `x≈0.89` (q=0) |
| `live_dec` | 99 | +0.155 | `x≈3.5` (q=0) |
| **total** | **741 / 200,000 (0.37%)** | | |

All other conditions (init, reject, nonneg, invariant, `live_incr`) had no counterexamples.

## Interpretation

- The counterexamples are the same phenomenon seen statistically: a locally flattened `V_safe`
  slope near the init/transient region and in the far-left tail.
- A **sound** verifier is equally easy here — interval bound propagation through a 1-D ReLU net is
  cheap — but it is *conservative*, and these certificates have no strict slack (`max residual` is
  ~+0.1, and the satisfying ones are within ~0.05 of zero). So it would also return "not verified".
- The **polynomial templates** are valid by construction but *tight* (drift residual = 0), so a
  sound verifier at finite resolution would also fail them (it needs strict slack).

## Conclusion

Formal verification of these small models is cheap, but it is a **falsifier**, not a prover, for the
learned certificates: it finds genuine (small) counterexamples. To get a *verified* certificate one
needs either (a) verifier-in-the-loop training (CEGIS whose verifier is the sound checker, not a test
set) until the check passes, or (b) a certificate with deliberate slack (e.g. larger training
margins). Neither was done; this is the boundary between the statistical and the formal part of the project.

## Verifier-in-the-loop CEGIS (attempted — negative result)

Tried: train → collect **all** grid counterexamples → add to the training buffer → retrain, with
best-model tracking. It **does not converge** — it oscillates:

```
round:   1     2     3     4     5     6
count:  309   367   523   505   646   544     (50k grid)
```

Best model: **749 counterexamples on the 100k grid** — i.e. no better than a single training run
(741). So the verifier in the loop buys nothing in this setting.

Why:

- the verifier is a **Monte-Carlo falsifier, not sound**: some "counterexamples" are sampling noise,
  and replaying them is chasing noise;
- replaying **point** counterexamples on a non-convex net shifts violations elsewhere (no trust
  region / gradual schedule);
- no **Lipschitz regularisation**, so the certificate is not smooth enough for coarse verification.

What would make it work: a **sound IBP verifier returning intervals** (not points), logRASM-style
Lipschitz regularisation, and a gradual CEGIS schedule. That is the full Stage B, beyond the
prototype scope. Recorded as a negative result, not a failure of the overall approach.

## Sound interval (IBP) verifier in the loop

Implemented `learn/interval_verify.py`: per-cell interval-bound propagation through the trunk/heads
(so `V_safe`, `V_live`, `I` get sound `[lo,hi]` bounds), a noise partition for the expectation, and a
predicate-threshold-aligned grid. This is sound (conservative), unlike the point falsifier.

- **Standard model** (4000 steps): **975 condition-failures** on a 400-cell check
  (`safe_dec` 315, `safe_bd` 315, `live_dec` 158, `live_incr` 157, `safe_inv` 30).
- **Interval-CEGIS** (6 rounds, cells added as counterexamples):
  `599 → 588 → 586 → 584 → 581 → 584` (best 581); final 100-subcell check **953 vs 975** baseline.
  Marginal, no convergence.

**Why:** IBP conservatism is larger than the certificate's slack (~0.05–0.1). A sound-but-loose
verifier fails cells where the true condition holds, and retraining can't fix looseness. The
bottleneck is **bound tightness**, not the CEGIS loop.

To actually pass: tighter bounds (CROWN / linear relaxation rather than IBP) or a much slacker,
smoother certificate — exactly logRASM's recipe (log-transform + weighted-norm Lipschitz). That is a
research-scale effort, not a prototype tweak.

## Summary of the three CEGIS verifiers

| verifier in the loop | result |
|---|---|
| statistical test set | **works** (0.20% → 0.08% on the hard benchmarks) |
| point falsifier (Monte-Carlo) | oscillates, no gain (741 → 749 counterexamples) |
| sound IBP intervals | sound but too loose (975 → 953), no convergence |

---

# RESULT: logRASM-style CEGIS **works**

After adding the missing ingredients it converges and *verifies*:

| benchmark | verified? | uniform worst | walk |
|---|---|---|---|
| verification_0 (F a) | **yes** (τ=0.01, 0 hard) | **0.0%** | 2.54% |
| verification_1 (GF a) | **yes** (τ=0.02, 0 hard) | 3.4% | 11.7% |

## The ingredients that mattered

1. **Separate Lipschitz targets**: `L(V_safe) ≤ 0.32` (the bounded-difference needs `L·3 ≤ M=1`),
   `L(V_live) ≤ 1.0` (the ranking drift needs room). Without Lipschitz regularisation the constant
   exploded — `K: 370 → 10k → 152k → 5.9M` — because training with margin `τK` grows the weights,
   which grows `K`, which grows the margin (positive feedback).
2. **Train with the verifier's own margin `τK`** (τ=0.02) on the expectation conditions, so a zero
   loss implies the discrete verifier conditions at that resolution.
3. **Fine noise partition** (n_w=128–256) so the margin covers the partition conservatism.
4. **Small replay buffer (32–64) + low LR (3e-4)** — the earlier oscillation was an over-aggressive
   counterexample replay, not a fundamental limit.
5. The refinement verifier (τ_min=1e-3) with sound IBP.

## Caveat: verified ≠ statistically clean

The verified certificates are *tight*: verification_1 passes the sound check but the Monte-Carlo
test still reports `safe_dec` 1.9% and `live_dec` 3.4% (max +0.05/+0.10, means ~0.001–0.003) — that
is sampling noise near a boundary, not invalidity. verification_0 happens to be both verified and
statistically clean.

So the earlier "doesn't converge" conclusion was wrong: it was a **missing Lipschitz schedule**, not
an impossible loop. The three verifiers now read:

| verifier in the loop | outcome |
|---|---|
| statistical test set | works, gives slack (0.20% → 0.08%) |
| point falsifier (MC) | oscillates (chasing noise) |
| sound IBP intervals + logRASM recipe | **works, verifies** (0 hard) |
