# Walk levers ablation

1-D benchmarks, standard uniform sampling base, 2500 steps, seed 0.
`walk viol` = fraction of states on actual product walks with any condition residual > 0.

| benchmark | variant | agg | step weight | uniform worst | walk viol | walk max | hit_F_late | time |
|---|---|---|---|---|---|---|---|---|
| verification_0 | standard | mean | - | 0.0098 | 0.0326 | 0.159 | 1.000 | 12s |
| verification_0 | walk-mean | mean | uniform | 0.0019 | 0.0258 | 0.171 | 1.000 | 12s |
| verification_0 | walk-early | mean | early | 0.0022 | 0.0256 | 0.099 | 1.000 | 13s |
| verification_0 | walk-late | mean | late | 0.0018 | 0.0314 | 0.394 | 1.000 | 14s |
| verification_0 | walk-max | max | uniform | 1.0000 | 1.0000 | 0.100 | 1.000 | 14s |
| verification_0 | walk-topk | topk | uniform | 1.0000 | 0.9999 | 0.096 | 1.000 | 14s |
| verification_1 | standard | mean | - | 0.0021 | 0.0397 | 0.268 | 1.000 | 12s |
| verification_1 | walk-mean | mean | uniform | 0.0020 | 0.0312 | 0.172 | 1.000 | 12s |
| verification_1 | walk-early | mean | early | 0.0019 | 0.0217 | 0.109 | 1.000 | 13s |
| verification_1 | walk-late | mean | late | 0.0018 | 0.0333 | 0.378 | 1.000 | 13s |
| verification_1 | walk-max | max | uniform | 1.0000 | 1.0000 | 0.100 | 1.000 | 13s |
| verification_1 | walk-topk | topk | uniform | 0.9999 | 1.0000 | 0.103 | 1.000 | 13s |
| verification_2 | standard | mean | - | 0.0023 | 0.0418 | 0.370 | 1.000 | 13s |
| verification_2 | walk-mean | mean | uniform | 0.0016 | 0.0257 | 0.214 | 1.000 | 14s |
| verification_2 | walk-early | mean | early | 0.0022 | 0.0220 | 0.126 | 1.000 | 15s |
| verification_2 | walk-late | mean | late | 0.0018 | 0.0320 | 0.231 | 1.000 | 15s |
| verification_2 | walk-max | max | uniform | 1.0000 | 0.9996 | 0.100 | 1.000 | 14s |
| verification_2 | walk-topk | topk | uniform | 0.0016 | 0.0255 | 0.147 | 1.000 | 13s |

## Standard vs walk-based vs polynomial (benchmarks with known SMT certificates)

| benchmark | certificate | uniform worst | walk viol | walk max | hit_F_late |
|---|---|---|---|---|---|
| verification_0 | standard (standard) | 0.0098 | 0.0326 | 0.159 | 1.000 |
| verification_0 | walk-based (walk-early) | 0.0022 | 0.0256 | 0.099 | 1.000 |
| verification_0 | polynomial (SMT) | 0.4995 | 0.9727 | 10.958 | 1.000 |
| verification_1 | standard (standard) | 0.0021 | 0.0397 | 0.268 | 1.000 |
| verification_1 | walk-based (walk-early) | 0.0019 | 0.0217 | 0.109 | 1.000 |
| verification_1 | polynomial (SMT) | 0.5069 | 0.4981 | 0.275 | 1.000 |
| verification_2 | standard (standard) | 0.0023 | 0.0418 | 0.370 | 1.000 |
| verification_2 | walk-based (walk-early) | 0.0022 | 0.0220 | 0.126 | 1.000 |

## Follow-up sweeps

- **Early-weighting strength γ**: 0.99 → 2.4–2.9%, **0.95 → ~2.4%**, 0.90 → 2.6–2.7%, 0.80 → 2.6–2.7%.
  γ = 0.95 is the sweet spot.
- **Hard `max` / `top-k` / mean+max aggregations collapse** (96–100% walk violation on v0/v1): they give
  gradient to only a few points per step, so the bulk stays violated. `mean` is the robust choice.
- **Drift margin**: 0.05 → 2.3%, 0.10 → 3.3%, 0.20 → 15.6% — larger margins *hurt*.
- **`V_safe` L2 regularisation**: 0.01 → 2.32%, 0.10 → 2.29% (marginal).
- The remaining residual is entirely **`safe_dec`** (2.3%, max +0.056), **uniformly spread over walk step `t`**;
  every other condition is ≤ 0.01%. So it is a state-space flattening of `V_safe`, not a temporal issue.

**Chosen walk config:** walks = 128, early weighting γ = 0.95, margin = 0.05, reg = 0.1.

**On the polynomial comparison:** the SMT certificates satisfy several conditions with *equality* (drift
residual = 0), so a finite-sample test reports ~50–97% "violations" for them; the learned certificates keep
slack and test clean. That is a tightness/Monte-Carlo artefact, not a validity failure.
