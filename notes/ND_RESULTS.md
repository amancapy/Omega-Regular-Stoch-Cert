# 2-D / 3-D results (n-D refactor)

The learner was generalised from scalar to vector states: `x: (B,n)`, a polynomial evaluator
(degree ≤ 4) replacing the affine one, per-dimension dynamics, general polynomial predicates, and
`V_safe`'s affine skip promoted to `x @ W[q] + b[q]` (slope init `0.3/n`). 1-D is the `n=1` case and
reproduces the earlier numbers.

## Benchmarks

| benchmark | dim | dynamics | spec | note |
|---|---|---|---|---|
| rw2d | 2 | `S_i' = S_i + D_i`, `D~U[-2,1]²` | `GF(S1+S2 ≤ 0)` | transient drift |
| rw3d | 3 | `S_i' = S_i + D_i`, `D~U[-2,1]³` | `GF(S1+S2+S3 ≤ 0)` | transient drift |
| spiral2d | 2 | `x' = [[.9,-.4],[.4,.9]]x + D` | `F(‖x‖² ≤ 0.25)` | contraction + rotation |
| vdp2d | 2 | Van der Pol (Euler) | `GF(S1 ≥ 1)` | limit cycle |
| lv2d | 2 | Lotka–Volterra (τ=0.01) | `GF(S1 ≥ 60)` | closed orbit |

## Results

| benchmark | uniform worst | walk viol | verdict |
|---|---|---|---|
| rw2d | 1.65% (`safe_bd`) | **0.72%** | clean |
| rw3d | 1.21% (`safe_bd`) | **0.12%** | clean |
| spiral2d | 1.08% | **54.0%** (49.6% with walk training) | affine prior fails |
| vdp2d | 28.4% | **91.5%** | not LDBSM-certifiable |
| lv2d | 17.3% | **90.2%** | not LDBSM-certifiable |
| verification_1 (1-D) | 0.23% | 3.71% | unchanged (regression check) |

## Findings

1. **Transient n-D systems work.** rw2d/rw3d train cleanly; the affine `V_safe` prior is exactly right
   for drift-to-a-sink dynamics, and the walk test agrees (0.1–0.7%).
2. **Rotation breaks the affine prior.** In spiral2d no *affine* function decreases in expectation under
   a rotation, so `safe_dec` fails on ~half the reachable states (walk 54%) while the uniform test reports
   1%. Fix: a quadratic skip (`-c‖x‖²`) or relaxing the `head_safe` L2 so the net can learn the radial
   shape. This is a *prior* limitation, not a refactor bug.
3. **Oscillators are not LDBSM-certifiable.** On a closed orbit (Van der Pol limit cycle, LV closed
   orbit) no function can decrease in expectation by ε > 0 around the loop. The learner fails exactly
   as theory predicts (17–28% uniform, ~90% walk). The paper's benchmarks are all transient for this
   reason; these two are useful negative controls.
4. **The uniform/walk gap persists in n-D** and is largest exactly where the prior is wrong (spiral:
   1% vs 54%), reinforcing that walk validation is the more reliable metric.

## Next steps

- Quadratic skip for `V_safe` (and `V_live`) to handle rotation/contraction systems.
- 3-D contraction/spiral variant (rw3d already covers coupling).
- Re-run the 9-pattern matrix over rw2d/rw3d once the prior is fixed.
