# Product-walk sampling: first results

Implemented `learn/walks.py`:
- `product_walk` — roll out `(x_t, q_t)` trajectories in the system × LDBA product
  (`q_{t+1}=δ(q_t,L(x_t))`, `x_{t+1}=f(x_t,u_t,w_t)`, `w_t∼d`), from `x_0∼Init`, `q_0=q_init`.
- `walk_buffer` — a fixed pool of visited states mixed into training batches (`--walks N`).
- `walk_validation` — empirical check on actual runs: LDBA-acceptance proxies plus
  per-state condition residuals (fresh noise at each visited state).

## Result: the uniform test set was optimistic

`safe_dec` violation rate (worst drift condition), plus the fraction of **walk states** where
*any* condition residual is positive:

| benchmark | uniform test | walk states (base) | walk states (+walk-mixed training) | hit_F |
|---|---|---|---|---|
| verification_0 (F a) | 0.20% | **3.86%** | 2.76% (64 walks) | 1.000 |
| verification_1 (GF a) | 0.20% | **3.30%** | 2.75% (128 walks) | 1.000 |
| verification_2 (a U b) | 0.17% | **3.44%** | 2.44% (128 walks) | 1.000 |

So on the **reachable distribution** the drift conditions fail on ~3.4% of states — 10–15× worse
than the uniform test suggested. Uniform sampling over `[-200,150]` is dominated by unreachable
states (`x>3`), where `V_safe>0` and the drift conditions are gated off.

## Where they fail (verification_0 base model)

- `safe_dec` 3.43% (max +0.166), `safe_bd` 0.64%, `live_dec` 1.44% of walk states.
- Violators spread over `x∈[-122, 5]` (median −37), with a spike near `x∈[0,10)`; by automaton
  state, `q=1` (773) dominates `q=0` (240).

## What mixing walks buys

Modest: ~20–30% reduction in walk-state violations (3.9→2.8, 3.3→2.8, 3.4→2.4), with the
uniform-test numbers essentially unchanged. The remaining violations are spread across the
reachable set, and the **mean** loss dilutes them — which is exactly where Badings' point about
`max`/`min` vs `mean` aggregation becomes actionable: hard-mining the per-batch worst points
(or a `max` loss) is the natural next lever, not more uniform samples.

## Caveats

- `state_viol_frac` uses 32 noise draws per state, so some of the residual is Monte-Carlo noise;
  but the max violations (+0.17…+0.23) are well above the noise floor.
- For control benchmarks the training walk buffer is generated with a zero policy (`u=0`), so it
  is not yet the policy-induced reachable set; `walk_validation` *does* use the learned policy.
- Spec-hit proxies are 1.0 on all walks (every run reaches F), so the *property* is empirically
  satisfied; the issue is the *certificate conditions* on the reachable set.
