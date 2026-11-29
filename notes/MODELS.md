# Models, inputs, data, training loop (brief)

## 1. The learned model — `LDBSMNet`

One small MLP with a shared trunk and three (or four) heads:

```
x  (B,)            ─┐
q  one-hot (B,|Q|) ─┴─► [Linear → ReLU → Linear → ReLU] ─┬─► head_safe → V_safe
                     (1+|Q| → 64 → 64)                    ├─► head_live → softplus → V_live
                                                           ├─► head_inv  → I  (region I≥0)
                                                           └─► head_pi   → tanh → u  (control only)
```

`V_safe` has an **affine skip** on top of the net output:

```
V_safe(x,q) = slope[q]·x + bias[q] + head_safe(features)
```

with `slope`, `bias` per automaton state (initialised template-like: slope 0.3 on
non-rejecting states, flat +10 on rejecting states). This is what makes the drift
slope correct from step 0.

**Size:** 4,616 parameters for |Q|=2 up to 4,748 for |Q|=4 (+65 with a policy head).
`hidden = 64`, two hidden layers, ReLU.

### Inputs / outputs (shapes and dtypes)

| tensor | shape | dtype | meaning |
|---|---|---|---|
| `x` | (B,) | float32 | 1-D system state |
| `q` | (B,) | int64 | LDBA state index |
| `qoh` | (B, \|Q\|) | float32 | one-hot of `q` |
| `w` | (B, N) | float32 | N noise draws per point |
| `xp` | (B, N) | float32 | next states `f(x,u,w)` |
| `qn` | (B,) | int64 | next LDBA state `δ(q,L(x))` |
| `is_init` | (B,) | bool | point lies in `Init` |
| `V_safe`, `V_live`, `I` | (B,) | float32 | head outputs |
| `u` | (B,) | float32 | policy output (control only) |

### Fixed vs learned

| parameter | value | role |
|---|---|---|
| `eps_s` | 0.05 | safety drift target (fixed) |
| `eta_s` | `ln(1−p)/(8·eps_s)` ≈ −23.03 | derived so the Thm-1 bound is exact |
| `eps_l` | 0.1 | liveness drift target (fixed) |
| `M_l` | 2.0 | bounded-increase constant (fixed) |
| `beta_s` | learned, init −0.35 | bounded-difference offset |
| weights | learned | all trunk/heads, `slope`/`bias` |

## 2. The baseline model — `PolyCert`

The known polynomial certificates from the paper / repo docs, stored as
`(constant, slope)` per state per head. No training; just evaluated on the same test set.

## 3. Data — no fixed dataset, sampled online

Every training step draws a fresh batch (`make_batch`):

| component | count | distribution |
|---|---|---|
| uniform states | `B_u = 512` | `x ~ U[-200, 150]`, `q ~ U{0..\|Q\|-1}` |
| initial states | `B_i = 128` | `x ~ U[2, 3]`, `q = q_init` |
| noise per point | `N = 8` | `w ~ U(w_lo, w_hi)` (benchmark-dependent) |
| CEGIS buffer | ≤ 2048 | hardest `(x,q)` from previous rounds |

Batch size = 512 + 128 (+ buffer samples). The evaluation set is **fixed** (seed 1234):
20k uniform + 5k initial states, with `N = 128` noise draws per point.

> **No trajectory sampling.** We never roll out a walk. Each training/eval point is an i.i.d.
> draw of `(x,q)`; the expectation `E_w[V(x')]` uses `N` independent **single-step** noise
> draws. This matches the LDBSM conditions, which are one-step/local implications (the SMT
> also quantifies `∀x, ∀w` one step at a time). "Random walk" is the name of the *system*
> being certified, not the sampling procedure.

## 4. Training loop

```
Adam(lr=1e-3)
repeat `steps` times:
    x, q, is_init ← make_batch(...)          # fresh each step
    cur, nxt ← forward on (x,q) and on (x',q') for N noise samples
    residuals ← 10 LDBSM condition residuals (positive = violated)
    loss ← Σ w_c · mean(ReLU(residual_c + margin))       # margin = 5e-2
         + 1e-2 · ‖head_safe‖²                           # keep V_safe ≈ affine
    loss.backward(); opt.step()
```

Condition weights: safety/invariant terms 1.0; liveness terms 0.2; `live_nn` 0.0
(`V_live` is softplus, so ≥0 by construction).

**CEGIS mode** (`--cegis R`): repeat R rounds of `steps=2000` training → evaluate →
collect the top-2048 highest-residual `(x,q)` into the buffer → retrain on fresh samples +
buffer; keep the best model across rounds. Stops early when the worst condition violation
drops below `1e-3`.

## 5. Evaluation

On the fixed held-out set, for each of the 10 conditions report the applicability mask
(gate `I≥0`, `V_safe≤0`), the **violation rate**, and the **max/mean violation magnitude**.
A post-hoc pass also extracts `(eta, eps, beta, M)` in closed form from the trained net and
reports the implied Theorem-1 probability `p = 1 − exp(8·eta·eps/M²)`.
