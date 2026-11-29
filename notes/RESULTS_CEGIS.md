# Neural LDBSM results (Stage A: statistical testing)

trained 4000 steps, CEGIS 4 rounds, seed 0, 11 benchmarks

Per-condition **violation rate** on a held-out test set (20k uniform + 5k initial states, 128 noise samples). Lower is better; 0.0000 = condition holds on every test point.

| benchmark | inv init | safe init | safe rej | live nn | inv ind | safe dec | safe bd | safe inv | live dec | live incr | worst | time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| verification_0 | 0.0000 | 0.0000 | — | 0.0000 | 0.0000 | 0.0001 | 0.0008 | 0.0000 | 0.0000 | 0.0000 | 0.0008 | 22s |
| verification_1 | 0.0000 | 0.0000 | — | 0.0000 | 0.0000 | 0.0002 | 0.0012 | 0.0000 | 0.0000 | 0.0000 | 0.0012 | 41s |
| verification_2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0008 | 0.0001 | 0.0000 | 0.0000 | 0.0000 | 0.0008 | 21s |
| verification_3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0006 | 0.0006 | 0.0000 | 0.0001 | 0.0000 | 0.0006 | 22s |
| verification_4 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 10s |
| verification_5 | 0.0000 | 0.0000 | — | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11s |
| control_0 | 0.0000 | 0.0000 | — | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 10s |
| control_1 | 0.0000 | 0.0000 | — | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 10s |
| control_2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11s |
| control_3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 11s |
| control_4 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 10s |

## Gate coverage (fraction of test points in the invariant / in SI)

| benchmark | I>=0 | V_safe<=0 |
|---|---|---|
| verification_0 | 1.000 | 0.845 |
| verification_1 | 1.000 | 0.872 |
| verification_2 | 1.000 | 0.625 |
| verification_3 | 1.000 | 0.701 |
| verification_4 | 1.000 | 0.648 |
| verification_5 | 1.000 | 0.878 |
| control_0 | 1.000 | 0.839 |
| control_1 | 1.000 | 0.840 |
| control_2 | 1.000 | 0.624 |
| control_3 | 1.000 | 0.679 |
| control_4 | 1.000 | 0.627 |

## Learned vs template (known polynomial certificates)


**verification_0**

| condition | learned rate | template rate | learned max | template max |
|---|---|---|---|---|
| inv_init | 0.0000 | 0.0000 | -2.208 | -148.000 |
| safe_init | 0.0000 | 0.0000 | -0.436 | -9.938 |
| safe_rej | nan | nan | 0.000 | 0.000 |
| live_nn | 0.0000 | 0.0000 | -2.412 | -0.125 |
| inv_ind | 0.0000 | 0.0000 | -1.916 | -0.000 |
| safe_dec | 0.0000 | 0.4959 | 0.008 | 0.096 |
| safe_bd | 0.0008 | 0.0000 | 0.033 | 0.000 |
| safe_inv | 0.0000 | 0.0000 | -1.916 | -0.000 |
| live_dec | 0.0000 | 0.3031 | -0.052 | 6.945 |
| live_incr | 0.0000 | 0.5054 | -1.520 | 1.069 |

**verification_1**

| condition | learned rate | template rate | learned max | template max |
|---|---|---|---|---|
| inv_init | 0.0000 | 0.0000 | -2.259 | -74.000 |
| safe_init | 0.0000 | 0.0000 | -0.137 | -0.063 |
| safe_rej | nan | nan | 0.000 | 0.000 |
| live_nn | 0.0000 | 0.0000 | -1.412 | -36.500 |
| inv_ind | 0.0000 | 0.0000 | -1.742 | -0.000 |
| safe_dec | 0.0001 | 0.4985 | 0.007 | 0.102 |
| safe_bd | 0.0014 | 0.0000 | 0.064 | -0.031 |
| safe_inv | 0.0000 | 0.0000 | -1.742 | -0.000 |
| live_dec | 0.0000 | 0.2880 | -0.050 | 0.202 |
| live_incr | 0.0000 | 0.0000 | -1.513 | -92.237 |

## Post-hoc certificate constants (extracted from the trained net, no SMT)

eta = max V_safe over Init; eps = min observed drift over SI; beta/M = min/range of the
one-step change; p_implied = 1 - exp(8*eta*eps/M^2) (Theorem 1). Target p = 0.9999.

| benchmark | eta | eps | beta | M | implied p | meets 0.9999? |
|---|---|---|---|---|---|---|
| verification_0 | -23.46 | +0.032 | -0.371 | 0.986 | 0.997863 | **no** |
| verification_1 | -23.16 | +0.054 | -0.347 | 1.007 | 0.999948 | yes |
| verification_2 | -23.23 | +0.013 | -0.351 | 1.009 | 0.913917 | **no** |
| verification_3 | -23.11 | +0.052 | -0.345 | 0.999 | 0.999937 | yes |
| verification_4 | -23.25 | +0.062 | -0.254 | 0.922 | 0.999999 | yes |
| verification_5 | -23.15 | +0.064 | -0.248 | 0.918 | 0.999999 | yes |
| control_0 | -23.12 | +0.201 | +0.068 | 0.537 | 1.000000 | yes |
| control_1 | -23.12 | +0.237 | +0.104 | 0.502 | 1.000000 | yes |
| control_2 | -23.13 | +0.241 | +0.098 | 0.502 | 1.000000 | yes |
| control_3 | -23.13 | +0.184 | +0.044 | 0.561 | 1.000000 | yes |
| control_4 | -23.13 | +0.204 | +0.065 | 0.552 | 1.000000 | yes |

*Note:* these are sample estimates of the constants, not a formal bound (Stage B). v2/v3 fall short of the target because the achieved drift eps is small — the fixed training margin does not by itself guarantee the target drift.

