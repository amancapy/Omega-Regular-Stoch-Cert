# Neural LDBSM results (Stage A: statistical testing)

trained 4000 steps, seed 0, 11 benchmarks

Per-condition **violation rate** on a held-out test set (20k uniform + 5k initial states, 128 noise samples). Lower is better; 0.0000 = condition holds on every test point.

| benchmark | inv init | safe init | safe rej | live nn | inv ind | safe dec | safe bd | safe inv | live dec | live incr | worst | time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| verification_0 | 0.0000 | 0.0000 | — | 0.0000 | 0.0000 | 0.0020 | 0.0012 | 0.0000 | 0.0009 | 0.0000 | 0.0020 | 19s |
| verification_1 | 0.0000 | 0.0000 | — | 0.0000 | 0.0000 | 0.0020 | 0.0012 | 0.0000 | 0.0007 | 0.0000 | 0.0020 | 19s |
| verification_2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0017 | 0.0010 | 0.0000 | 0.0008 | 0.0000 | 0.0017 | 21s |
| verification_3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0014 | 0.0009 | 0.0000 | 0.0007 | 0.0000 | 0.0014 | 20s |
| verification_4 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 20s |
| verification_5 | 0.0000 | 0.0000 | — | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 20s |
| control_0 | 0.0000 | 0.0000 | — | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 21s |
| control_1 | 0.0000 | 0.0000 | — | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 21s |
| control_2 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 21s |
| control_3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 22s |
| control_4 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 21s |

## Gate coverage (fraction of test points in the invariant / in SI)

| benchmark | I>=0 | V_safe<=0 |
|---|---|---|
| verification_0 | 1.000 | 0.849 |
| verification_1 | 1.000 | 0.875 |
| verification_2 | 1.000 | 0.630 |
| verification_3 | 1.000 | 0.704 |
| verification_4 | 1.000 | 0.646 |
| verification_5 | 1.000 | 0.879 |
| control_0 | 1.000 | 0.840 |
| control_1 | 1.000 | 0.840 |
| control_2 | 1.000 | 0.624 |
| control_3 | 1.000 | 0.678 |
| control_4 | 1.000 | 0.627 |

## Learned vs template (known polynomial certificates)


**verification_0**

| condition | learned rate | template rate | learned max | template max |
|---|---|---|---|---|
| inv_init | 0.0000 | 0.0000 | -2.537 | -148.000 |
| safe_init | 0.0000 | 0.0000 | -0.066 | -9.938 |
| safe_rej | nan | nan | 0.000 | 0.000 |
| live_nn | 0.0000 | 0.0000 | -0.420 | -0.125 |
| inv_ind | 0.0000 | 0.0000 | -1.766 | -0.000 |
| safe_dec | 0.0021 | 0.4928 | 0.147 | 0.082 |
| safe_bd | 0.0012 | 0.0000 | 0.104 | 0.000 |
| safe_inv | 0.0000 | 0.0000 | -1.766 | -0.000 |
| live_dec | 0.0010 | 0.3035 | 0.123 | 6.261 |
| live_incr | 0.0000 | 0.5039 | -1.686 | 1.110 |

**verification_1**

| condition | learned rate | template rate | learned max | template max |
|---|---|---|---|---|
| inv_init | 0.0000 | 0.0000 | -2.307 | -74.000 |
| safe_init | 0.0000 | 0.0000 | -0.221 | -0.063 |
| safe_rej | nan | nan | 0.000 | 0.000 |
| live_nn | 0.0000 | 0.0000 | -0.432 | -36.500 |
| inv_ind | 0.0000 | 0.0000 | -1.833 | -0.000 |
| safe_dec | 0.0021 | 0.4987 | 0.115 | 0.096 |
| safe_bd | 0.0012 | 0.0000 | 0.136 | -0.031 |
| safe_inv | 0.0000 | 0.0000 | -1.833 | -0.000 |
| live_dec | 0.0014 | 0.2940 | 0.055 | 0.191 |
| live_incr | 0.0000 | 0.0000 | -0.956 | -92.228 |
