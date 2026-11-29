# Leave-one-spec-out (shared trunk, per-pattern heads)

same 1-D system; joint training on 8 specs (5000 steps), then freeze trunk + train only the held-out head (2500 steps).
baseline = full per-spec training of the same size.

| held-out spec | LOSO walk viol | LOSO uniform worst | LOSO time | full walk viol | full uniform worst | full time |
|---|---|---|---|---|---|---|
| GF_a | 0.0374 | 0.0027 | 42s | 0.0394 | 0.0018 | 14s |
| a_U_b | 0.0364 | 0.0025 | 44s | 0.0429 | 0.0018 | 15s |
| FG_not_a_or_GF_b | 0.0253 | 0.0127 | 42s | 0.0355 | 0.0101 | 14s |
