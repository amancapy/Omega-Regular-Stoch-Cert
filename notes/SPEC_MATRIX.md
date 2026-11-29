# Specification matrix (only LDBAs shipped with the repo)

learner: standard uniform sampling, 3000 steps, seed 0.
`table1` = one of the paper's six Table-1 specs; the rest are shipped HOAs not used in Table 1.

| pattern | LTL | LDBA | predicate assignment | table1 | worst viol | walk viol | hit_F | time |
|---|---|---|---|---|---|---|---|---|
| F_a | `F a` | Fa.hoa | a=S1 <= 0 | yes | 0.0019 | 0.0481 | 1.000 | 15s |
| G_a | `G a` | Ga.hoa | a=S1 <= 100 | yes | 0.0000 | 0.0225 | 1.000 | 15s |
| GF_a | `G F a` | GFa.hoa | a=S1 <= 0 | yes | 0.0021 | 0.0528 | 1.000 | 14s |
| FG_a | `F G a` | FGa.hoa | a=S1 <= 100 | — | 0.0000 | 0.0259 | 1.000 | 16s |
| a_U_b | `a U b` | aUb.hoa | a=S1 <= 100, b=S1 <= 0 | yes | 0.0020 | 0.0469 | 1.000 | 15s |
| F_a_and_F_b | `F a & F b` | FaFb.hoa | a=S1 <= 0, b=S1 <= 100 | yes | 0.0000 | 0.0262 | 1.000 | 16s |
| G_a_and_F_b | `G a & F b` | GaFb.hoa | a=S1 <= 100, b=S1 <= 0 | yes | 0.0014 | 0.0475 | 1.000 | 16s |
| F_a_and_GF_b | `F a & G F b` | FaGFb.hoa | a=S1 <= 0, b=S1 <= 50 | — | 0.0012 | 0.0512 | 1.000 | 16s |
| FG_not_a_or_GF_b | `F G !a | G F b` | GFaIGFb.hoa | a=S1 <= 0, b=S1 <= 100 | — | 0.0104 | 0.0391 | 1.000 | 15s |

