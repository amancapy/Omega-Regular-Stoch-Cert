"""The omega-regular patterns for which the paper/repo *ships* an LDBA.

Only these are used — no hand-built automata. Each entry gives the LTL string, the HOA file
(relative to the repo's benchmark dir), the AP names, and whether it appears in the paper's
Table 1 (the 6 benchmark specs) or is an extra shipped HOA.
"""
SPECS = {
    "F_a": {
        "ltl": "F a", "hoa": "Fa.hoa", "aps": ["a"], "table1": True,
        "assign": {"a": "S1 <= 0"},
    },
    "G_a": {
        "ltl": "G a", "hoa": "Ga.hoa", "aps": ["a"], "table1": True,
        "assign": {"a": "S1 <= 100"},
    },
    "GF_a": {
        "ltl": "G F a", "hoa": "GFa.hoa", "aps": ["a"], "table1": True,
        "assign": {"a": "S1 <= 0"},
    },
    "FG_a": {
        "ltl": "F G a", "hoa": "FGa.hoa", "aps": ["a"], "table1": False,
        "assign": {"a": "S1 <= 100"},
    },
    "a_U_b": {
        "ltl": "a U b", "hoa": "aUb.hoa", "aps": ["a", "b"], "table1": True,
        "assign": {"a": "S1 <= 100", "b": "S1 <= 0"},
    },
    "F_a_and_F_b": {
        "ltl": "F a & F b", "hoa": "FaFb.hoa", "aps": ["a", "b"], "table1": True,
        "assign": {"a": "S1 <= 0", "b": "S1 <= 100"},
    },
    "G_a_and_F_b": {
        "ltl": "G a & F b", "hoa": "GaFb.hoa", "aps": ["a", "b"], "table1": True,
        "assign": {"a": "S1 <= 100", "b": "S1 <= 0"},
    },
    "F_a_and_GF_b": {
        "ltl": "F a & G F b", "hoa": "FaGFb.hoa", "aps": ["a", "b"], "table1": False,
        "assign": {"a": "S1 <= 0", "b": "S1 <= 50"},
    },
    "FG_not_a_or_GF_b": {
        "ltl": "F G !a | G F b", "hoa": "GFaIGFb.hoa", "aps": ["a", "b"], "table1": False,
        "assign": {"a": "S1 <= 0", "b": "S1 <= 100"},
    },
}

PAPER_TABLE1 = {k for k, v in SPECS.items() if v["table1"]}
