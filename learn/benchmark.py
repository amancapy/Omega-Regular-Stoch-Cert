"""Benchmark loading: JSON input + HOA LDBA, vectorized n-D polynomial dynamics.

State `x` is always (B, n). For the shipped 1-D benchmarks n=1. The polynomial layer supports
degree <= 4, which covers the standard Lotka-Volterra / Van der Pol / linear systems.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field

import torch

_MAX_DEG = 4


# --------------------------------------------------------------------------- polynomial
class Poly:
    """Sparse multivariate polynomial: {monomial tuple -> coefficient}."""

    def __init__(self, terms=None, nvars=1):
        self.nvars = nvars
        self.terms = {tuple(k): float(v) for k, v in (terms or {}).items() if v != 0.0}

    def __add__(self, other):
        o = _as_poly(other, self.nvars)
        t = dict(self.terms)
        for k, v in o.terms.items():
            t[k] = t.get(k, 0.0) + v
        return Poly(t, self.nvars)

    __radd__ = __add__

    def __neg__(self):
        return Poly({k: -v for k, v in self.terms.items()}, self.nvars)

    def __sub__(self, other):
        return self + (-_as_poly(other, self.nvars))

    def __rsub__(self, other):
        return _as_poly(other, self.nvars) + (-self)

    def __mul__(self, other):
        o = _as_poly(other, self.nvars)
        t = {}
        for k1, v1 in self.terms.items():
            for k2, v2 in o.terms.items():
                k = tuple(a + b for a, b in zip(k1, k2))
                if sum(k) > _MAX_DEG:
                    raise ValueError(f"polynomial degree > {_MAX_DEG}")
                t[k] = t.get(k, 0.0) + v1 * v2
        return Poly(t, self.nvars)

    __rmul__ = __mul__

    def __pow__(self, p):
        if not isinstance(p, int) or p < 0:
            raise ValueError("only non-negative integer powers")
        r = Poly({(0,) * self.nvars: 1.0}, self.nvars)
        for _ in range(p):
            r = r * self
        return r


def _as_poly(v, nvars):
    if isinstance(v, Poly):
        if v.nvars != nvars:
            raise ValueError("arity mismatch")
        return v
    return Poly({(0,) * nvars: float(v)}, nvars)


def parse_poly(expr: str, var_names) -> Poly:
    n = len(var_names)
    ns = {}
    for i, name in enumerate(var_names):
        m = [0] * n
        m[i] = 1
        ns[name] = Poly({tuple(m): 1.0}, n)
    return _as_poly(eval(expr, {"__builtins__": {}}, ns), n)


def eval_poly(poly: Poly, vals: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(vals.shape[0], device=vals.device, dtype=vals.dtype)
    for monom, coef in poly.terms.items():
        term = torch.full_like(out, coef)
        for i, p in enumerate(monom):
            if p:
                term = term * vals[:, i].pow(p)
        out = out + term
    return out


# --------------------------------------------------------------------------- conditions / boxes
_CMP = {"<=": torch.le, ">=": torch.ge, "<": torch.lt, ">": torch.gt, "==": torch.eq}
_CHAIN = re.compile(r"^(.*?)\s*(<=|>=|<|>)\s*(.*?)\s*(<=|>=|<|>)\s*(.*)$")
_BIN = re.compile(r"^(.*?)\s*(<=|>=|<|>)\s*(.*)$")
_SVAR = re.compile(r"^S(\d+)$")


def _state_vars(n):
    return [f"S{i + 1}" for i in range(n)]


def cond_eval(x: torch.Tensor, expr: str) -> torch.Tensor:
    """Evaluate a conjunction of polynomial inequalities on the state x (B,n)."""
    n = x.shape[-1]
    var_names = _state_vars(n)
    out = None
    for part in [p.strip() for p in expr.split(" and ")]:
        m = _CHAIN.match(part)
        if m and m.group(1).strip() and m.group(3).strip() and m.group(5).strip():
            a, op1, b, op2, c = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)
            pa, pb, pc = parse_poly(a, var_names), parse_poly(b, var_names), parse_poly(c, var_names)
            t = _CMP[op1](eval_poly(pa, x), eval_poly(pb, x)) & _CMP[op2](eval_poly(pb, x), eval_poly(pc, x))
        else:
            m = _BIN.match(part)
            if not m:
                raise ValueError(f"cannot parse condition: {part!r}")
            lhs, op, rhs = m.group(1).strip(), m.group(2), m.group(3).strip()
            t = _CMP[op](eval_poly(parse_poly(lhs, var_names), x), eval_poly(parse_poly(rhs, var_names), x))
        out = t if out is None else (out & t)
    return out


def parse_box(expr: str, n: int):
    """Parse a system/initial space into per-dimension (lo, hi) tensors."""
    lo = torch.full((n,), -200.0)
    hi = torch.full((n,), 200.0)
    for part in expr.split(" and "):
        m = _CHAIN.match(part.strip())
        if m and m.group(1).strip() and m.group(3).strip() and m.group(5).strip():
            a, b, c = m.group(1).strip(), m.group(3).strip(), m.group(5).strip()
            mv = _SVAR.match(b)
            if not mv:
                continue
            i = int(mv.group(1)) - 1
            lo[i], hi[i] = float(a), float(c)
            continue
        m = _BIN.match(part.strip())
        if not m:
            continue
        lhs, op, rhs = m.group(1).strip(), m.group(2), m.group(3).strip()
        mv = _SVAR.match(lhs)
        if mv:
            i = int(mv.group(1)) - 1
            if op in ("<=", "<"):
                hi[i] = float(rhs)
            else:
                lo[i] = float(rhs)
            continue
        mv = _SVAR.match(rhs)
        if mv:
            i = int(mv.group(1)) - 1
            if op in (">=", ">"):
                hi[i] = float(lhs)
            else:
                lo[i] = float(lhs)
    return lo, hi


# --------------------------------------------------------------------------- LDBA (unchanged)
class LDBA:
    def __init__(self, n, start, accepting, transitions, ap_names):
        self.n = n
        self.start = int(start)
        self.accepting = set(int(a) for a in accepting)
        self.transitions = transitions
        self.ap_names = list(ap_names)
        self.reject = self._compute_reject()

    def _compute_reject(self):
        rev = {q: set() for q in range(self.n)}
        for q, trs in self.transitions.items():
            for _, d in trs:
                rev[d].add(q)
        seen = set(self.accepting)
        stack = list(self.accepting)
        while stack:
            q = stack.pop()
            for p in rev[q]:
                if p not in seen:
                    seen.add(p)
                    stack.append(p)
        return {q for q in range(self.n) if q not in seen}


def parse_hoa(path: str) -> LDBA:
    n = start = None
    ap_names, accepting, transitions = [], [], {}
    cur_q, in_body = None, False
    for raw in open(path, encoding="utf-8"):
        s = raw.strip()
        if s.startswith("AP:"):
            ap_names = re.findall(r'"([^"]*)"', s)
        elif s.startswith("States:"):
            n = int(s.split()[1])
        elif s.startswith("Start:"):
            start = int(s.split()[1])
        elif s == "--BODY--":
            in_body = True
        elif s == "--END--":
            in_body = False
        elif in_body and s.startswith("State:"):
            cur_q = int(s.split()[1])
            transitions.setdefault(cur_q, [])
            if "{" in s:
                accepting.append(cur_q)
        elif in_body and s.startswith("[") and cur_q is not None:
            m = re.match(r"\[([^\]]*)\]\s*(\d+)", s)
            transitions[cur_q].append((m.group(1).strip(), int(m.group(2))))
    return LDBA(n, start, accepting, transitions, ap_names)


def guard_to_torch(guard: str, bits: torch.Tensor) -> torch.Tensor:
    if guard.strip() == "t":
        return torch.ones(bits.shape[0], dtype=torch.bool, device=bits.device)
    expr = re.sub(r"([0-9])", r"b\1", guard).replace("!", "~")
    ns = {f"b{i}": bits[:, i] for i in range(bits.shape[1])}
    return eval(expr, {"__builtins__": {}}, ns)


def product_next(q: torch.Tensor, bits: torch.Tensor, ldba: LDBA) -> torch.Tensor:
    qn = torch.empty_like(q)
    for state in range(ldba.n):
        mask = q == state
        if not bool(mask.any()):
            continue
        dests = torch.zeros(int(mask.sum()), dtype=torch.long, device=q.device)
        for guard, dest in ldba.transitions[state]:
            g = guard_to_torch(guard, bits[mask])
            dests = torch.where(g, torch.full_like(dests, dest), dests)
        qn[mask] = dests
    return qn


# --------------------------------------------------------------------------- benchmark
@dataclass
class Benchmark:
    path: str
    name: str
    state_dim: int
    control_dim: int
    dist_dim: int
    system_lo: torch.Tensor
    system_hi: torch.Tensor
    init_lo: torch.Tensor
    init_hi: torch.Tensor
    noise_lo: torch.Tensor
    noise_hi: torch.Tensor
    branches: list  # [(cond_str, [Poly] * state_dim)]
    ldba: LDBA
    prop_exprs: list
    p: float
    u_lo: float | None = None
    u_hi: float | None = None

    def label(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([cond_eval(x, e) for e in self.prop_exprs], dim=1)

    def _vals(self, x, u, w):
        parts = [x]
        if self.control_dim > 0:
            parts.append(u)
        parts.append(w)
        return torch.cat(parts, dim=-1)

    def step(self, x: torch.Tensor, u, w: torch.Tensor) -> torch.Tensor:
        n = x.shape[-1]
        leading = x.shape[:-1]
        xf = x.reshape(-1, n)
        uf = u.reshape(-1, u.shape[-1]) if u is not None else None
        wf = w.reshape(-1, w.shape[-1])
        vals = self._vals(xf, uf, wf)
        outs = []
        for i in range(self.state_dim):
            out_i = None
            for cond_str, polys in reversed(self.branches):
                v = eval_poly(polys[i], vals)
                out_i = v if out_i is None else torch.where(cond_eval(xf, cond_str), v, out_i)
            outs.append(out_i)
        return torch.stack(outs, dim=-1).reshape(*leading, n)

    def sample_domain(self, n: int, device) -> torch.Tensor:
        lo = self.system_lo.to(device)
        hi = self.system_hi.to(device)
        return lo + torch.rand(n, self.state_dim, device=device) * (hi - lo)

    def sample_init(self, n: int, device) -> torch.Tensor:
        lo = self.init_lo.to(device)
        hi = self.init_hi.to(device)
        return lo + torch.rand(n, self.state_dim, device=device) * (hi - lo)


def load(path: str, system_lo=None, hoa_path: str | None = None, lookup: dict | None = None) -> Benchmark:
    d = json.load(open(path, encoding="utf-8"))
    sds = d["stochastic_dynamical_system"]
    n = int(sds["state_space_dimension"])
    m = int(sds["control_space_dimension"])
    p = int(sds["disturbance_space_dimension"])
    dist = d["disturbance"]
    prm = dist["disturbance_parameters"]

    system_lo_t, system_hi_t = parse_box(sds["system_space"], n)
    if system_lo is not None:
        system_lo_t = torch.full((n,), float(system_lo))
    init_lo_t, init_hi_t = parse_box(sds["initial_space"], n)

    all_vars = [f"S{i + 1}" for i in range(n)] + [f"D{i + 1}" for i in range(p)] + [f"A{i + 1}" for i in range(m)]
    branches = []
    for b in sds["dynamics"]:
        polys = [parse_poly(t, all_vars) for t in b["transforms"]]
        branches.append((b["condition"], polys))

    spec = d["specification"]
    if hoa_path is None:
        hoa_path = spec["hoa_path"]
    if not os.path.isabs(hoa_path):
        hoa_path = os.path.join(os.path.dirname(path), hoa_path)
    ldba = parse_hoa(hoa_path)
    if lookup is None:
        lookup = spec["proposition_lookup"]
    prop_exprs = [lookup[name] for name in ldba.ap_names]

    return Benchmark(
        path=path,
        name=os.path.splitext(os.path.basename(path))[0],
        state_dim=n,
        control_dim=m,
        dist_dim=p,
        system_lo=system_lo_t,
        system_hi=system_hi_t,
        init_lo=init_lo_t,
        init_hi=init_hi_t,
        noise_lo=torch.tensor([float(v) for v in prm["lower_bound"]]),
        noise_hi=torch.tensor([float(v) for v in prm["upper_bound"]]),
        branches=branches,
        ldba=ldba,
        prop_exprs=prop_exprs,
        p=float(d.get("synthesis_config", {}).get("probability_threshold", 0.9999)),
        u_lo=d.get("actions", {}).get("minimum"),
        u_hi=d.get("actions", {}).get("maximum"),
    )
