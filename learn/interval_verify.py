"""Sound-ish interval (IBP) verifier for 1-D LDBSM certificates, and interval-CEGIS.

For each grid cell [a,b] x {q} the verifier propagates intervals through the trunk/heads to bound
V_safe, V_live, I, and bound the one-step expectation by partitioning the noise support.
This is conservative (sound) rather than a point falsifier.
"""
import copy
import re

import torch
import torch.nn.functional as F

from .benchmark import product_next
from .templates import PolyCert
from .train import build_model, train_steps


def _lin(W, b, lo, hi):
    pos = W >= 0
    return (b + (W * torch.where(pos, lo, hi)).sum(-1),
            b + (W * torch.where(pos, hi, lo)).sum(-1))


def _ibp_net(model, lo, hi, q):
    n_q = model.n_q
    dev = model.head_safe.weight.device
    qv = torch.zeros(n_q, device=dev)
    qv[q] = 1.0
    in_lo = torch.cat([torch.tensor([lo], device=dev), qv])
    in_hi = torch.cat([torch.tensor([hi], device=dev), qv])
    h_lo, h_hi = _lin(model.trunk[0].weight, model.trunk[0].bias, in_lo, in_hi)
    h_lo, h_hi = h_lo.clamp(min=0), h_hi.clamp(min=0)
    h_lo, h_hi = _lin(model.trunk[2].weight, model.trunk[2].bias, h_lo, h_hi)
    h_lo, h_hi = h_lo.clamp(min=0), h_hi.clamp(min=0)
    hs_lo, hs_hi = _lin(model.head_safe.weight, model.head_safe.bias, h_lo, h_hi)
    hl_lo, hl_hi = _lin(model.head_live.weight, model.head_live.bias, h_lo, h_hi)
    hi_lo, hi_hi = _lin(model.head_inv.weight, model.head_inv.bias, h_lo, h_hi)
    s = float(model.V_safe_slope[q, 0])
    bx = float(model.V_safe_bias[q])
    sx_lo, sx_hi = (s * lo, s * hi) if s >= 0 else (s * hi, s * lo)
    return (sx_lo + bx + float(hs_lo[0]), sx_hi + bx + float(hs_hi[0]),
            float(F.softplus(hl_lo[0])), float(F.softplus(hl_hi[0])),
            float(hi_lo[0]), float(hi_hi[0]))


def _poly_bounds(cert, lo, hi, q):
    x = torch.tensor([[lo], [hi]])
    qoh = F.one_hot(torch.tensor([q, q]), cert.n_q).float()
    out = cert(x, qoh)
    return (float(out["V_safe"].min()), float(out["V_safe"].max()),
            float(out["V_live"].min()), float(out["V_live"].max()),
            float(out["I"].min()), float(out["I"].max()))


def model_bounds(model, lo, hi, q):
    if isinstance(model, PolyCert):
        return _poly_bounds(model, lo, hi, q)
    return _ibp_net(model, lo, hi, q)


def _thresholds(bench):
    ts = set()
    for e in bench.prop_exprs:
        m = re.search(r"(-?\d+\.?\d*)\s*$", e)
        if m:
            ts.add(float(m.group(1)))
    return ts


def verify_intervals(model, bench, n_sub=100, n_w=16):
    """Return {condition: [(a,b,q), ...]} of cells where the sound check fails."""
    assert bench.state_dim == 1
    lo, hi = float(bench.system_lo[0]), float(bench.system_hi[0])
    w_lo, w_hi = float(bench.noise_lo[0]), float(bench.noise_hi[0])
    eps, eps_l, M_l = float(model.eps_s.item()), float(model.eps_l.item()), float(model.M_l.item())
    eta, beta = float(model.eta_s.item()), float(model.beta_s.item())
    M_S = 1.0
    bps = sorted(set([lo, hi] + [t for t in _thresholds(bench) if lo < t < hi]))
    fails = {}
    for q in range(bench.ldba.n):
        for i in range(len(bps) - 1):
            edges = torch.linspace(bps[i], bps[i + 1], n_sub + 1).tolist()
            for j in range(n_sub):
                a, b = edges[j], edges[j + 1]
                mid = (a + b) / 2
                bits = bench.label(torch.tensor([[mid]]))
                qn = int(product_next(torch.tensor([q]), bits, bench.ldba)[0])
                Vs_lo, Vs_hi, Vl_lo, Vl_hi, I_lo, I_hi = model_bounds(model, a, b, q)
                xp_lo, xp_hi = a + w_lo, b + w_hi
                _, _, _, _, In_lo, _ = model_bounds(model, xp_lo, xp_hi, qn)
                in_init = a >= float(bench.init_lo[0]) and b <= float(bench.init_hi[0])
                if in_init and q == bench.ldba.start:
                    if Vs_hi > eta:
                        fails.setdefault("safe_init", []).append((a, b, q))
                    if I_lo < 0:
                        fails.setdefault("inv_init", []).append((a, b, q))
                if q in bench.ldba.reject:
                    if Vs_lo < 0:
                        fails.setdefault("safe_rej", []).append((a, b, q))
                if I_lo >= 0 and Vl_lo < 0:
                    fails.setdefault("live_nn", []).append((a, b, q))
                if In_lo < 0:
                    fails.setdefault("safe_inv", []).append((a, b, q))
                non_rej = q not in bench.ldba.reject
                gate = non_rej and (Vs_hi <= 0 or (Vs_lo <= 0 <= Vs_hi))
                if not gate:
                    continue
                # V_safe bounds over the whole x' range and per noise cell
                _, Vs_xp_hi = model_bounds(model, xp_lo, xp_hi, qn)[:2]
                Vs_xp_lo, _ = model_bounds(model, xp_lo, xp_hi, qn)[:2]
                E_s = 0.0
                E_l = 0.0
                for k in range(n_w):
                    wa = w_lo + (w_hi - w_lo) * k / n_w
                    wb = w_lo + (w_hi - w_lo) * (k + 1) / n_w
                    _, vs_hi_k, _, vl_hi_k, _, _ = model_bounds(model, a + wa, b + wb, qn)
                    E_s += vs_hi_k / n_w
                    E_l += vl_hi_k / n_w
                if E_s > Vs_lo - eps:
                    fails.setdefault("safe_dec", []).append((a, b, q))
                if Vs_lo - Vs_xp_hi < beta or Vs_hi - Vs_xp_lo > beta + M_S:
                    fails.setdefault("safe_bd", []).append((a, b, q))
                if q in bench.ldba.accepting:
                    if E_l > Vl_lo + M_l:
                        fails.setdefault("live_incr", []).append((a, b, q))
                else:
                    if E_l > Vl_lo - eps_l:
                        fails.setdefault("live_dec", []).append((a, b, q))
    return fails


def interval_cegis(bench, rounds=4, steps=1500, n_sub=60, device="cuda", lr=1e-3, hidden=64):
    model = build_model(bench, hidden, device)
    buffer = None
    best_n, best_state = float("inf"), None
    for r in range(rounds):
        train_steps(model, bench, steps, lr, device=device, buffer=buffer, verbose=False)
        fails = verify_intervals(model, bench, n_sub=n_sub)
        n = sum(len(v) for v in fails.values())
        print(f"  round {r + 1}: {n} failing cells " +
              " ".join(f"{k}={len(v)}" for k, v in fails.items()), flush=True)
        if n < best_n:
            best_n, best_state = n, copy.deepcopy(model.state_dict())
        if n == 0:
            print("  verified: no failing cells")
            break
        pts = []
        for cond, cells in fails.items():
            for (a, b, q) in cells:
                pts.append((a, b, q))
        if len(pts) > 256:
            idx = torch.randperm(len(pts))[:256].tolist()
            pts = [pts[i] for i in idx]
        xs = torch.tensor([[ (a + b) / 2 ] for a, b, q in pts], device=device)
        qs = torch.tensor([q for a, b, q in pts], dtype=torch.long, device=device)
        init_lo, init_hi = bench.init_lo.to(device), bench.init_hi.to(device)
        is_init = ((xs >= init_lo) & (xs <= init_hi)).all(-1) & (qs == bench.ldba.start)
        buffer = {"x": xs, "q": qs, "is_init": is_init}
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  best = {best_n} failing cells")
    return model
