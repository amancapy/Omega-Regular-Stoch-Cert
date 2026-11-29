"""logRASM-style CEGIS for LDBSM, with a *batched* interval verifier.

Key ideas borrowed from logRASM:
- the learner is trained with the verifier's own margin `tau*K` on the expectation conditions,
  so a zero loss implies the discrete verifier conditions at grid resolution `tau`;
- `K` is the composite 1-norm Lipschitz constant of the certificate;
- the verifier uses sound interval bounds (batched IBP) plus a noise partition for the expectation,
  and refines failing cells before declaring a hard violation.
"""
import copy

import torch
import torch.nn.functional as F

from .benchmark import product_next
from .interval_verify import _thresholds
from .train import build_model, train_steps


def lip_const(model):
    W1, W2 = model.trunk[0].weight.detach(), model.trunk[2].weight.detach()
    Ltrunk = float(W1.abs().sum(dim=0).max()) * float(W2.abs().sum(dim=0).max())
    Ls = Ltrunk * float(model.head_safe.weight.detach().abs().sum()) + float(model.V_safe_slope.detach().abs().max())
    Ll = Ltrunk * float(model.head_live.weight.detach().abs().sum())
    return max(Ls, Ll, 1e-6)


def _lin_batch(W, b, lo, hi):
    Wp, Wn = W.clamp(min=0), W.clamp(max=0)
    return lo @ Wp.T + hi @ Wn.T + b, hi @ Wp.T + lo @ Wn.T + b


def ibp_batch(model, lo, hi, q, n_q):
    B, dev = lo.shape[0], lo.device
    qv = torch.zeros(B, n_q, device=dev)
    qv[:, q] = 1.0
    in_lo = torch.cat([lo.unsqueeze(-1), qv], -1)
    in_hi = torch.cat([hi.unsqueeze(-1), qv], -1)
    h_lo, h_hi = _lin_batch(model.trunk[0].weight, model.trunk[0].bias, in_lo, in_hi)
    h_lo, h_hi = h_lo.clamp(min=0), h_hi.clamp(min=0)
    h_lo, h_hi = _lin_batch(model.trunk[2].weight, model.trunk[2].bias, h_lo, h_hi)
    h_lo, h_hi = h_lo.clamp(min=0), h_hi.clamp(min=0)
    hs_lo, hs_hi = _lin_batch(model.head_safe.weight, model.head_safe.bias, h_lo, h_hi)
    hl_lo, hl_hi = _lin_batch(model.head_live.weight, model.head_live.bias, h_lo, h_hi)
    hi_lo, hi_hi = _lin_batch(model.head_inv.weight, model.head_inv.bias, h_lo, h_hi)
    s = model.V_safe_slope[q, 0].detach()
    bx = model.V_safe_bias[q]
    sx_lo, sx_hi = (s * lo, s * hi) if float(s) >= 0 else (s * hi, s * lo)
    return (sx_lo + bx + hs_lo.squeeze(-1), sx_hi + bx + hs_hi.squeeze(-1),
            F.softplus(hl_lo.squeeze(-1)), F.softplus(hl_hi.squeeze(-1)),
            hi_lo.squeeze(-1), hi_hi.squeeze(-1))


def check_masks(model, bench, a, b, q, qn, n_w, margin):
    """Boolean masks (per base cell) for each condition, with sound bounds."""
    dev = a.device
    n_q = bench.ldba.n
    w_lo, w_hi = float(bench.noise_lo[0]), float(bench.noise_hi[0])
    eps, eps_l = float(model.eps_s.item()), float(model.eps_l.item())
    M_l, eta, beta = float(model.M_l.item()), float(model.eta_s.item()), float(model.beta_s.item())
    M_S = 1.0
    Vs_lo, Vs_hi, Vl_lo, Vl_hi, I_lo, _ = ibp_batch(model, a, b, q, n_q)
    xp_lo, xp_hi = a + w_lo, b + w_hi
    Vsn_lo, Vsn_hi, _, _, In_lo, _ = ibp_batch(model, xp_lo, xp_hi, qn, n_q)
    E_s = torch.zeros_like(a)
    E_l = torch.zeros_like(a)
    for k in range(n_w):
        wa = w_lo + (w_hi - w_lo) * k / n_w
        wb = w_lo + (w_hi - w_lo) * (k + 1) / n_w
        _, vs_hi_k, _, vl_hi_k, _, _ = ibp_batch(model, a + wa, b + wb, qn, n_q)
        E_s += vs_hi_k / n_w
        E_l += vl_hi_k / n_w
    in_init = (a >= float(bench.init_lo[0])) & (b <= float(bench.init_hi[0]))
    is_rej = q in bench.ldba.reject
    is_acc = q in bench.ldba.accepting
    gate = (not is_rej) & ((Vs_hi <= 0) | ((Vs_lo <= 0) & (Vs_hi >= 0)))
    return {
        "init": (q == bench.ldba.start) & in_init & ((Vs_hi > eta) | (I_lo < 0)),
        "safe_rej": is_rej & (Vs_lo < 0),
        "live_nn": (I_lo >= 0) & (Vl_lo < 0),
        "safe_inv": In_lo < 0,
        "safe_dec": gate & (E_s > Vs_lo - eps - margin),
        "safe_bd": gate & ((Vs_lo - Vsn_hi < beta) | (Vs_hi - Vsn_lo > beta + M_S)),
        "live_incr": gate & is_acc & (E_l > Vl_lo + M_l + margin),
        "live_dec": gate & (not is_acc) & (E_l > Vl_lo - eps_l - margin),
    }


def _refine(model, bench, a, b, q, qn, n_w, tau_min, out):
    if a.numel() == 0:
        return
    masks = check_masks(model, bench, a, b, q, qn, n_w, 0.0)
    any_fail = torch.zeros_like(a, dtype=torch.bool)
    for m in masks.values():
        any_fail |= m
    if not bool(any_fail.any()):
        return
    if float((b - a).max()) / 2 <= tau_min:
        for name, m in masks.items():
            if bool(m.any()):
                out.setdefault(name, []).append((a[m], b[m], q))
        return
    idx = any_fail
    a_f, b_f = a[idx], b[idx]
    mid = (a_f + b_f) / 2
    _refine(model, bench, a_f, mid, q, qn, n_w, tau_min, out)
    _refine(model, bench, mid, b_f, q, qn, n_w, tau_min, out)


@torch.no_grad()
def verify_refine(model, bench, tau=0.02, tau_min=1e-3, n_w=32):
    lo, hi = float(bench.system_lo[0]), float(bench.system_hi[0])
    bps = sorted(set([lo, hi] + [t for t in _thresholds(bench) if lo < t < hi]))
    out = {}
    for q in range(bench.ldba.n):
        for i in range(len(bps) - 1):
            a0, b0 = bps[i], bps[i + 1]
            n = max(1, int(round((b0 - a0) / (2 * tau))))
            edges = torch.linspace(a0, b0, n + 1, device="cuda").tolist()
            a = torch.tensor(edges[:-1], device="cuda")
            b = torch.tensor(edges[1:], device="cuda")
            bits = bench.label(torch.tensor([[(a0 + b0) / 2]], device="cuda"))
            qn = int(product_next(torch.tensor([q], device="cuda"), bits, bench.ldba)[0])
            _refine(model, bench, a, b, q, qn, n_w, tau_min, out)
    return out


def lograsm_cegis(bench, rounds=5, steps=2000, tau=0.02, tau_min=1e-3, n_w=32,
                  device="cuda", lr=1e-3, hidden=64, lip_target=2.0, lip_w=0.2,
                  margin_mult=1.0, buffer_cap=256, lip_target_live=None):
    model = build_model(bench, hidden, device)
    buffer = None
    best_n, best_state = float("inf"), None
    for r in range(rounds):
        K = lip_const(model)
        margin = margin_mult * tau * K
        train_steps(model, bench, steps, lr, device=device, buffer=buffer, verbose=False,
                    margin_map={"safe_dec": margin, "live_dec": margin, "live_incr": margin},
                    lip_target=lip_target, lip_target_live=lip_target_live, lip_w=lip_w)
        fails = verify_refine(model, bench, tau, tau_min, n_w)
        counts = {k: sum(int(c[0].numel()) for c in v) for k, v in (fails or {}).items()}
        n = sum(counts.values())
        print(f"  round {r + 1}: K={K:.3f} margin={margin:.3f} hard={n} " +
              " ".join(f"{k}={c}" for k, c in counts.items()), flush=True)
        if n < best_n:
            best_n, best_state = n, copy.deepcopy(model.state_dict())
        if n == 0:
            print("  verified: no hard violations")
            break
        pts = []
        for name, chunks in fails.items():
            for a, b, q in chunks:
                pts.extend([((float(a[i]) + float(b[i])) / 2, q) for i in range(min(8, a.numel()))])
        if len(pts) > buffer_cap:
            idx = torch.randperm(len(pts))[:buffer_cap].tolist()
            pts = [pts[i] for i in idx]
        xs = torch.tensor([[p[0]] for p in pts], device=device)
        qs = torch.tensor([p[1] for p in pts], dtype=torch.long, device=device)
        init_lo, init_hi = bench.init_lo.to(device), bench.init_hi.to(device)
        is_init = ((xs >= init_lo) & (xs <= init_hi)).all(-1) & (qs == bench.ldba.start)
        buffer = {"x": xs, "q": qs, "is_init": is_init}
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  best = {best_n} hard violations")
    return model
