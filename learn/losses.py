"""LDBSM condition residuals + differentiable training loss (Stage A: Monte-Carlo expectations)."""
import math

import torch
import torch.nn.functional as F

from .benchmark import product_next

M_S = 1.0  # repo hardcodes delta_safe = 1


def _state_set(items, device):
    if len(items) == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    return torch.tensor(sorted(items), dtype=torch.long, device=device)


def forward_product(model, bench, x, q, n_noise):
    """Roll the product one step for N noise samples; return current/next outputs."""
    dev = x.device
    B, n = x.shape
    qoh = F.one_hot(q, bench.ldba.n).float()
    cur = model(x, qoh)

    p = bench.dist_dim
    lo, hi = bench.noise_lo.to(dev), bench.noise_hi.to(dev)
    w = lo + torch.rand(B, n_noise, p, device=dev) * (hi - lo)          # (B,N,p)
    u = cur.get("u")
    uu = u.unsqueeze(1).expand(-1, n_noise, -1) if u is not None else None
    xp = bench.step(x.unsqueeze(1).expand(-1, n_noise, -1), uu, w)       # (B,N,n)
    qn = product_next(q, bench.label(x), bench.ldba)                     # (B,)

    qn_oh = F.one_hot(qn.unsqueeze(1).expand(-1, n_noise).reshape(-1), bench.ldba.n).float()
    nxt = model(xp.reshape(B * n_noise, n), qn_oh)
    return cur, nxt, xp, qn


def residuals(model, bench, x, q, is_init, n_noise=8):
    """Per-condition raw residuals (positive == violated), with their applicability masks.

    Returns (residuals, scalars, raw) where residuals[name] = (mask, residual_tensor).
    """
    cur, nxt, xp, qn = forward_product(model, bench, x, q, n_noise)
    Vs, Vl, I = cur["V_safe"], cur["V_live"], cur["I"]
    Vs_n = nxt["V_safe"].reshape(x.shape[0], n_noise)
    Vl_n = nxt["V_live"].reshape(x.shape[0], n_noise)
    I_n = nxt["I"].reshape(x.shape[0], n_noise)
    dev = x.device

    rej = _state_set(bench.ldba.reject, dev)
    acc = _state_set(bench.ldba.accepting, dev)
    is_rej = torch.isin(q, rej) if rej.numel() else torch.zeros_like(q, dtype=torch.bool)
    is_acc = torch.isin(q, acc) if acc.numel() else torch.zeros_like(q, dtype=torch.bool)
    non_rej = ~is_rej
    in_I = I >= 0
    in_SI = Vs <= 0
    g = non_rej & in_SI & in_I

    eps_s = model.eps_s
    eps_l = model.eps_l
    M_l = model.M_l
    beta = model.beta_s

    out = {
        "inv_init": (is_init, -I),
        "safe_init": (is_init, Vs - model.eta_s),
        "safe_rej": (is_rej & in_I, -Vs),
        "live_nn": (in_I, -Vl),
        "inv_ind": (in_I, (-I_n).max(dim=1).values),
    }
    if bool(g.any()):
        out["safe_dec"] = (g, Vs_n.mean(dim=1) - Vs + eps_s)
        diff = Vs.unsqueeze(1) - Vs_n
        bd = torch.maximum(beta - diff, diff - (beta + M_S)).max(dim=1).values
        out["safe_bd"] = (g, bd)
        out["safe_inv"] = (g, (-I_n).max(dim=1).values)
        out["live_dec"] = (g & (~is_acc), Vl_n.mean(dim=1) - Vl + eps_l)
        out["live_incr"] = (g & is_acc, Vl_n.mean(dim=1) - Vl - M_l)
    else:
        zero = torch.zeros_like(Vs)
        for nm in ["safe_dec", "safe_bd", "safe_inv", "live_dec", "live_incr"]:
            out[nm] = (g, zero)

    raw = {"V_safe": Vs, "V_live": Vl, "I": I}
    scal = model.scalars()
    return out, scal, raw


# condition weights for the training loss (live magnitudes are larger -> down-weighted)
WEIGHTS = {
    "inv_init": 1.0,
    "safe_init": 1.0,
    "safe_rej": 1.0,
    "inv_ind": 1.0,
    "safe_dec": 1.0,
    "safe_bd": 1.0,
    "safe_inv": 1.0,
    "live_nn": 0.0,     # guaranteed by softplus
    "live_dec": 0.2,
    "live_incr": 0.2,
}


def _aggregate(v, agg):
    if agg == "mean":
        return v.mean()
    if agg == "max":
        return v.max()
    if agg == "topk":
        k = max(1, int(v.numel() * 0.1))
        return torch.topk(v, k).values.mean()
    if agg == "mix":
        return 0.5 * v.mean() + 0.5 * v.max()
    raise ValueError(f"unknown aggregation: {agg}")


def loss_from_residuals(res, scal, bench, margin=5e-2, weights=None, agg="mean", margin_map=None):
    weights = weights or WEIGHTS
    total = 0.0
    terms = {}
    for name, (mask, r) in res.items():
        w = weights.get(name, 0.0)
        if w == 0.0 or not bool(mask.any()):
            continue
        m = margin_map.get(name, margin) if margin_map else margin
        term = _aggregate(F.relu(r[mask] + m), agg) * w
        total = total + term
        terms[name] = float(term.detach())
    bound = (M_S ** 2) * math.log(1.0 - bench.p) / 8.0 + 1e-15
    qterm = F.relu(scal["eta_s"] * scal["eps_s"] - bound)
    total = total + qterm
    terms["quant"] = float(qterm)
    return total, terms
