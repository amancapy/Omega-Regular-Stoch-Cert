"""Product-walk sampling: trajectories (x_t, q_t) in the system x LDBA product.

Used as an additional data source for training (reachable-state coverage), with the per-point
step index kept so callers can weight early vs late steps, and for validation on actual runs.
"""
import torch
import torch.nn.functional as F

from .benchmark import product_next


@torch.no_grad()
def product_walk(bench, model=None, n_walks=128, T=200, device="cuda"):
    """Roll out n_walks product trajectories of length T.

    Returns (X, Q, steps) each of shape (T*n_walks,), ordered [x_0 of all walks, x_1, ...].
    """
    x = bench.sample_init(n_walks, device)
    q = torch.full((n_walks,), bench.ldba.start, dtype=torch.long, device=device)
    xs, qs, ts = [], [], []
    for t in range(T):
        xs.append(x)
        qs.append(q)
        ts.append(torch.full((n_walks,), t, dtype=torch.long, device=device))
        qoh = F.one_hot(q, bench.ldba.n).float()
        u = None
        if model is not None and getattr(model, "control_dim", 0) > 0:
            u = model(x, qoh)["u"]
        lo, hi = bench.noise_lo.to(device), bench.noise_hi.to(device)
        w = lo + torch.rand(n_walks, bench.dist_dim, device=device) * (hi - lo)
        x = bench.step(x, u, w)
        q = product_next(q, bench.label(xs[-1]), bench.ldba)
    return torch.cat(xs).detach(), torch.cat(qs).detach(), torch.cat(ts).detach()


def walk_buffer(bench, model=None, n_walks=128, T=200, device="cuda", keep=8192):
    X, Q, Tt = product_walk(bench, model, n_walks, T, device)
    if X.shape[0] > keep:
        idx = torch.randperm(X.shape[0], device=device)[:keep]
        X, Q, Tt = X[idx], Q[idx], Tt[idx]
    return X.detach(), Q.detach(), Tt.detach()


@torch.no_grad()
def walk_validation(model, bench, n_walks=128, T=200, n_noise=32, device="cuda"):
    """Empirical check on actual runs: spec-hit proxies + per-state condition residuals."""
    from .losses import residuals

    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    acc = torch.tensor(sorted(bench.ldba.accepting), dtype=torch.long, device=device)
    x = bench.sample_init(n_walks, device)
    q = torch.full((n_walks,), bench.ldba.start, dtype=torch.long, device=device)
    hit = torch.zeros(n_walks, dtype=torch.bool, device=device)
    hit_late = torch.zeros(n_walks, dtype=torch.bool, device=device)
    X, Q = [], []
    for t in range(T):
        X.append(x)
        Q.append(q)
        in_f = torch.isin(q, acc) if acc.numel() else torch.zeros_like(hit)
        hit |= in_f
        if t >= T // 2:
            hit_late |= in_f
        qoh = F.one_hot(q, bench.ldba.n).float()
        u = model(x, qoh)["u"] if getattr(model, "control_dim", 0) > 0 else None
        lo, hi = bench.noise_lo.to(device), bench.noise_hi.to(device)
        w = lo + torch.rand(n_walks, bench.dist_dim, device=device) * (hi - lo)
        x = bench.step(x, u, w)
        q = product_next(q, bench.label(X[-1]), bench.ldba)

    X = torch.cat(X)
    Q = torch.cat(Q)
    is_init = torch.zeros(X.shape[0], dtype=torch.bool, device=device)
    is_init[:n_walks] = True
    res, _, _ = residuals(model, bench, X, Q, is_init, n_noise)
    score = torch.zeros(X.shape[0], device=device)
    for _, (mask, r) in res.items():
        score = torch.maximum(score, torch.where(mask, r, torch.zeros_like(r)))
    if hasattr(model, "train") and was_training:
        model.train()
    return {
        "hit_F": float(hit.float().mean()),
        "hit_F_late": float(hit_late.float().mean()),
        "state_viol_frac": float((score > 0).float().mean()),
        "state_viol_max": float(score.max()),
    }
