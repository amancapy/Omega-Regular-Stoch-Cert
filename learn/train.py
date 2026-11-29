"""Train + evaluate (+ CEGIS retraining or template comparison) a neural LDBSM certificate."""
import argparse
import copy
import math
import time

import torch
import torch.nn.functional as F

from .benchmark import load
from .losses import forward_product, loss_from_residuals, residuals
from .model import LDBSMNet, PlainNet
from .templates import TEMPLATES


# --------------------------------------------------------------------------- model / batches
def build_model(bench, hidden=64, device="cuda", plain=False):
    cls = PlainNet if plain else LDBSMNet
    kw = dict(hidden=hidden, control_dim=bench.control_dim, u_lo=bench.u_lo, u_hi=bench.u_hi,
              p=bench.p, reject_states=bench.ldba.reject)
    if plain:
        kw.update(x_lo=bench.system_lo, x_hi=bench.system_hi)
    return cls(bench.state_dim, bench.ldba.n, **kw).to(device)


def make_batch(bench, device, B_u=512, B_i=128, buffer=None, walk=None, B_w=256,
               walk_weight="uniform", walk_gamma=0.95):
    x_u = bench.sample_domain(B_u, device)
    q_u = torch.randint(0, bench.ldba.n, (B_u,), device=device)
    x_i = bench.sample_init(B_i, device)
    q_i = torch.full((B_i,), bench.ldba.start, dtype=torch.long, device=device)
    x = torch.cat([x_u, x_i])
    q = torch.cat([q_u, q_i])
    is_init = torch.cat(
        [torch.zeros(B_u, dtype=torch.bool, device=device), torch.ones(B_i, dtype=torch.bool, device=device)]
    )
    if buffer is not None and buffer["x"].numel() > 0:
        B_b = min(int(buffer["x"].shape[0]), B_u)
        idx = torch.randint(0, int(buffer["x"].shape[0]), (B_b,), device=device)
        x = torch.cat([x, buffer["x"][idx]])
        q = torch.cat([q, buffer["q"][idx]])
        is_init = torch.cat([is_init, buffer["is_init"][idx]])
    if walk is not None:
        Xw, Qw, Tw = walk
        B_ww = min(int(Xw.shape[0]), B_w)
        if walk_weight == "uniform":
            idx = torch.randint(0, int(Xw.shape[0]), (B_ww,), device=device)
        else:
            tmax = float(Tw.max().item())
            t = Tw.float()
            if walk_weight == "early":
                wt = torch.pow(walk_gamma, t)
            elif walk_weight == "late":
                wt = torch.pow(walk_gamma, tmax - t)
            elif walk_weight == "ramp_early":
                wt = 1.0 - t / (tmax + 1e-6)
            elif walk_weight == "ramp_late":
                wt = t / (tmax + 1e-6)
            else:
                raise ValueError(walk_weight)
            idx = torch.multinomial(wt / wt.sum(), B_ww, replacement=True)
        x = torch.cat([x, Xw[idx]])
        q = torch.cat([q, Qw[idx]])
        is_init = torch.cat([is_init, torch.zeros(B_ww, dtype=torch.bool, device=device)])
    return x, q, is_init


# --------------------------------------------------------------------------- train
def train_steps(model, bench, steps, lr=1e-3, n_noise=8, device="cuda", log_every=300,
                B_u=512, B_i=128, buffer=None, walk=None, verbose=True,
                walk_weight="uniform", walk_gamma=0.95, agg="mean", margin=5e-2, reg=1e-2,
                margin_map=None, lip_target=None, lip_target_live=None, lip_w=0.1):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    t0 = time.time()
    for step in range(steps):
        x, q, is_init = make_batch(bench, device, B_u, B_i, buffer, walk, walk_weight=walk_weight,
                                   walk_gamma=walk_gamma)
        res, scal, _ = residuals(model, bench, x, q, is_init, n_noise)
        loss, terms = loss_from_residuals(res, scal, bench, margin=margin, agg=agg, margin_map=margin_map)
        # keep V_safe close to its affine skip (prevents a flat valley near the init that kills drift)
        if getattr(model, "head_safe", None) is not None:
            reg_term = reg * (model.head_safe.weight.pow(2).sum() + model.head_safe.bias.pow(2).sum())
            loss = loss + reg_term
            terms["reg"] = float(reg_term.detach())
        if lip_target is not None and getattr(model, "head_safe", None) is not None:
            W1, W2 = model.trunk[0].weight, model.trunk[2].weight
            Ltrunk = W1.abs().sum(0).max() * W2.abs().sum(0).max()
            Ls = Ltrunk * model.head_safe.weight.abs().sum() + model.V_safe_slope.abs().max()
            Ll = Ltrunk * model.head_live.weight.abs().sum()
            t_live = lip_target_live if lip_target_live is not None else lip_target
            lip = lip_w * ((torch.relu(Ls - lip_target) ** 2) + (torch.relu(Ll - t_live) ** 2))
            loss = loss + lip
            terms["lip"] = float(lip.detach())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if verbose and (step % log_every == 0 or step == steps - 1):
            parts = " ".join(f"{k}={v:.3f}" for k, v in sorted(terms.items()))
            print(
                f"  step {step:5d} loss {float(loss):.4f} | {parts}",
                flush=True,
            )
    return time.time() - t0


def train(bench, steps=5000, lr=1e-3, hidden=64, n_noise=8, device="cuda", verbose=True, walk=None,
          walk_weight="uniform", walk_gamma=0.95, agg="mean", margin=5e-2, reg=1e-2, plain=False):
    model = build_model(bench, hidden, device, plain=plain)
    dt = train_steps(model, bench, steps, lr, n_noise, device, verbose=verbose, walk=walk,
                     walk_weight=walk_weight, walk_gamma=walk_gamma, agg=agg, margin=margin, reg=reg)
    return model, dt


# --------------------------------------------------------------------------- eval
def make_test_set(bench, device, n_u=20000, n_i=5000, seed=1234):
    if seed is not None:
        torch.manual_seed(seed)
    x_u = bench.sample_domain(n_u, device)
    q_u = torch.randint(0, bench.ldba.n, (n_u,), device=device)
    x_i = bench.sample_init(n_i, device)
    q_i = torch.full((n_i,), bench.ldba.start, dtype=torch.long, device=device)
    x = torch.cat([x_u, x_i])
    q = torch.cat([q_u, q_i])
    is_init = torch.cat([torch.zeros(n_u, dtype=torch.bool, device=device),
                         torch.ones(n_i, dtype=torch.bool, device=device)])
    return x, q, is_init


@torch.no_grad()
def eval_stats(model, bench, x, q, is_init, n_noise=128, tol=0.0):
    res, scal, raw = residuals(model, bench, x, q, is_init, n_noise)
    stats = {}
    for name, (mask, r) in res.items():
        if not bool(mask.any()):
            stats[name] = dict(n=0, rate=float("nan"), maxv=0.0, meanv=0.0)
            continue
        rr = r[mask]
        viol = rr > tol
        stats[name] = dict(
            n=int(mask.sum()),
            rate=float(viol.float().mean()),
            maxv=float(rr.max()),
            meanv=float(F.relu(rr).mean()),
        )
    coverage = {
        "I>=0": float((raw["I"] >= 0).float().mean()),
        "V_safe<=0": float((raw["V_safe"] <= 0).float().mean()),
    }
    return stats, coverage


def evaluate(model, bench, device="cuda", n_noise=128):
    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    x, q, is_init = make_test_set(bench, device)
    stats, cov = eval_stats(model, bench, x, q, is_init, n_noise)
    if hasattr(model, "train") and was_training:
        model.train()
    return stats, cov


def print_table(title, stats):
    print(f"\n--- {title} ---")
    print(f"  {'condition':10s} {'applicable':>10s} {'viol rate':>9s} {'max viol':>10s} {'mean viol':>10s}")
    for name, s in stats.items():
        print(f"  {name:10s} {s['n']:10d} {s['rate']:9.4f} {s['maxv']:10.4f} {s['meanv']:10.4f}")


# --------------------------------------------------------------------------- post-hoc constants
@torch.no_grad()
def extract_constants(model, bench, device="cuda", n_noise=256, n_u=5000, n_i=1000, seed=99):
    """Closed-form, SMT-free extraction of (eta, eps, beta, M) from a trained certificate.

    eta = max_{x in Init} V_safe(x, q0)                     (tightest upper bound at init)
    eps = min over SI points of (V_safe(x) - E_w[V_safe(x')])  (largest drift all points satisfy)
    beta, M = min / range of (V_safe(x) - V_safe(x')) over SI points and noise draws
    p_implied = 1 - exp(8*eta*eps/M^2)                       (Theorem 1)
    """
    if hasattr(model, "eval"):
        model.eval()
    torch.manual_seed(seed)  # reproducible noise draws
    x, q, is_init = make_test_set(bench, device, n_u=n_u, n_i=n_i, seed=seed)
    cur, nxt, xp, qn = forward_product(model, bench, x, q, n_noise)
    Vs, I = cur["V_safe"], cur["I"]
    B = x.shape[0]
    Vs_n = nxt["V_safe"].reshape(B, n_noise)

    rej = torch.tensor(sorted(bench.ldba.reject), dtype=torch.long, device=device)
    is_rej = torch.isin(q, rej) if rej.numel() else torch.zeros_like(q, dtype=torch.bool)
    in_SI = (Vs <= 0) & (I >= 0) & (~is_rej)

    eta = float(Vs[is_init].max())
    drift = (Vs - Vs_n.mean(dim=1))[in_SI]
    eps = float(drift.min()) if drift.numel() else float("nan")
    diff = (Vs.unsqueeze(1) - Vs_n)[in_SI]
    beta = float(diff.min()) if diff.numel() else float("nan")
    M_bd = float(diff.max() - diff.min()) if diff.numel() else float("nan")
    p_impl = 1.0 - math.exp(8.0 * eta * eps / (M_bd ** 2)) if (eta <= 0 and eps > 0 and M_bd > 0) else float("nan")
    return {"eta": eta, "eps": eps, "beta": beta, "M": M_bd, "p_implied": p_impl}

# --------------------------------------------------------------------------- CEGIS
@torch.no_grad()
def collect_counterexamples(model, bench, device="cuda", n_keep=2048, n_noise=128, tol=1e-3):
    """Return the hardest (x,q) points and the number of genuinely violated ones."""
    if hasattr(model, "eval"):
        model.eval()
    x, q, is_init = make_test_set(bench, device, n_u=30000, n_i=5000, seed=None)
    res, _, _ = residuals(model, bench, x, q, is_init, n_noise)
    score = torch.zeros(x.shape[0], device=device)
    for name, (mask, r) in res.items():
        score = torch.maximum(score, torch.where(mask, r, torch.zeros_like(r)))
    n_viol = int((score > tol).sum())
    idx = torch.topk(score, min(n_keep, x.shape[0])).indices
    if hasattr(model, "train"):
        model.train()
    buf = {"x": x[idx].detach(), "q": q[idx].detach(), "is_init": is_init[idx].detach()}
    return buf, n_viol


def cegis(bench, rounds=4, steps=2000, lr=1e-3, hidden=64, n_noise=8, device="cuda",
          target=1e-3, tol=1e-3):
    model = build_model(bench, hidden, device)
    buffer = None
    best_worst, best_state = float("inf"), None
    for r in range(rounds):
        print(f"\n=== CEGIS round {r + 1}/{rounds} (buffer={0 if buffer is None else int(buffer['x'].numel())}) ===")
        dt = train_steps(model, bench, steps, lr, n_noise, device, buffer=buffer, verbose=False)
        stats, cov = evaluate(model, bench, device)
        worst = max((s["rate"] for s in stats.values() if s["n"] > 0), default=0.0)
        if worst < best_worst:
            best_worst, best_state = worst, copy.deepcopy(model.state_dict())
        print(f"  round {r + 1}: trained {dt:.1f}s, worst viol rate {worst:.4f}")
        if worst < target:
            print("  converged (worst condition violation below target)")
            break
        buffer, n_viol = collect_counterexamples(model, bench, device)
        print(f"  collected {n_viol} genuine violators (> {tol}), buffer size {int(buffer['x'].numel())}")
        if n_viol == 0:
            print("  no genuine violators above tolerance; stopping")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


# --------------------------------------------------------------------------- compare
def compare(bench, model, device="cuda"):
    tpl = TEMPLATES.get(bench.name)
    if tpl is None:
        print(f"(no known template certificate for {bench.name})")
        return
    x, q, is_init = make_test_set(bench, device)
    if hasattr(model, "eval"):
        model.eval()
    learned, _ = eval_stats(model, bench, x, q, is_init)
    templ, _ = eval_stats(tpl, bench, x, q, is_init)
    if hasattr(model, "train"):
        model.train()
    print(f"\n=== learned vs template ({bench.name}) ===")
    print(f"  {'condition':10s} {'learned rate':>13s} {'template rate':>14s} {'learned maxv':>13s} {'template maxv':>14s}")
    for name in learned:
        l, t = learned[name], templ[name]
        print(f"  {name:10s} {l['rate']:13.4f} {t['rate']:14.4f} {l['maxv']:13.4f} {t['maxv']:14.4f}")


# --------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--n-noise", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cegis-rounds", type=int, default=0)
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--walks", type=int, default=0, help="number of product walks mixed into training")
    ap.add_argument("--walk-weight", default="uniform", choices=["uniform", "early", "late", "ramp_early", "ramp_late"])
    ap.add_argument("--walk-gamma", type=float, default=0.95)
    ap.add_argument("--agg", default="mean", choices=["mean", "max", "topk"])
    ap.add_argument("--plain", action="store_true", help="prior-free shallow FF (no affine skip / no L2)")
    ap.add_argument("--save", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    bench = load(args.bench)
    print(f"benchmark {bench.name}: |Q|={bench.ldba.n} F={sorted(bench.ldba.accepting)} "
          f"Qrej={sorted(bench.ldba.reject)} p={bench.p}")

    walk = None
    if args.walks > 0:
        from .walks import walk_buffer
        walk = walk_buffer(bench, n_walks=args.walks, T=200, device=args.device)
        print(f"walk buffer: {int(walk[0].shape[0])} reachable product states")

    if args.cegis_rounds > 0:
        model = cegis(bench, rounds=args.cegis_rounds, lr=args.lr, hidden=args.hidden,
                      n_noise=args.n_noise, device=args.device)
        stats, cov = evaluate(model, bench, device=args.device)
    else:
        model, dt = train(bench, args.steps, args.lr, args.hidden, args.n_noise, args.device, walk=walk,
                          walk_weight=args.walk_weight, walk_gamma=args.walk_gamma, agg=args.agg,
                          plain=args.plain)
        print(f"\ntrained in {dt:.1f}s")
        stats, cov = evaluate(model, bench, device=args.device)

    print("\n--- coverage ---")
    for k, v in cov.items():
        print(f"  {k:10s} = {v:.3f}")
    print_table("per-condition violation (held-out test set)", stats)

    if args.compare:
        compare(bench, model, args.device)

    from .walks import walk_validation
    print("\n--- validation on actual product walks ---")
    wv = walk_validation(model, bench, device=args.device)
    print("  " + "  ".join(f"{k}={v:.4f}" for k, v in wv.items()))

    if args.save:
        torch.save({"state_dict": model.state_dict(), "bench": args.bench, "hidden": args.hidden}, args.save)
        print(f"\nsaved -> {args.save}")


if __name__ == "__main__":
    main()
