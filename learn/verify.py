"""Dense-grid falsification of certificate conditions (and a note on soundness).

This is a *falsifier*: it evaluates every condition on a deterministic grid and reports the cells
that violate it. Finding a counterexample is a proof of invalidity; finding none is only evidence
(a sound verifier needs interval/Lipschitz bounds, see the docstring in verify.md).
"""
import argparse

import torch

from .benchmark import load
from .losses import residuals
from .train import build_model


@torch.no_grad()
def grid_check(model, bench, n_grid=200_000, n_noise=128, device="cuda"):
    if hasattr(model, "eval"):
        model.eval()
    lo, hi = bench.system_lo.to(device), bench.system_hi.to(device)
    n = bench.state_dim
    if n == 1:
        x = torch.linspace(float(lo[0]), float(hi[0]), n_grid, device=device).unsqueeze(-1)
    else:
        x = lo + torch.rand(n_grid, n, device=device) * (hi - lo)
    init_lo, init_hi = bench.init_lo.to(device), bench.init_hi.to(device)
    is_init = ((x >= init_lo) & (x <= init_hi)).all(-1)

    out = {}
    chunk = 8000
    for start in range(0, x.shape[0], chunk):
        xc = x[start:start + chunk]
        ic = is_init[start:start + chunk]
        for qv in range(bench.ldba.n):
            q = torch.full((xc.shape[0],), qv, dtype=torch.long, device=device)
            res, _, _ = residuals(model, bench, xc, q, ic, n_noise)
            for name, (mask, r) in res.items():
                if not bool(mask.any()):
                    continue
                viol = (r > 0) & mask
                if not bool(viol.any()):
                    continue
                idx = torch.nonzero(viol, as_tuple=False).squeeze(-1)
                prev = out.get(name, [])
                # merge with existing entry for this q
                hit = next((e for e in prev if e["q"] == qv), None)
                if hit is None:
                    hit = {"q": qv, "n": 0, "max": -1e9, "x": []}
                    prev.append(hit)
                hit["n"] += int(idx.numel())
                hit["max"] = max(hit["max"], float(r[idx].max()))
                if len(hit["x"]) < 5:
                    hit["x"].extend(xc[idx][:5 - len(hit["x"])].tolist())
                out[name] = prev
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--grid", type=int, default=200_000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cegis", type=int, default=0, help="verifier-in-the-loop CEGIS rounds")
    args = ap.parse_args()

    torch.manual_seed(0)
    bench = load(args.bench)
    if args.cegis > 0:
        model = verify_cegis(bench, rounds=args.cegis, steps=max(1000, args.steps // 2), device=args.device)
    else:
        from .train import train
        model = build_model(bench, device=args.device)
        model, _ = train(bench, steps=args.steps, device=args.device, verbose=False)
    print(f"benchmark {bench.name}: grid {args.grid} points, |Q|={bench.ldba.n}")
    bad = grid_check(model, bench, args.grid, device=args.device)
    if not bad:
        print("no counterexamples found on the grid (not a proof)")
        return
    total = 0
    for name, entries in bad.items():
        n = sum(e["n"] for e in entries)
        mx = max(e["max"] for e in entries)
        total += n
        print(f"  {name:10s} counterexamples={n:6d}  max={mx:+.4f}  e.g. " +
              "; ".join(f"q={e['q']} x={['%.2f' % (v[0] if isinstance(v, list) else v) for v in e['x']]}" for e in entries[:2]))
    print(f"\ntotal counterexample cells: {total} of {args.grid * bench.ldba.n}")




@torch.no_grad()
def collect_violations(model, bench, n_grid=50_000, n_noise=128, device="cuda"):
    """Return all (x, q) cells on the grid where any condition residual is positive."""
    if hasattr(model, "eval"):
        model.eval()
    lo, hi = bench.system_lo.to(device), bench.system_hi.to(device)
    n = bench.state_dim
    if n == 1:
        x = torch.linspace(float(lo[0]), float(hi[0]), n_grid, device=device).unsqueeze(-1)
    else:
        x = lo + torch.rand(n_grid, n, device=device) * (hi - lo)
    init_lo, init_hi = bench.init_lo.to(device), bench.init_hi.to(device)
    in_box = ((x >= init_lo) & (x <= init_hi)).all(-1)
    X, Q = [], []
    chunk = 8000
    for start in range(0, x.shape[0], chunk):
        xc, ic = x[start:start + chunk], in_box[start:start + chunk]
        for qv in range(bench.ldba.n):
            q = torch.full((xc.shape[0],), qv, dtype=torch.long, device=device)
            res, _, _ = residuals(model, bench, xc, q, ic, n_noise)
            score = torch.zeros(xc.shape[0], device=device)
            for _, (mask, r) in res.items():
                score = torch.maximum(score, torch.where(mask, r, torch.zeros_like(r)))
            v = score > 0
            if bool(v.any()):
                X.append(xc[v])
                Q.append(q[v])
    if not X:
        return torch.empty(0, bench.state_dim, device=device), torch.empty(0, dtype=torch.long, device=device)
    return torch.cat(X), torch.cat(Q)


def verify_cegis(bench, rounds=4, steps=1500, n_grid=50_000, n_noise=128, device="cuda",
                 lr=1e-3, hidden=64):
    """CEGIS whose verifier is the dense-grid falsifier (not a held-out test set)."""
    from .train import build_model, train_steps

    import copy
    model = build_model(bench, hidden, device)
    buffer = None
    best_n, best_state = float("inf"), None
    for r in range(rounds):
        train_steps(model, bench, steps, lr, device=device, buffer=buffer, verbose=False)
        xv, qv = collect_violations(model, bench, n_grid, n_noise, device)
        n = int(xv.shape[0])
        print(f"  round {r + 1}: {n} verifier counterexamples", flush=True)
        if n < best_n:
            best_n, best_state = n, copy.deepcopy(model.state_dict())
        if n == 0:
            print("  verified: no counterexamples on the grid")
            break
        if xv.shape[0] > 256:
            idx = torch.randperm(xv.shape[0], device=device)[:256]
            xv, qv = xv[idx], qv[idx]
        init_lo, init_hi = bench.init_lo.to(device), bench.init_hi.to(device)
        is_init = ((xv >= init_lo) & (xv <= init_hi)).all(-1) & (qv == bench.ldba.start)
        buffer = {"x": xv, "q": qv, "is_init": is_init}
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"  best round had {best_n} counterexamples")
    return model


if __name__ == "__main__":
    main()
