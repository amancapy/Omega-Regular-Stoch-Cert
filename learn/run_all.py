"""Train + evaluate every shipped benchmark; write a Markdown summary table."""
import argparse
import os
import time

import torch

from .benchmark import load
from .templates import TEMPLATES
from .train import build_model, cegis, eval_stats, evaluate, make_test_set, train

ROOT = "src/benchmark"
VER = [f"random_walk_verification_{i}" for i in range(6)]
CTL = [f"random_walk_control_{i}" for i in range(5)]
CONDS = ["inv_init", "safe_init", "safe_rej", "live_nn", "inv_ind",
         "safe_dec", "safe_bd", "safe_inv", "live_dec", "live_incr"]


def run_one(name, steps, seed, cegis_rounds, device):
    torch.manual_seed(seed)
    bench = load(os.path.join(ROOT, name + ".json"))
    t0 = time.time()
    if cegis_rounds > 0:
        model = cegis(bench, rounds=cegis_rounds, steps=max(1500, steps // 2), device=device)
    else:
        model, _ = train(bench, steps=steps, device=device, verbose=False)
    stats, cov = evaluate(model, bench, device=device)
    dt = time.time() - t0
    return bench, model, stats, cov, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cegis", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="RESULTS.md")
    args = ap.parse_args()

    os.makedirs("checkpoints", exist_ok=True)
    names = VER + CTL
    rows = []
    for name in names:
        print(f"\n########## {name} ##########", flush=True)
        bench, model, stats, cov, dt = run_one(name, args.steps, args.seed, args.cegis, args.device)
        torch.save({"state_dict": model.state_dict(), "bench": bench.path}, f"checkpoints/{name}.pt")
        worst = max((s["rate"] for s in stats.values() if s["n"] > 0), default=0.0)
        print(f"  worst viol rate {worst:.4f}  ({dt:.1f}s)", flush=True)
        rows.append((name, bench, stats, cov, dt, worst))

    # -------- Markdown summary --------
    lines = []
    lines.append("# Neural LDBSM results (Stage A: statistical testing)\n")
    lines.append(f"trained {args.steps} steps" + (f", CEGIS {args.cegis} rounds" if args.cegis else "")
                 + f", seed {args.seed}, {len(names)} benchmarks\n")
    lines.append("Per-condition **violation rate** on a held-out test set (20k uniform + 5k initial states, "
                 "128 noise samples). Lower is better; 0.0000 = condition holds on every test point.\n")
    header = "| benchmark | " + " | ".join(c.replace("_", " ") for c in CONDS) + " | worst | time |"
    lines.append(header)
    lines.append("|" + "---|" * (len(CONDS) + 3))
    for name, bench, stats, cov, dt, worst in rows:
        cells = []
        for c in CONDS:
            s = stats.get(c)
            cells.append("—" if s is None or s["n"] == 0 else f"{s['rate']:.4f}")
        lines.append(f"| {name.replace('random_walk_', '')} | " + " | ".join(cells) + f" | {worst:.4f} | {dt:.0f}s |")

    # coverage
    lines.append("\n## Gate coverage (fraction of test points in the invariant / in SI)\n")
    lines.append("| benchmark | I>=0 | V_safe<=0 |")
    lines.append("|---|---|---|")
    for name, bench, stats, cov, dt, worst in rows:
        lines.append(f"| {name.replace('random_walk_', '')} | {cov['I>=0']:.3f} | {cov['V_safe<=0']:.3f} |")

    # learned-vs-template for the two benchmarks with known polynomial certificates
    lines.append("\n## Learned vs template (known polynomial certificates)\n")
    for name, bench, stats, cov, dt, worst in rows:
        if name not in TEMPLATES:
            continue
        model = None
        # reload the saved model
        model = build_model(bench, device=args.device)
        ck = torch.load(f"checkpoints/{name}.pt", map_location=args.device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        x, q, is_init = make_test_set(bench, args.device)
        model.eval()
        learned, _ = eval_stats(model, bench, x, q, is_init)
        templ, _ = eval_stats(TEMPLATES[name], bench, x, q, is_init)
        lines.append(f"\n**{name.replace('random_walk_', '')}**\n")
        lines.append("| condition | learned rate | template rate | learned max | template max |")
        lines.append("|---|---|---|---|---|")
        for c in learned:
            l, t = learned[c], templ[c]
            lines.append(f"| {c} | {l['rate']:.4f} | {t['rate']:.4f} | {l['maxv']:.3f} | {t['maxv']:.3f} |")

    out = "\n".join(lines) + "\n"
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(out)
    print("\n" + out)
    print(f"written -> {args.out}")


if __name__ == "__main__":
    main()
