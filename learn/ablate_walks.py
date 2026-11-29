"""Ablate walk-related levers (aggregation + step weighting) and compare
standard vs walk-based vs polynomial certificates.
"""
import argparse
import os
import time

import torch

from .benchmark import load
from .templates import TEMPLATES
from .train import evaluate, train
from .walks import walk_buffer, walk_validation

ROOT = "src/benchmark"
BENCHES = [f"random_walk_verification_{i}" for i in range(3)]

VARIANTS = [
    ("standard",   dict(use_walk=False, agg="mean")),
    ("walk-mean",  dict(use_walk=True, weight="uniform", agg="mean")),
    ("walk-early", dict(use_walk=True, weight="early",   agg="mean")),
    ("walk-late",  dict(use_walk=True, weight="late",    agg="mean")),
    ("walk-max",   dict(use_walk=True, weight="uniform", agg="max")),
    ("walk-topk",  dict(use_walk=True, weight="uniform", agg="topk")),
]


def run_variant(bench, walk, cfg, steps, device):
    torch.manual_seed(0)
    t0 = time.time()
    model, _ = train(bench, steps=steps, device=device, verbose=False,
                     walk=walk if cfg["use_walk"] else None,
                     walk_weight=cfg.get("weight", "uniform"), agg=cfg["agg"])
    stats, _ = evaluate(model, bench, device=device)
    dt = time.time() - t0
    wv = walk_validation(model, bench, n_walks=64, T=150, device=device)
    worst = max((s["rate"] for s in stats.values() if s["n"] > 0), default=0.0)
    return model, worst, wv, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="WALK_ABLATION.md")
    args = ap.parse_args()

    rows = []
    models = {}
    for name in BENCHES:
        bench = load(os.path.join(ROOT, name + ".json"))
        walk = walk_buffer(bench, n_walks=128, T=200, device=args.device)
        print(f"\n### {name}  (walk buffer {int(walk[0].numel())})", flush=True)
        for vname, cfg in VARIANTS:
            model, worst, wv, dt = run_variant(bench, walk, cfg, args.steps, args.device)
            models[(name, vname)] = model
            rows.append((name, vname, cfg["agg"], cfg.get("weight", "-"), worst, wv, dt))
            print(f"  {vname:10s} uniform_worst={worst:.4f}  walk_viol={wv['state_viol_frac']:.4f}  "
                  f"walk_max={wv['state_viol_max']:.3f}  hit_F_late={wv['hit_F_late']:.3f}  {dt:.1f}s",
                  flush=True)

    # ---------------- ablation table ----------------
    lines = [
        "# Walk levers ablation",
        "",
        f"1-D benchmarks, standard uniform sampling base, {args.steps} steps, seed 0.",
        "`walk viol` = fraction of states on actual product walks with any condition residual > 0.",
        "",
        "| benchmark | variant | agg | step weight | uniform worst | walk viol | walk max | hit_F_late | time |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, vname, agg, weight, worst, wv, dt in rows:
        lines.append(
            f"| {name.replace('random_walk_', '')} | {vname} | {agg} | {weight} | {worst:.4f} | "
            f"{wv['state_viol_frac']:.4f} | {wv['state_viol_max']:.3f} | {wv['hit_F_late']:.3f} | {dt:.0f}s |"
        )

    # ---------------- standard vs walk vs poly (v0, v1) ----------------
    lines += ["", "## Standard vs walk-based vs polynomial (benchmarks with known SMT certificates)", "",
              "| benchmark | certificate | uniform worst | walk viol | walk max | hit_F_late |",
              "|---|---|---|---|---|---|"]
    for name in BENCHES:
        bench = load(os.path.join(ROOT, name + ".json"))
        best = min((r for r in rows if r[0] == name and r[1] != "standard"),
                   key=lambda r: r[5]["state_viol_frac"])
        std = next(r for r in rows if r[0] == name and r[1] == "standard")
        for label, r in [("standard", std), ("walk-based", best)]:
            lines.append(
                f"| {name.replace('random_walk_', '')} | {label} ({r[1]}) | {r[4]:.4f} | "
                f"{r[5]['state_viol_frac']:.4f} | {r[5]['state_viol_max']:.3f} | {r[5]['hit_F_late']:.3f} |"
            )
        tpl = TEMPLATES.get(name)
        if tpl is not None:
            tstats, _ = evaluate(tpl, bench, device=args.device)
            tw = walk_validation(tpl, bench, n_walks=64, T=150, device=args.device)
            tworst = max((s["rate"] for s in tstats.values() if s["n"] > 0), default=0.0)
            lines.append(
                f"| {name.replace('random_walk_', '')} | polynomial (SMT) | {tworst:.4f} | "
                f"{tw['state_viol_frac']:.4f} | {tw['state_viol_max']:.3f} | {tw['hit_F_late']:.3f} |"
            )

    out = "\n".join(lines) + "\n"
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(out)
    print("\n" + out)
    print(f"written -> {args.out}")


if __name__ == "__main__":
    main()
