"""Run the neural LDBSM learner across every pattern for which the repo ships an LDBA.

Writes a specification matrix (worst condition violation, walk-validation numbers, time).
"""
import argparse
import os
import time

import torch

from .benchmark import load
from .specs import SPECS
from .train import evaluate, train
from .walks import walk_validation

BASE = "src/benchmark/random_walk_verification_0.json"
HOADIR = "src/benchmark"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="SPEC_MATRIX.md")
    ap.add_argument("--no-walks", action="store_true")
    args = ap.parse_args()

    rows = []
    for name, spec in SPECS.items():
        torch.manual_seed(0)
        bench = load(BASE, hoa_path=spec["hoa"], lookup=spec["assign"])
        t0 = time.time()
        model, _ = train(bench, steps=args.steps, device=args.device, verbose=False)
        stats, cov = evaluate(model, bench, device=args.device)
        dt = time.time() - t0
        worst = max((s["rate"] for s in stats.values() if s["n"] > 0), default=0.0)
        wv = {"hit_F": float("nan"), "state_viol_frac": float("nan")}
        if not args.no_walks:
            wv = walk_validation(model, bench, n_walks=32, T=100, device=args.device)
        rows.append((name, spec, worst, wv, dt))
        print(f"{name:18s} worst={worst:.4f}  walk_viol={wv['state_viol_frac']:.4f}  "
              f"hit_F={wv['hit_F']:.3f}  {dt:.1f}s", flush=True)

    lines = [
        "# Specification matrix (only LDBAs shipped with the repo)",
        "",
        f"learner: standard uniform sampling, {args.steps} steps, seed 0.",
        "`table1` = one of the paper's six Table-1 specs; the rest are shipped HOAs not used in Table 1.",
        "",
        "| pattern | LTL | LDBA | predicate assignment | table1 | worst viol | walk viol | hit_F | time |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, spec, worst, wv, dt in rows:
        assign = ", ".join(f"{k}={v}" for k, v in spec["assign"].items())
        lines.append(
            f"| {name} | `{spec['ltl']}` | {spec['hoa']} | {assign} | "
            f"{'yes' if spec['table1'] else '—'} | {worst:.4f} | {wv['state_viol_frac']:.4f} | "
            f"{wv['hit_F']:.3f} | {dt:.0f}s |"
        )
    lines.append("")
    out = "\n".join(lines)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(out + "\n")
    print("\n" + out)
    print(f"written -> {args.out}")


if __name__ == "__main__":
    main()
