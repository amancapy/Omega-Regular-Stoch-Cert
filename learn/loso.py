"""Leave-one-spec-out pilot: one shared trunk across specs on the same system,
a per-pattern head, then freeze the trunk and adapt only the head to the held-out spec.
"""
import argparse
import copy
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from .benchmark import load
from .losses import loss_from_residuals, residuals
from .specs import SPECS
from .train import build_model, evaluate, make_batch, train
from .walks import walk_validation

BASE = "src/benchmark/random_walk_verification_0.json"
MAX_Q = 4


class Backbone(nn.Module):
    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())

    def forward(self, x, qoh_pad):
        return self.net(torch.cat([x.unsqueeze(-1), qoh_pad], dim=-1))


class Head(nn.Module):
    def __init__(self, n_q, hidden=64, p=0.9999, eps_s=0.05, reject_states=(), slope=0.3):
        super().__init__()
        import math
        self.n_q = n_q
        self.head_safe = nn.Linear(hidden, 1)
        self.head_live = nn.Linear(hidden, 1)
        self.head_inv = nn.Linear(hidden, 1)
        eta = math.log(1.0 - p) / (8.0 * eps_s)
        sl = torch.full((n_q,), float(slope))
        bi = torch.full((n_q,), float(eta) - 1.0)
        for q in reject_states:
            sl[q] = 0.0
            bi[q] = 10.0
        self.V_safe_slope = nn.Parameter(sl)
        self.V_safe_bias = nn.Parameter(bi)
        self.beta_s = nn.Parameter(torch.tensor(-0.35))
        self.register_buffer("_eps_s", torch.tensor(float(eps_s)))
        self.register_buffer("_eta_s", torch.tensor(float(eta)))
        self.register_buffer("_eps_l", torch.tensor(0.1))
        self.register_buffer("_M_l", torch.tensor(2.0))
        nn.init.zeros_(self.head_safe.weight)
        nn.init.zeros_(self.head_safe.bias)
        nn.init.constant_(self.head_inv.bias, 1.0)

    def forward(self, feats, x, q):
        Vs = self.V_safe_slope[q] * x + self.V_safe_bias[q] + self.head_safe(feats).squeeze(-1)
        Vl = F.softplus(self.head_live(feats)).squeeze(-1)
        I = self.head_inv(feats).squeeze(-1)
        return {"V_safe": Vs, "V_live": Vl, "I": I}

    @property
    def eps_s(self):
        return self._eps_s

    @property
    def eta_s(self):
        return self._eta_s

    @property
    def eps_l(self):
        return self._eps_l

    @property
    def M_l(self):
        return self._M_l

    def scalars(self):
        return {"eta_s": self._eta_s, "eps_s": self._eps_s, "eps_l": self._eps_l,
                "M_l": self._M_l, "beta_s": self.beta_s.detach()}


class PatternNet(nn.Module):
    def __init__(self, backbone, head, n_q):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.n_q = n_q

    def forward(self, x, qoh):
        q = qoh.argmax(-1)
        pad = F.pad(qoh, (0, MAX_Q - self.n_q))
        return self.head(self.backbone(x, pad), x, q)

    # delegate scalars
    @property
    def eps_s(self):
        return self.head.eps_s

    @property
    def eta_s(self):
        return self.head.eta_s

    @property
    def eps_l(self):
        return self.head.eps_l

    @property
    def M_l(self):
        return self.head.M_l

    @property
    def beta_s(self):
        return self.head.beta_s

    def scalars(self):
        return self.head.scalars()


def build_nets(device):
    backbone = Backbone(1 + MAX_Q).to(device)
    nets = {}
    for name, spec in SPECS.items():
        bench = load(BASE, hoa_path=spec["hoa"], lookup=spec["assign"])
        nets[name] = PatternNet(
            backbone, Head(bench.ldba.n, reject_states=bench.ldba.reject), bench.ldba.n
        ).to(device)
    return backbone, nets


def train_joint(backbone, nets, benches, names, steps, lr, device):
    params = list(backbone.parameters()) + [p for n in names for p in nets[n].head.parameters()]
    opt = torch.optim.Adam(params, lr=lr)
    for step in range(steps):
        name = names[step % len(names)]
        bench = benches[name]
        x, q, is_init = make_batch(bench, device)
        res, scal, _ = residuals(nets[name], bench, x, q, is_init, 8)
        loss, _ = loss_from_residuals(res, scal, bench)
        opt.zero_grad()
        loss.backward()
        opt.step()


def adapt_head(net, bench, steps, lr, device):
    for p in net.backbone.parameters():
        p.requires_grad = False
    opt = torch.optim.Adam(net.head.parameters(), lr=lr)
    for step in range(steps):
        x, q, is_init = make_batch(bench, device)
        res, scal, _ = residuals(net, bench, x, q, is_init, 8)
        loss, _ = loss_from_residuals(res, scal, bench)
        opt.zero_grad()
        loss.backward()
        opt.step()
    for p in net.backbone.parameters():
        p.requires_grad = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--joint-steps", type=int, default=6000)
    ap.add_argument("--adapt-steps", type=int, default=2500)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--holdout", nargs="*", default=["GF_a", "a_U_b", "FG_not_a_or_GF_b"])
    ap.add_argument("--out", default="LOSO.md")
    args = ap.parse_args()

    benches = {n: load(BASE, hoa_path=s["hoa"], lookup=s["assign"]) for n, s in SPECS.items()}
    rows = []
    for holdout in args.holdout:
        torch.manual_seed(0)
        backbone, nets = build_nets(args.device)
        names = [n for n in SPECS if n != holdout]
        t0 = time.time()
        train_joint(backbone, nets, benches, names, args.joint_steps, 1e-3, args.device)
        adapt_head(nets[holdout], benches[holdout], args.adapt_steps, 1e-3, args.device)
        loso_wv = walk_validation(nets[holdout], benches[holdout], n_walks=64, T=150, device=args.device)
        loso_stats, _ = evaluate(nets[holdout], benches[holdout], device=args.device)
        loso_worst = max((s["rate"] for s in loso_stats.values() if s["n"] > 0), default=0.0)
        dt_loso = time.time() - t0

        torch.manual_seed(0)
        t1 = time.time()
        full, _ = train(benches[holdout], steps=args.adapt_steps, device=args.device, verbose=False)
        full_wv = walk_validation(full, benches[holdout], n_walks=64, T=150, device=args.device)
        full_stats, _ = evaluate(full, benches[holdout], device=args.device)
        full_worst = max((s["rate"] for s in full_stats.values() if s["n"] > 0), default=0.0)
        dt_full = time.time() - t1
        rows.append((holdout, loso_worst, loso_wv, dt_loso, full_worst, full_wv, dt_full))
        print(f"{holdout:20s} LOSO walk_viol={loso_wv['state_viol_frac']:.4f} worst={loso_worst:.4f} ({dt_loso:.0f}s) | "
              f"full walk_viol={full_wv['state_viol_frac']:.4f} worst={full_worst:.4f} ({dt_full:.0f}s)", flush=True)

    lines = [
        "# Leave-one-spec-out (shared trunk, per-pattern heads)",
        "",
        f"same 1-D system; joint training on 8 specs ({args.joint_steps} steps), "
        f"then freeze trunk + train only the held-out head ({args.adapt_steps} steps).",
        "baseline = full per-spec training of the same size.",
        "",
        "| held-out spec | LOSO walk viol | LOSO uniform worst | LOSO time | full walk viol | full uniform worst | full time |",
        "|---|---|---|---|---|---|---|",
    ]
    for h, lw, lwv, lt, fw, fwv, ft in rows:
        lines.append(f"| {h} | {lwv['state_viol_frac']:.4f} | {lw:.4f} | {lt:.0f}s | "
                     f"{fwv['state_viol_frac']:.4f} | {fw:.4f} | {ft:.0f}s |")
    out = "\n".join(lines) + "\n"
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(out)
    print("\n" + out)
    print(f"written -> {args.out}")


if __name__ == "__main__":
    main()
