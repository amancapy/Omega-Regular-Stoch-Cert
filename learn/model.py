"""Tiny neural LDBSM certificate: shared trunk + V_safe / V_live / I heads (+ optional policy).

n-dimensional state. V_safe gets a per-automaton-state affine skip `x @ W[q] + b[q]`, initialised to a
template-like shape (positive slope on non-rejecting states, non-negative on rejecting states). Scalar
constants are fixed/derived; only the networks and beta_s are learned.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LDBSMNet(nn.Module):
    def __init__(
        self,
        n_state: int,
        n_q: int,
        hidden: int = 64,
        control_dim: int = 0,
        u_lo=None,
        u_hi=None,
        eps_s: float = 0.05,
        p: float = 0.9999,
        eps_l: float = 0.1,
        M_l: float = 2.0,
        beta_s: float = -0.35,
        reject_states=(),
        safe_slope: float = 0.3,
    ):
        super().__init__()
        self.n_state = n_state
        self.n_q = n_q
        self.control_dim = control_dim
        self.u_lo, self.u_hi = u_lo, u_hi

        in_dim = n_state + n_q
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.head_safe = nn.Linear(hidden, 1)
        self.head_live = nn.Linear(hidden, 1)
        self.head_inv = nn.Linear(hidden, 1)
        self.head_pi = nn.Linear(hidden, control_dim) if control_dim > 0 else None

        eta_s = math.log(1.0 - p) / (8.0 * eps_s)
        self.register_buffer("_eps_s", torch.tensor(float(eps_s)))
        self.register_buffer("_eta_s", torch.tensor(float(eta_s)))
        self.register_buffer("_eps_l", torch.tensor(float(eps_l)))
        self.register_buffer("_M_l", torch.tensor(float(M_l)))
        self.beta_s = nn.Parameter(torch.tensor(float(beta_s)))

        slope = torch.full((n_q, n_state), float(safe_slope) / max(1, n_state))
        bias = torch.full((n_q,), float(eta_s) - 1.0)
        for q in reject_states:
            slope[q] = 0.0
            bias[q] = 10.0
        self.V_safe_slope = nn.Parameter(slope)
        self.V_safe_bias = nn.Parameter(bias)

        nn.init.zeros_(self.head_safe.weight)
        nn.init.zeros_(self.head_safe.bias)
        nn.init.constant_(self.head_inv.bias, 1.0)

    def forward(self, x: torch.Tensor, qoh: torch.Tensor):
        h = self.trunk(torch.cat([x, qoh], dim=-1))
        q = qoh.argmax(dim=-1)
        V_safe = (x * self.V_safe_slope[q]).sum(-1) + self.V_safe_bias[q] + self.head_safe(h).squeeze(-1)
        V_live = F.softplus(self.head_live(h)).squeeze(-1)
        I = self.head_inv(h).squeeze(-1)
        out = {"V_safe": V_safe, "V_live": V_live, "I": I}
        if self.head_pi is not None:
            u = torch.tanh(self.head_pi(h))
            if self.u_lo is not None:
                mid = 0.5 * (self.u_lo + self.u_hi)
                half = 0.5 * (self.u_hi - self.u_lo)
                u = mid + half * u
            out["u"] = u
        return out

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
        return {
            "eta_s": self._eta_s,
            "eps_s": self._eps_s,
            "eps_l": self._eps_l,
            "M_l": self._M_l,
            "beta_s": self.beta_s.detach(),
        }


class PlainNet(nn.Module):
    """Prior-free shallow FF: normalised input + scaled output, no affine skip, no L2 reg.

    `V_safe = eta + scale * head(x_norm, q)`; `V_live = softplus(scale * head)`;
    `I = head(x_norm, q) + 1`. Only well-conditioning (input normalisation, output scale) is used.
    """

    def __init__(self, n_state, n_q, hidden=64, control_dim=0, u_lo=None, u_hi=None,
                 x_lo=None, x_hi=None, eps_s=0.05, p=0.9999, eps_l=0.1, M_l=2.0, beta_s=-0.35,
                 reject_states=(), out_scale=25.0):
        super().__init__()
        self.n_state = n_state
        self.n_q = n_q
        self.control_dim = control_dim
        self.u_lo, self.u_hi = u_lo, u_hi
        self.out_scale = out_scale

        if x_lo is None:
            x_lo = torch.full((n_state,), -1.0)
        if x_hi is None:
            x_hi = torch.full((n_state,), 1.0)
        self.register_buffer("x_center", (x_lo + x_hi) / 2.0)
        self.register_buffer("x_half", (x_hi - x_lo) / 2.0 + 1e-6)

        self.trunk = nn.Sequential(
            nn.Linear(n_state + n_q, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.head_safe = nn.Linear(hidden, 1)
        self.head_live = nn.Linear(hidden, 1)
        self.head_inv = nn.Linear(hidden, 1)
        self.head_pi = nn.Linear(hidden, control_dim) if control_dim > 0 else None

        eta_s = math.log(1.0 - p) / (8.0 * eps_s)
        self.register_buffer("_eps_s", torch.tensor(float(eps_s)))
        self.register_buffer("_eta_s", torch.tensor(float(eta_s)))
        self.register_buffer("_eps_l", torch.tensor(float(eps_l)))
        self.register_buffer("_M_l", torch.tensor(float(M_l)))
        self.beta_s = nn.Parameter(torch.tensor(float(beta_s)))

        for head in (self.head_safe, self.head_live, self.head_inv):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.constant_(self.head_inv.bias, 1.0)

    def forward(self, x, qoh):
        xn = (x - self.x_center) / self.x_half
        h = self.trunk(torch.cat([xn, qoh], dim=-1))
        V_safe = self._eta_s + self.out_scale * self.head_safe(h).squeeze(-1)
        V_live = F.softplus(self.out_scale * self.head_live(h)).squeeze(-1)
        I = self.head_inv(h).squeeze(-1) + 1.0
        out = {"V_safe": V_safe, "V_live": V_live, "I": I}
        if self.head_pi is not None:
            u = torch.tanh(self.head_pi(h))
            if self.u_lo is not None:
                mid = 0.5 * (self.u_lo + self.u_hi)
                half = 0.5 * (self.u_hi - self.u_lo)
                u = mid + half * u
            out["u"] = u
        return out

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
