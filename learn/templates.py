"""Known polynomial (SMT) certificates from the paper / repo docs, for the learned-vs-template
comparison. Each exposes the same interface as LDBSMNet so `losses.residuals` can evaluate it.
"""
import torch


class PolyCert:
    """Affine-per-state certificate V_safe, V_live, I with scalar constants."""

    def __init__(self, n_q, coeffs, eps_s, eta_s, eps_l, M_l, beta_s):
        self.n_q = n_q
        self.coeffs = coeffs  # coeffs[q] = {"V_safe": (c, b), "V_live": (c, b), "I": (c, b)}
        self.eps_s = float(eps_s)
        self.eta_s = float(eta_s)
        self.eps_l = float(eps_l)
        self.M_l = float(M_l)
        self.beta_s = float(beta_s)

    def __call__(self, x, qoh):
        if x.ndim == 2 and x.shape[-1] == 1:
            x = x.squeeze(-1)
        q = qoh.argmax(dim=-1)
        out = {}
        for head in ("V_safe", "V_live", "I"):
            val = torch.empty_like(x)
            for qi in range(self.n_q):
                c, b = self.coeffs[qi][head]
                m = q == qi
                if bool(m.any()):
                    val[m] = c + b * x[m]
            out[head] = val
        return out

    def scalars(self):
        return {"eta_s": self.eta_s, "eps_s": self.eps_s, "eps_l": self.eps_l,
                "M_l": self.M_l, "beta_s": self.beta_s}



def _affine(c, b):
    return (float(c), float(b))


# Paper Example 3: verification_1 (G F a), a = S1 <= 0, 2 states, F={1}
EXAMPLE3 = PolyCert(
    n_q=2,
    coeffs={
        0: {"V_safe": _affine(-9.0, 5 / 16), "V_live": _affine(367 / 2, 3 / 4), "I": _affine(73.0, 1 / 2)},
        1: {"V_safe": _affine(-9.0, 5 / 16), "V_live": _affine(4747 / 128, -1 / 256), "I": _affine(0.0, 0.0)},
    },
    eps_s=5 / 32,
    eta_s=-8.0,
    eps_l=3 / 8,
    M_l=260.0,
    beta_s=-11 / 32,
)

# Documents/output_format.md: verification_0 (F a), a = S1 <= 0, 2 states, F={1}
OUTPUTDOC = PolyCert(
    n_q=2,
    coeffs={
        0: {"V_safe": _affine(-151 / 8, 5 / 16), "V_live": _affine(4703.0, 24.0), "I": _affine(146.0, 1.0)},
        1: {"V_safe": _affine(-151 / 8, 5 / 16), "V_live": _affine(600.0, -4.0), "I": _affine(0.0, 0.0)},
    },
    eps_s=5 / 32,
    eta_s=-8.0,
    eps_l=12.0,
    M_l=2.0,
    beta_s=-3 / 8,
)

TEMPLATES = {
    "random_walk_verification_0": OUTPUTDOC,
    "random_walk_verification_1": EXAMPLE3,
}
