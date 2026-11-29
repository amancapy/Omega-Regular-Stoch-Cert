# Project notes

A short record of what was done and why. The paper is Henzinger et al., "Supermartingale Certificates
for Quantitative Omega-regular Verification and Control" (CAV 2025).

## The task

Reproduce the paper, identify a limitation, and extend it. The limitation is that certificate synthesis
relies on polynomial templates and an SMT solver: the certificate shape is fixed in advance, and the
paper's experiments are one-dimensional. The extension replaces the synthesis with a neural learner.

## The method

The certificate `(V_safe, V_live, I)` is parametrised by a small MLP over the product state
`(x, one-hot(q))`. Each LDBSM condition becomes a scalar residual: expectations are Monte-Carlo means,
the condition quantified over all disturbances uses the maximum over samples, and the conditional
conditions are masked by their gates. Training minimises a hinge loss on sampled states. Constants are
fixed or derived from the probability bound; only `beta` is learned.

## What was tried

- First learner: failed on the 1-D benchmarks (3-15% violations) because the drift condition is global
  while the hinge loss is local, so `V_safe` developed flat regions. An affine skip on `V_safe`,
  initialised like the paper's template, fixed this (at most 0.2%).
- CEGIS: held-out worst points replayed during training; the hard benchmarks improved by 2-3x.
- Product walks: the uniform test set is dominated by unreachable states, so it looks much better
  than a real run. On the same joint metric (fraction of states with any violation) the uniform
  sample reports about 0.3% against 2-5% on walks. Training on walks with early-heavy weights
  brought the walk rate down to about 2.4%.
- Specification matrix: all nine patterns with a shipped automaton train; worst 1.04%.
- Cross-specification transfer: a shared trunk gives a small improvement at three times the cost; not
  adopted.
- 2-D and 3-D: transient systems work (`rw2d` 0.72%, `rw3d` 0.12%); a contracting spiral exposes the
  affine prior; Van der Pol and Lotka-Volterra fail, as expected, since closed orbits are not
  certifiable.
- Prior-free network: better on the spiral, much worse on drift systems; the architecture has to match
  the system.
- Template comparison: the SMT certificates are tight, so finite-sample testing over-reports for them;
  the learned ones keep slack. Learning is cheaper (about 20 s versus 0.35-172 s).
- Formal verification: a pointwise falsifier and a naive interval verifier did not work. A
  logRASM-style loop, with Lipschitz regularisation and training at the verifier's margin, verified two
  1-D benchmarks.

Two things were left open: a quadratic/radial prior for rotation systems, and the 3-D version of the
specification matrix.

## Caveats

Most results are statistical. Formal verification covers two 1-D benchmarks on the truncated domain
[-200, 150]. The invariant is the whole space, which is conservative. The 2-D/3-D benchmarks are new
and transient. The verified certificates are tight, so Monte-Carlo testing still flags a few percent
at the boundary.
