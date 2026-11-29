# Learned LDBSM Certificates

A neural-network replacement for the template-based synthesis of limit-deterministic Buechi
supermartingale (LDBSM) certificates. The original artifact is left unchanged in `src/`; the learner
and the extra benchmarks are in `learn/` and `src/benchmark/`.

Repository: https://github.com/amancapy/Omega-Regular-Stoch-Cert

Course project for Formal Methods for AI (4343FMFAIY), Leiden University, 2026.

## Setup

Python 3.12+ and PyTorch:

    uv venv .venv && uv pip install numpy torch
    export PATH="$PWD/.venv/bin:$PATH"

## Running

    # train and evaluate one benchmark
    python -m learn.train src/benchmark/random_walk_verification_0.json --steps 4000

    # with product-walk validation and comparison against the polynomial certificate
    python -m learn.train src/benchmark/random_walk_verification_0.json --steps 4000 --walks 128 --walk-weight early --compare

    # all eleven benchmarks
    python -m learn.run_all --steps 4000 --out RESULTS.md

## Layout

- `learn/` - learner, losses, walks, CEGIS, verifier
- `src/benchmark/` - benchmarks (original and five 2-D/3-D systems)
- `notes/` - experiment write-ups
