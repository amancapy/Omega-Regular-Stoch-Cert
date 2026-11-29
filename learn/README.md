# learn

- `benchmark.py` - benchmark parser, polynomial dynamics and product steps
- `model.py` - certificate networks
- `losses.py` - LDBSM condition residuals and loss
- `train.py` - training, evaluation, CEGIS and template comparison
- `walks.py` - product-walk sampling and validation
- `templates.py` - polynomial certificates
- `specs.py` - the nine automata patterns
- `interval_verify.py` - interval verifier
- `lograsm_cegis.py` - verifier-guided CEGIS
- `run_all.py`, `run_matrix.py`, `ablate_walks.py`, `loso.py` - batch experiments

Run from the repository root, for example
`python -m learn.run_all --steps 4000 --out RESULTS.md`.
