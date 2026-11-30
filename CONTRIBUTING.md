# Contributing

Thanks for taking an interest in the Product Affordability Prediction project.

## Local setup

1. Use Python 3.11 or newer.
2. Create and activate a virtual environment.
3. Install dependencies with `python -m pip install -r requirements.txt`.
4. Run the checks with `python -m pip install pytest` and `pytest -q`.

## Development guidelines

- Keep feature-engineering logic in `src/affordability.py` so the notebook, training script and interactive app use consistent calculations.
- Do not silently change the target definition: `can_buy = 1` means can buy; `can_buy = 0` means cannot buy.
- Keep dataset-dependent category options derived from the dataset rather than hard-coding labels.
- When changing training logic, rerun `python src/train.py` and include the updated model and `artifacts/metrics.json` together.
- Update the README and `docs/MODEL_CARD.md` when the dataset, evaluation procedure, intended use or limitations change.
- Never commit secrets, customer-identifying information or untrusted Pickle artifacts.

## Pull requests

Include a clear summary, explain any methodology changes, and confirm that `pytest -q` passes. For model changes, report the data split, cross-validation approach and held-out metrics without presenting them as guarantees of real-world performance.