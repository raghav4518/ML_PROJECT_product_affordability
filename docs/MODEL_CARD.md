# Model card: Product Affordability Prediction

## Intended use

An academic demonstration of binary classification. Given a customer's financial details and a product's financing terms, the model predicts the dataset target \`can_buy\` (1 or 0).

## Out-of-scope use

Do not use this artifact to approve or reject credit, make lending decisions, determine a person's financial eligibility, or provide professional financial advice. The model is not a substitute for affordability checks, regulated processes, or human review.

## Data

- Source file: \`product_affordability_dataset.csv\`
- Records: 10,000
- Columns: 18
- Target: \`can_buy\`
- Class counts: 5,034 for class 0 and 4,966 for class 1
- Missing values: 0
- Duplicate rows: 0

The repository does not document the real-world collection process, representativeness, consent, or population coverage of this dataset. Those details should be established before any external or consequential use.

## Training procedure

- 80/20 stratified train/test split
- \`random_state=42\`
- Numerical pipeline: median imputation and standard scaling
- Categorical pipeline: most-frequent imputation and one-hot encoding with unknown categories ignored
- Candidates: Logistic Regression (\`max_iter=2000\`) and Random Forest (\`n_estimators=200\`, \`class_weight="balanced"\`, \`random_state=42\`)
- Selection: higher mean 5-fold cross-validation accuracy on the training split
- Serialized with Pickle and tested by reloading the artifact and making a prediction

## Evaluation on the held-out test split

| Metric | Score |
|---|---:|
| Accuracy | 0.6845 |
| Precision | 0.6648 |
| Recall | 0.7351 |
| F1 | 0.6982 |

The selected model was Logistic Regression. The cross-validation accuracy means were 0.6744 for Logistic Regression and 0.6698 for Random Forest.

## Limitations and risks

- The data source and collection methodology are not documented in the repository.
- Performance on a held-out split from this dataset does not establish generalization to other populations, locations, products or time periods.
- Prediction probabilities are model outputs; they are not necessarily calibrated probabilities of real-world affordability.
- Financial attributes can be sensitive. Do not enter real customer information into a public demo without an appropriate privacy, security and legal review.
- The model can reproduce biases in its training data. No fairness or subgroup evaluation is included.
- Pickle deserialization is unsafe for untrusted files. The included artifact is intended to be loaded only from this repository after checking its source.

## Reproducibility

Use Python 3.11+ and the pinned \`scikit-learn==1.8.0\` dependency. Run \`python src/train.py\` to recreate the model and \`artifacts/metrics.json\` from the included dataset.
