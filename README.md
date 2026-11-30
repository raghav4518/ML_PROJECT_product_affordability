<div align="center">
  <img src="assets/project-banner.svg" alt="Product Affordability Prediction project banner" width="100%" />

  <h1>Product Affordability Prediction</h1>
  <p><strong>From customer finances to an explainable affordability prediction.</strong></p>
  <p>
    <a href="#-quick-start">Quick start</a> ·
    <a href="#-interactive-demo">Interactive demo</a> ·
    <a href="#-machine-learning-workflow">ML workflow</a> ·
    <a href="#-results">Results</a>
  </p>

  ![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
  ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-F7931E?logo=scikitlearn&logoColor=white)
  ![Streamlit](https://img.shields.io/badge/Streamlit-interactive-FF4B4B?logo=streamlit&logoColor=white)
  ![Notebook](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)
  ![Dataset](https://img.shields.io/badge/Records-10%2C000-315B75)
  <br />
  <a href="https://colab.research.google.com/github/raghav4518/ML_PROJECT_product_affordability/blob/main/product_affordability_numbered.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open notebook in Google Colab" />
  </a>
</div>

---

## ✨ Project at a glance

**Product Affordability Prediction** is a beginner-friendly Python and Statistical Machine Learning project. It studies customer income and expenses alongside product financing details, compares classification models, and predicts whether a customer may be able to afford a product.

The repository includes two ways to explore the project:

| Experience | Best for | Entry point |
|---|---|---|
| **Jupyter Notebook** | Understanding the analysis, feature engineering, model comparison and evaluation step by step | [`product_affordability_numbered.ipynb`](product_affordability_numbered.ipynb) |
| **Interactive web app** | Entering customer and product details and seeing a live prediction with class probabilities | [`app.py`](app.py) |

The target column is `can_buy`: **1 = can buy**, **0 = cannot buy**. The model uses financial and product-related inputs such as monthly income, expenses, savings, existing EMI, product price, down payment, loan duration and estimated monthly payment.

> **Educational-use notice:** This model reflects patterns in the supplied dataset. It is not financial advice, a lending decision, or a guarantee that a customer can or cannot afford a purchase.

## 🚀 Quick start

### 1. Get the project

```bash
git clone https://github.com/raghav4518/ML_PROJECT_product_affordability.git
cd ML_PROJECT_product_affordability
```

To upload this prepared project to the empty GitHub repository, extract the project bundle and run `bash push_to_github.sh` from its root folder. The script initializes `main` when needed, checks the configured remote, creates a commit and pushes without force-overwriting remote history.

### 2. Create an environment and install dependencies

Python 3.11 or newer is recommended. The included Pickle model was regenerated and smoke-tested with **scikit-learn 1.8.0**; keep that version when loading the supplied model file.

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Launch the interactive app

```bash
streamlit run app.py
```

Streamlit opens the Product Affordability Predictor in your browser. Complete the form and choose **Check affordability** to see the model output and probability estimates.

### 4. Explore the notebook

```bash
jupyter notebook product_affordability_numbered.ipynb
```

Run the notebook from top to bottom. The notebook now checks for the CSV beside the notebook first and falls back to `/content/product_affordability_dataset.csv` for Google Colab. In Colab, upload the CSV to `/content` before running the cells.

## 🧪 Interactive demo

The Streamlit interface collects:

- **Customer profile:** age, employment type and number of dependents.
- **Monthly finances:** income, expenses, existing EMI and savings.
- **Purchase details:** product category, product price and down payment.
- **Financing details:** loan duration and estimated monthly payment.

After validation, the app applies the same feature-engineering logic used for training, orders the columns to match the saved model, and displays:

- Predicted class: **Can buy** or **Cannot buy**.
- Probability for each class.
- Disposable income and proposed monthly payment.
- Calculated ratios and savings after down payment.
- Held-out evaluation metrics from the included training run.

The app reads category options from the included CSV, so the dropdowns stay aligned with the supplied data. The Jupyter version also uses the exact employment and product categories present in the dataset.

### Publish the app with Streamlit Community Cloud

1. Push this repository to GitHub.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Create an app from this repository, choose `main` as the branch and `app.py` as the entry point.
4. Set the Python version to 3.11 or newer and deploy.

No API key or external service is required by this app.

## 🧠 Machine learning workflow

```mermaid
flowchart TD
    A[Product affordability CSV] --> B[Data inspection and EDA]
    B --> C[Data checks and feature engineering]
    C --> D[Train / test split<br/>80% / 20%, stratified]
    D --> E[Preprocessing pipeline]
    E --> F[Logistic Regression]
    E --> G[Random Forest]
    F --> H[5-fold CV accuracy]
    G --> H
    H --> I[Select higher mean CV score]
    I --> J[Evaluate on held-out test set]
    J --> K[Save model package with Pickle]
    K --> L[Notebook widget / Streamlit app]
```

### Notebook stages

| Stage | What happens |
|---|---|
| Data inspection | Shape, data types, missing values, duplicates and unique IDs |
| Exploratory analysis | Class balance, category frequencies, distributions, boxplots and correlation heatmap |
| Data checks | Basic financial consistency checks and outlier exploration |
| Feature engineering | Price-to-income, EMI-to-income, payment-to-disposable-income and down-payment percentage |
| Preprocessing | Median imputation and scaling for numerical fields; most-frequent imputation and one-hot encoding for categorical fields |
| Model comparison | Logistic Regression and Random Forest compared using 5-fold cross-validation accuracy |
| Evaluation | Accuracy, precision, recall, F1 score, classification report and confusion matrix |
| Model persistence | Save and reload the selected Scikit-learn pipeline using Pickle |
| Interactive prediction | Collect inputs, calculate engineered features and predict the affordability class |

The model input excludes `user_id` and `affordability_score`; `can_buy` is the target. The preprocessing steps are stored inside the fitted Scikit-learn pipeline.

## 📊 Dataset

The supplied dataset contains **10,000 records and 18 columns**.

| Detail | Value |
|---|---:|
| Total records | 10,000 |
| Dataset columns | 18 |
| Target | `can_buy` |
| `can_buy = 0` | 5,034 (50.34%) |
| `can_buy = 1` | 4,966 (49.66%) |
| Missing values in supplied CSV | 0 |
| Duplicate rows in supplied CSV | 0 |

### Main input fields

`age`, `employment_type`, `monthly_income`, `monthly_expenses`, `existing_emi`, `savings`, `dependents`, `product_category`, `product_price`, `down_payment`, `loan_months`, `estimated_monthly_payment`, `disposable_income`, `debt_to_income_ratio` and `savings_after_down_payment`.

The CSV also includes `user_id`, `affordability_score` and the target `can_buy`. The ID and score columns are excluded from model inputs.

## 📈 Results

The metrics below are generated from the included CSV using the repository's reproducible training script, an 80/20 stratified split (`random_state=42`), and 5-fold cross-validation on the training split.

### Cross-validation comparison

| Model | Mean 5-fold CV accuracy |
|---|---:|
| Logistic Regression | **67.44%** |
| Random Forest | 66.98% |

**Selected model: Logistic Regression**

### Held-out test performance

| Metric | Score |
|---|---:|
| Accuracy | **68.45%** |
| Precision | 66.48% |
| Recall | 73.51% |
| F1 score | 69.82% |

These are observed results for the supplied dataset and training configuration. They should not be interpreted as a guarantee of performance on new customer populations or real-world financial decisions. Re-running training may produce different results if the dataset or software versions change.

## 🔁 Retrain the model

The saved Pickle artifact is included so the app can start without training. To reproduce the pipeline and regenerate the model plus evaluation report:

```bash
python src/train.py
```

This creates or updates:

```text
product_affordability_model.pkl
artifacts/metrics.json
```

The training script uses the same 80/20 stratified split, 5-fold accuracy comparison, Logistic Regression and Random Forest pipeline approach described in the notebook. It reloads the saved Pickle and runs a prediction smoke test before it reports success.

> **Pickle compatibility and security:** The supplied model was regenerated under scikit-learn 1.8.0. Use the pinned version in `requirements.txt` when loading it. Only load Pickle files from sources you trust; deserializing an untrusted Pickle file can execute code.

## 🗂️ Repository structure

```text
ML_PROJECT_product_affordability/
├── .github/
│   └── workflows/
│       └── ci.yml
├── .streamlit/
│   └── config.toml
├── artifacts/
│   └── metrics.json
├── assets/
│   └── project-banner.svg
├── docs/
│   └── MODEL_CARD.md
├── src/
│   ├── __init__.py
│   ├── affordability.py
│   └── train.py
├── tests/
│   └── test_affordability.py
├── app.py
├── product_affordability_dataset.csv
├── product_affordability_model.pkl
├── product_affordability_numbered.ipynb
├── requirements.txt
└── README.md
```

## ✅ Project checks

The GitHub Actions workflow runs on pushes and pull requests. It installs the declared dependencies, executes the unit tests, validates the notebook JSON and checks that the Pickle artifact can be loaded.

Run the tests locally:

```bash
python -m pip install pytest
pytest -q
```

The test suite covers input validation, engineered features, model-column ordering and a real prediction from the saved model artifact.

## 👥 Contributors

Academic group project for **Statistical Machine Learning at Bennett University**.

- Raghav Sharma
- Pushkar Bhaitiya
- Vasu Tripathi

The numbered notebook and original CSV are retained as the core academic project materials. The Streamlit app, shared feature-engineering module, reproducible training script and automated checks make the project easier to explore and maintain.

---

<div align="center">
  <sub>Built with Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · Streamlit · Jupyter</sub>
</div>