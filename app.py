"""Interactive Streamlit interface for the Product Affordability Predictor."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

from src.affordability import build_prediction_frame, validate_prediction_input

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "product_affordability_model.pkl"
DATA_PATH = ROOT / "product_affordability_dataset.csv"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"

st.set_page_config(
    page_title="Product Affordability Predictor",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px;}
      .hero {padding: 1.7rem 1.9rem; border-radius: 22px; background: linear-gradient(120deg,#101d34 0%,#1f3a5b 65%,#315b75 100%); color: white; margin-bottom: 1.2rem;}
      .hero h1 {font-size: clamp(2rem,4vw,3rem); line-height:1.08; margin:0 0 .6rem 0; color:white;}
      .hero p {font-size:1.02rem; color:#dbe6f0; margin:0; max-width:760px;}
      .eyebrow {text-transform:uppercase; letter-spacing:.14em; font-size:.72rem; font-weight:700; color:#9dc6df; margin-bottom:.65rem;}
      div[data-testid="stMetric"] {background:#f5f7fa; border:1px solid #e5eaf0; padding:1rem 1.1rem; border-radius:16px;}
      .result {padding:1.25rem 1.4rem; border:1px solid #d9e2eb; border-radius:18px; background:#f7fafc;}
      .result h2 {margin:.15rem 0 .4rem 0; font-size:1.55rem;}
      .muted {color:#667085; font-size:.9rem;}
      .section-title {font-size:1.2rem; font-weight:700; margin:.5rem 0 .2rem 0;}
      [data-testid="stForm"] {border:1px solid #e4e9ef; border-radius:18px; padding:1.2rem;}
      footer {visibility:hidden;}
    </style>
    <div class="hero">
      <div class="eyebrow">Statistical Machine Learning · Interactive Demo</div>
      <h1>Can this customer afford it?</h1>
      <p>Explore how income, expenses, savings, existing EMI and product financing details relate to a model's affordability prediction.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading the trained model…")
def load_model_package() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model file is missing. Run \`python src/train.py\` first.")
    with MODEL_PATH.open("rb") as handle:
        return pickle.load(handle)


@st.cache_data
def load_options() -> tuple[list[str], list[str]]:
    if not DATA_PATH.exists():
        raise FileNotFoundError("Dataset is missing from the project folder.")
    data = pd.read_csv(DATA_PATH, usecols=["employment_type", "product_category"])
    return (
        sorted(data["employment_type"].dropna().astype(str).unique().tolist()),
        sorted(data["product_category"].dropna().astype(str).unique().tolist()),
    )


@st.cache_data
def load_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


try:
    package = load_model_package()
    employment_options, category_options = load_options()
except Exception as exc:  # show a useful setup message instead of a blank app
    st.error(f"Project setup issue: {exc}")
    st.code("python -m pip install -r requirements.txt\npython src/train.py\nstreamlit run app.py", language="bash")
    st.stop()

model = package["model"]
feature_columns = package["features"]

with st.sidebar:
    st.markdown("### About this demo")
    st.write("A binary classification model trained to predict \`can_buy\` (1 = can buy, 0 = cannot buy).")
    st.caption(f"Selected model: **{package.get('model_name', 'Trained classifier')}**")
    st.caption(f"Model artifact scikit-learn version: \`{package.get('sklearn_version', 'not recorded')}\`")
    st.divider()
    st.markdown("**Important**")
    st.caption("This is an educational machine-learning demonstration, not financial advice or a credit decision system.")

left, right = st.columns([1.55, 1], gap="large")
with left:
    st.markdown('<div class="section-title">Customer & product details</div>', unsafe_allow_html=True)
    st.caption("Enter the customer's financial position and the product financing terms.")
    with st.form("affordability_form", clear_on_submit=False):
        c1, c2 = st.columns(2)
        with c1:
            age = st.number_input("Age", min_value=18, max_value=100, value=29, step=1)
            employment = st.selectbox("Employment type", employment_options)
            income = st.number_input("Monthly income (₹)", min_value=0, value=60000, step=1000)
            expenses = st.number_input("Monthly expenses (₹)", min_value=0, value=28000, step=1000)
            existing_emi = st.number_input("Existing monthly EMI (₹)", min_value=0, value=3000, step=500)
            savings = st.number_input("Current savings (₹)", min_value=0, value=100000, step=5000)
        with c2:
            dependents = st.number_input("Number of dependents", min_value=0, max_value=20, value=1, step=1)
            category = st.selectbox("Product category", category_options)
            price = st.number_input("Product price (₹)", min_value=0, value=75000, step=1000)
            down_payment = st.number_input("Down payment (₹)", min_value=0, value=15000, step=1000)
            loan_months = st.selectbox("Loan duration", [6, 12, 18, 24, 36, 48, 60], index=3)
            baseline_payment = max(1, round(max(price - down_payment, 0) / loan_months))
            payment = st.number_input(
                "Estimated monthly payment (₹)",
                min_value=0,
                value=int(baseline_payment),
                step=250,
                help="A simple principal/tenure estimate is prefilled. Replace it with the actual estimated instalment when available.",
            )
        submitted = st.form_submit_button("Check affordability", type="primary", use_container_width=True)

    if submitted:
        st.session_state.pop("last_result", None)
        values = {
            "age": age,
            "employment_type": employment,
            "monthly_income": income,
            "monthly_expenses": expenses,
            "existing_emi": existing_emi,
            "savings": savings,
            "dependents": dependents,
            "product_category": category,
            "product_price": price,
            "down_payment": down_payment,
            "loan_months": loan_months,
            "estimated_monthly_payment": payment,
        }
        errors = validate_prediction_input(values)
        if errors:
            for error in errors:
                st.warning(error)
        else:
            try:
                row = build_prediction_frame(values, feature_columns)
                prediction = int(model.predict(row)[0])
                probabilities = model.predict_proba(row)[0]
                classes = [int(value) for value in model.classes_]
                probability_by_class = {label: float(prob) for label, prob in zip(classes, probabilities)}
                can_probability = probability_by_class.get(1, 0.0)
                cannot_probability = probability_by_class.get(0, 0.0)
                st.session_state["last_result"] = {
                    "prediction": prediction,
                    "can_probability": can_probability,
                    "cannot_probability": cannot_probability,
                    "values": values,
                    "disposable_income": income - expenses - existing_emi,
                    "model_name": package.get("model_name", "Selected model"),
                }
            except Exception as exc:
                st.error(f"Prediction could not be completed: {exc}")

with right:
    st.markdown('<div class="section-title">Prediction results</div>', unsafe_allow_html=True)
    st.caption("The result appears here after you submit the form.")
    result = st.session_state.get("last_result")
    if result:
        if result["prediction"] == 1:
            st.success("Model prediction: Can buy")
            st.markdown("### The model predicts this customer can afford the product.")
        else:
            st.warning("Model prediction: Cannot buy")
            st.markdown("### The model predicts this customer cannot afford the product.")
        st.metric("Probability of can buy", f"{result['can_probability'] * 100:.1f}%")
        st.progress(result["can_probability"], text="Can buy probability")
        st.metric("Probability of cannot buy", f"{result['cannot_probability'] * 100:.1f}%")
        st.progress(result["cannot_probability"], text="Cannot buy probability")
        st.divider()
        m1, m2 = st.columns(2)
        m1.metric("Disposable income / month", f"₹{result['disposable_income']:,.0f}")
        m2.metric("Proposed payment / month", f"₹{result['values']['estimated_monthly_payment']:,.0f}")
        with st.expander("Review calculated features"):
            vals = result["values"]
            disposable = result["disposable_income"]
            derived = pd.DataFrame(
                {
                    "Feature": [
                        "Disposable income",
                        "Debt-to-income ratio",
                        "Price-to-annual-income ratio",
                        "Payment-to-disposable-income ratio",
                        "Down-payment percentage",
                        "Savings after down payment",
                    ],
                    "Value": [
                        f"₹{disposable:,.2f}",
                        f"{vals['existing_emi'] / vals['monthly_income']:.3f}",
                        f"{vals['product_price'] / (vals['monthly_income'] * 12):.3f}",
                        f"{vals['estimated_monthly_payment'] / (disposable + 1):.3f}",
                        f"{vals['down_payment'] / vals['product_price']:.1%}",
                        f"₹{vals['savings'] - vals['down_payment']:,.2f}",
                    ],
                }
            )
            st.dataframe(derived, hide_index=True, use_container_width=True)
        st.caption(f"Prediction produced by {result['model_name']}. Probabilities are model outputs, not guarantees.")
    else:
        st.info("Complete the form and select **Check affordability** to see the prediction and class probabilities.")
        st.markdown("**What the model considers**")
        st.markdown(
            "- Income, expenses and existing EMI\n"
            "- Savings, down payment and dependents\n"
            "- Product category, price and loan duration\n"
            "- Estimated payment relative to disposable income"
        )

st.divider()
metrics = load_metrics()
if metrics:
    st.markdown("### Model evaluation snapshot")
    st.caption("Scores below are from the held-out test split generated by the included training script.")
    test = metrics["test_metrics"]
    a, b, c, d = st.columns(4)
    a.metric("Test accuracy", f"{test['accuracy'] * 100:.1f}%")
    b.metric("Precision", f"{test['precision'] * 100:.1f}%")
    c.metric("Recall", f"{test['recall'] * 100:.1f}%")
    d.metric("F1 score", f"{test['f1'] * 100:.1f}%")
    with st.expander("Cross-validation comparison and dataset details"):
        comparison = pd.DataFrame(
            [{"Model": name, "Mean 5-fold CV accuracy": score} for name, score in metrics["cross_validation_accuracy_mean"].items()]
        )
        st.dataframe(comparison, hide_index=True, use_container_width=True)
        st.json(metrics["dataset"])

st.caption("Academic group project · Statistical Machine Learning · Bennett University")
