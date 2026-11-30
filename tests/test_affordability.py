from pathlib import Path
import pickle
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from affordability import build_prediction_frame, engineer_features, validate_prediction_input


def sample_values():
    return {
        "age": 29,
        "employment_type": "Salaried",
        "monthly_income": 60000,
        "monthly_expenses": 28000,
        "existing_emi": 3000,
        "savings": 100000,
        "dependents": 1,
        "product_category": "Laptop",
        "product_price": 75000,
        "down_payment": 15000,
        "loan_months": 24,
        "estimated_monthly_payment": 3000,
    }


def test_validation_accepts_a_reasonable_sample():
    assert validate_prediction_input(sample_values()) == []


def test_validation_rejects_down_payment_above_price():
    values = sample_values()
    values["down_payment"] = 80000
    assert any("cannot exceed" in error for error in validate_prediction_input(values))


def test_feature_engineering_adds_expected_columns():
    values = sample_values()
    frame = pd.DataFrame([values])
    result = engineer_features(frame)
    assert {"price_to_income_ratio", "emi_to_income_ratio", "payment_to_disposable_ratio", "down_payment_pct"}.issubset(result.columns)
    assert result.loc[0, "disposable_income"] == 29000


def test_prediction_frame_respects_model_feature_order():
    values = sample_values()
    columns = [
        "age", "employment_type", "monthly_income", "monthly_expenses", "existing_emi",
        "savings", "dependents", "product_category", "product_price", "down_payment",
        "loan_months", "estimated_monthly_payment", "disposable_income",
        "debt_to_income_ratio", "savings_after_down_payment", "price_to_income_ratio",
        "emi_to_income_ratio", "payment_to_disposable_ratio", "down_payment_pct",
    ]
    result = build_prediction_frame(values, columns)
    assert result.columns.tolist() == columns
    assert result.shape == (1, len(columns))


def test_saved_model_artifact_loads_and_predicts():
    model_path = ROOT / "product_affordability_model.pkl"
    with model_path.open("rb") as handle:
        package = pickle.load(handle)

    row = build_prediction_frame(sample_values(), package["features"])
    prediction = package["model"].predict(row)
    probabilities = package["model"].predict_proba(row)[0]

    assert int(prediction[0]) in {0, 1}
    assert abs(float(probabilities.sum()) - 1.0) < 1e-8
