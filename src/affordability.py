"""Shared feature engineering and validation for the affordability project."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

TARGET_COLUMN = "can_buy"
EXCLUDED_COLUMNS = {"user_id", TARGET_COLUMN, "affordability_score"}

REQUIRED_INPUT_COLUMNS = [
    "age",
    "employment_type",
    "monthly_income",
    "monthly_expenses",
    "existing_emi",
    "savings",
    "dependents",
    "product_category",
    "product_price",
    "down_payment",
    "loan_months",
    "estimated_monthly_payment",
]


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with the four engineered model features added."""
    missing = [column for column in REQUIRED_INPUT_COLUMNS if column not in frame.columns]
    # Training data also contains the already-derived source columns below.
    if missing:
        raise ValueError(f"Missing required input columns: {', '.join(missing)}")

    result = frame.copy()
    income = pd.to_numeric(result["monthly_income"], errors="coerce").replace(0, np.nan)
    price = pd.to_numeric(result["product_price"], errors="coerce").replace(0, np.nan)
    disposable = pd.to_numeric(
        result["disposable_income"] if "disposable_income" in result else (
            result["monthly_income"] - result["monthly_expenses"] - result["existing_emi"]
        ),
        errors="coerce",
    )

    result["disposable_income"] = disposable
    result["price_to_income_ratio"] = result["product_price"] / (income * 12)
    result["emi_to_income_ratio"] = result["existing_emi"] / income
    result["payment_to_disposable_ratio"] = result["estimated_monthly_payment"] / (disposable + 1)
    result["down_payment_pct"] = result["down_payment"] / price
    return result.replace([np.inf, -np.inf], np.nan)


def model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply feature engineering and return the exact model input columns."""
    featured = engineer_features(frame)
    return featured.drop(columns=[c for c in EXCLUDED_COLUMNS if c in featured.columns])


def validate_prediction_input(values: dict[str, Any]) -> list[str]:
    """Return user-facing validation errors; an empty list means valid input."""
    errors: list[str] = []
    required = REQUIRED_INPUT_COLUMNS
    missing = [key for key in required if key not in values]
    if missing:
        return [f"Missing input values: {', '.join(missing)}"]

    income = float(values["monthly_income"])
    expenses = float(values["monthly_expenses"])
    emi = float(values["existing_emi"])
    savings = float(values["savings"])
    price = float(values["product_price"])
    down_payment = float(values["down_payment"])
    payment = float(values["estimated_monthly_payment"])
    loan_months = int(values["loan_months"])

    if income <= 0:
        errors.append("Monthly income must be greater than zero.")
    if price <= 0:
        errors.append("Product price must be greater than zero.")
    if min(expenses, emi, savings, down_payment, payment) < 0:
        errors.append("Expenses, EMI, savings, down payment, and monthly payment cannot be negative.")
    if down_payment > price:
        errors.append("Down payment cannot exceed the product price.")
    if loan_months <= 0:
        errors.append("Loan duration must be at least one month.")
    if income > 0 and expenses + emi >= income:
        errors.append("Monthly expenses plus existing EMI must be lower than monthly income.")
    if payment <= 0:
        errors.append("Estimated monthly payment must be greater than zero.")
    return errors


def build_prediction_frame(values: dict[str, Any], feature_columns: list[str]) -> pd.DataFrame:
    """Build a one-row DataFrame in the exact feature order expected by the model."""
    row = dict(values)
    row["disposable_income"] = (
        float(row["monthly_income"])
        - float(row["monthly_expenses"])
        - float(row["existing_emi"])
    )
    row["debt_to_income_ratio"] = float(row["existing_emi"]) / float(row["monthly_income"])
    row["savings_after_down_payment"] = float(row["savings"]) - float(row["down_payment"])
    frame = engineer_features(pd.DataFrame([row]))
    missing = [column for column in feature_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Model expects unsupported features: {', '.join(missing)}")
    return frame.loc[:, feature_columns]
