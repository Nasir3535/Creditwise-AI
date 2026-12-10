"""Small shared preprocessing functions for training and prediction."""

import pandas as pd

TARGET_COLUMN = "SeriousDlqin2yrs"
ID_COLUMN = "Id"


def prepare_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop the label and row identifier; leave imputation to the saved pipeline."""
    return frame.drop(columns=[TARGET_COLUMN, ID_COLUMN], errors="ignore").copy()


def financial_indicators(row: dict) -> dict:
    """Calculate simple indicators using fields in the supplied training data."""
    income = float(row.get("MonthlyIncome", 0) or 0)
    debt_ratio = float(row.get("DebtRatio", 0) or 0)
    late = sum(float(row.get(column, 0) or 0) for column in (
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60-89DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
    ))
    return {
        "Estimated monthly debt": income * debt_ratio,
        "Debt ratio": debt_ratio,
        "Revolving utilization": float(row.get("RevolvingUtilizationOfUnsecuredLines", 0) or 0),
        "Past-due events": late,
        "Open credit lines": int(row.get("NumberOfOpenCreditLinesAndLoans", 0) or 0),
    }
