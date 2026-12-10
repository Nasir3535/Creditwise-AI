"""Train a Random Forest from the project's train.csv and save the complete pipeline."""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from feature_engineering import TARGET_COLUMN, prepare_features

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "train.csv"
MODEL_PATH = ROOT / "credit_model.pkl"


def main():
    data = pd.read_csv(DATA_PATH).drop_duplicates()
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Could not find target {TARGET_COLUMN!r}. CSV columns: {list(data.columns)}")
    data = data.dropna(subset=[TARGET_COLUMN])
    X = prepare_features(data)
    y = data[TARGET_COLUMN].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Imputation is inside the pipeline, so prediction receives identical preprocessing.
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("forest", RandomForestClassifier(
            n_estimators=120, min_samples_leaf=3, class_weight="balanced_subsample",
            random_state=42, n_jobs=-1,
        )),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(f"Rows used: {len(data):,}; target: {TARGET_COLUMN}; features: {list(X.columns)}")
    print(f"Accuracy:  {accuracy_score(y_test, predictions):.4f}")
    print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, predictions, zero_division=0):.4f}")
    print(f"F1-score:  {f1_score(y_test, predictions, zero_division=0):.4f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(confusion_matrix(y_test, predictions))

    # Refit on all rows after reporting holdout metrics for the usable app artifact.
    model.fit(X, y)
    joblib.dump({"model": model, "feature_columns": list(X.columns), "target_column": TARGET_COLUMN}, MODEL_PATH, compress=3)
    print(f"Saved fresh model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
