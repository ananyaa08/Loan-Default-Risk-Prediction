"""
Trains the loan default XGBoost model using the same pipeline as
Minor_Project_4.ipynb, and saves the artifacts needed to serve it:

  - model.pkl          -> trained XGBClassifier
  - feature_columns.pkl -> exact column order/names after one-hot encoding
                           (needed so inference-time encoding lines up
                           with what the model was trained on)

Run this once, locally, after placing credit_risk_dataset.csv in this folder:
    python train_model.py
"""

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier

DATA_PATH = "credit_risk_dataset.csv"
MODEL_PATH = "model.pkl"
COLUMNS_PATH = "feature_columns.pkl"


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    df.drop_duplicates(inplace=True)

    # Remove unrealistic age / employment length values (same as notebook)
    df = df[df["person_age"] < 100]
    df = df[df["person_emp_length"] < 60]

    # Median-impute missing values
    df["person_emp_length"] = df["person_emp_length"].fillna(df["person_emp_length"].median())
    df["loan_int_rate"] = df["loan_int_rate"].fillna(df["loan_int_rate"].median())

    return df


def main():
    df = load_and_clean(DATA_PATH)

    X = df.drop("loan_status", axis=1)
    y = df["loan_status"]

    # One-hot encode categoricals, same as notebook
    X = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    model = XGBClassifier(random_state=42, eval_metric="logloss")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
    print("Precision:", round(precision_score(y_test, y_pred), 4))
    print("Recall   :", round(recall_score(y_test, y_pred), 4))
    print("F1       :", round(f1_score(y_test, y_pred), 4))

    joblib.dump(model, MODEL_PATH)
    joblib.dump(list(X.columns), COLUMNS_PATH)
    print(f"\nSaved {MODEL_PATH} and {COLUMNS_PATH}")


if __name__ == "__main__":
    main()
