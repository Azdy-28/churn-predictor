import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = ["Contract", "InternetService", "TechSupport", "PaymentMethod"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data():
    dataset = fetch_openml(data_id=42178, as_frame=True, parser="auto")
    df = dataset.frame.copy()

    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str).str.strip().str.strip("'\"")

    y = df["Churn"].astype(str).str.strip().str.lower().isin(["yes", "1", "true"]).astype(int)
    X = df[ALL_FEATURES]
    return X, y


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def main():
    print("Loading dataset...")
    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    results = {}
    best_model_name = None
    best_auc = -1.0
    best_pipeline = None
    feature_importances = {}

    for name, clf in models.items():
        print(f"Training {name}...")
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", clf),
            ]
        )
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        auc = float(roc_auc_score(y_test, y_prob))
        results[name] = {
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision": round(float(precision_score(y_test, y_pred)), 4),
            "Recall": round(float(recall_score(y_test, y_pred)), 4),
            "F1-Score": round(float(f1_score(y_test, y_pred)), 4),
            "ROC-AUC": round(auc, 4),
            "Confusion_Matrix": confusion_matrix(y_test, y_pred).tolist(),
        }

        if name == "Random Forest":
            feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
            importances = pipeline.named_steps["classifier"].feature_importances_
            pairs = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:10]
            feature_importances = {
                k.replace("num__", "").replace("cat__", ""): round(float(v), 4)
                for k, v in pairs
            }

        if auc > best_auc:
            best_auc = auc
            best_model_name = name
            best_pipeline = pipeline

    joblib.dump(best_pipeline, "churn_model.joblib")

    metadata = {
        "best_model": best_model_name,
        "dataset_rows": int(len(X)),
        "churn_rate_percent": round(float(y.mean() * 100), 2),
        "results": results,
        "top_features": feature_importances,
    }

    with open("metrics.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Done. Best model: {best_model_name} (ROC-AUC: {best_auc:.4f})")
    print("Saved churn_model.joblib and metrics.json")


if __name__ == "__main__":
    main()