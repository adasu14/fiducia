"""Train models for Fiducia

Usage: python src/train.py --n 6000 --seed 7
"""
import argparse
import os
import json
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

from src.synth_data import generate
from src.features import prepare_X, feature_columns
from src.utils import save_model, save_json


def train_model(X_train, y_train, seed=0):
    try:
        import xgboost as xgb
        model = xgb.XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=seed, n_estimators=100)
        model.fit(X_train, y_train)
        backend = "xgboost"
    except Exception:
        model = LogisticRegression(max_iter=1000, solver="lbfgs")
        model.fit(X_train, y_train)
        backend = "logistic"
    return model, backend


def best_threshold(y_true, y_score):
    fpr, tpr, thr = roc_curve(y_true, y_score)
    j = tpr - fpr
    idx = np.argmax(j)
    return float(thr[idx])


def run(n=6000, seed=7):
    print(f"Generating synthetic data n={n} seed={seed}")
    df = generate(n=n, seed=seed, save=True)

    os.makedirs("artifacts", exist_ok=True)
    df.to_csv(os.path.join("artifacts", f"training_data_n{n}_seed{seed}.csv"), index=False)

    X = prepare_X(df)
    y_suit = df["y_suitability"]
    y_churn = df["y_churn_90d"]

    X_train, X_test, y_suit_train, y_suit_test, y_churn_train, y_churn_test = train_test_split(
        X, y_suit, y_churn, test_size=0.2, random_state=seed
    )

    artifacts = {}

    print("Training suitability model...")
    model_suit, backend_suit = train_model(X_train, y_suit_train, seed=seed)
    try:
        y_suit_score = model_suit.predict_proba(X_test)[:, 1]
    except Exception:
        y_suit_score = model_suit.decision_function(X_test)
    auc_suit = float(roc_auc_score(y_suit_test, y_suit_score))
    thr_suit = best_threshold(y_suit_test.values, y_suit_score)
    save_model(model_suit, os.path.join("artifacts", "model_suitability.joblib"))
    artifacts["suitability"] = {"backend": backend_suit, "auc": auc_suit, "threshold": thr_suit}

    print("Training churn model...")
    model_churn, backend_churn = train_model(X_train, y_churn_train, seed=seed + 1)
    try:
        y_churn_score = model_churn.predict_proba(X_test)[:, 1]
    except Exception:
        y_churn_score = model_churn.decision_function(X_test)
    auc_churn = float(roc_auc_score(y_churn_test, y_churn_score))
    thr_churn = best_threshold(y_churn_test.values, y_churn_score)
    save_model(model_churn, os.path.join("artifacts", "model_churn.joblib"))
    artifacts["churn"] = {"backend": backend_churn, "auc": auc_churn, "threshold": thr_churn}

    features = feature_columns()
    save_json({"features": features}, os.path.join("artifacts", "features.json"))

    metrics = {
        "suitability": {"auc": auc_suit, "threshold": thr_suit},
        "churn": {"auc": auc_churn, "threshold": thr_churn},
    }
    save_json(metrics, os.path.join("artifacts", "metrics.json"))

    print("Training complete. Artifacts saved to ./artifacts/")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()
    run(n=args.n, seed=args.seed)
