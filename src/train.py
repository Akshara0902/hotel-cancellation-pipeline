import os
import time
import joblib
import pandas as pd
import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline

from pipeline import build_preprocessor, load_and_split

MODEL_PATH = "models/best_model.pkl"
COMPARISON_PATH = "models/model_comparison.csv"


def get_models():
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, max_depth=20, n_jobs=-1, random_state=42),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            eval_metric="logloss", random_state=42)
    except ImportError:
        print("XGBoost not installed, skipping it.")
    return models


def main():
    X_train, X_test, y_train, y_test = load_and_split()
    print("Training rows:", len(X_train), "| Testing rows:", len(X_test), "\n")

    os.makedirs("models", exist_ok=True)
    mlflow.set_experiment("hotel-cancellation")

    results = []
    best_score, best_name, best_pipe = -1, None, None

    for name, model in get_models().items():
        print("Training", name, "...")
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])

        with mlflow.start_run(run_name=name):
            start = time.time()
            pipe.fit(X_train, y_train)
            seconds = time.time() - start

            pred = pipe.predict(X_test)
            prob = pipe.predict_proba(X_test)[:, 1]
            metrics = {
                "accuracy": accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred),
                "recall": recall_score(y_test, pred),
                "f1": f1_score(y_test, pred),
                "roc_auc": roc_auc_score(y_test, prob),
            }

            mlflow.log_param("model_name", name)
            for k, v in model.get_params().items():
                if isinstance(v, (int, float, str, bool)) or v is None:
                    mlflow.log_param(k, v)
            mlflow.log_metrics(metrics)
            mlflow.log_metric("train_seconds", seconds)

        print("  ", {k: round(v, 3) for k, v in metrics.items()},
              f"({seconds:.0f}s)\n")
        results.append({"model": name, **{k: round(v, 4) for k, v in metrics.items()}})

        if metrics["f1"] > best_score:
            best_score, best_name, best_pipe = metrics["f1"], name, pipe

    table = pd.DataFrame(results)
    table.to_csv(COMPARISON_PATH, index=False)
    print("MODEL COMPARISON")
    print(table.to_string(index=False))

    joblib.dump(best_pipe, MODEL_PATH)
    print(f"\nBest model: {best_name} (F1 = {best_score:.3f})")
    print("Saved to", MODEL_PATH)
    print("Comparison table saved to", COMPARISON_PATH)


if __name__ == "__main__":
    main()