import os
from pathlib import Path
import urllib.request

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_DIR = BASE_DIR / "models"
DB_PATH = BASE_DIR / "mlflow.db"

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "wine-quality/winequality-red.csv"
)
DATA_FILE = DATA_DIR / "winequality-red.csv"


def download_dataset() -> pd.DataFrame:
    """Download the UCI Red Wine Quality dataset and save it locally."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_FILE.exists():
        print(f"Downloading dataset from {DATA_URL} ...")
        urllib.request.urlretrieve(DATA_URL, DATA_FILE)
        print(f"Saved dataset to {DATA_FILE}")
    else:
        print(f"Using existing dataset at {DATA_FILE}")

    df = pd.read_csv(DATA_FILE, sep=";")
    return df


def save_plots(
    y_test: pd.Series,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    model_name: str,
) -> tuple[Path, Path]:
    """Generate and save confusion matrix and ROC curve plots."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Standard (<6)", "Good (>=6)"]).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(f"Confusion Matrix - {model_name}")
    fig.tight_layout()
    cm_path = ARTIFACTS_DIR / f"{model_name}_confusion_matrix.png"
    fig.savefig(cm_path, dpi=120)
    plt.close(fig)

    # ROC Curve
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax, name=model_name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_title(f"ROC Curve - {model_name}")
    fig.tight_layout()
    roc_path = ARTIFACTS_DIR / f"{model_name}_roc_curve.png"
    fig.savefig(roc_path, dpi=120)
    plt.close(fig)

    return cm_path, roc_path


def main() -> None:
    # 1. Load & prepare dataset
    df = download_dataset()
    print(f"Dataset shape: {df.shape}")
    print(f"Missing values: {int(df.isna().sum().sum())}")

    # Binary target: Good wine (quality >= 6) vs Standard wine (quality < 6)
    df["is_good"] = (df["quality"] >= 6).astype(int)
    X = df.drop(columns=["quality", "is_good"])
    y = df["is_good"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 2. Configure MLflow tracking (local SQLite backend + local artifacts)
    tracking_uri = f"sqlite:///{DB_PATH.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = "Wine_Quality_Classification"
    mlflow.set_experiment(experiment_name)
    print(f"MLflow tracking URI: {tracking_uri}")
    print(f"MLflow experiment: {experiment_name}\n")

    train_dataset = mlflow.data.from_pandas(
        pd.concat([X_train, y_train], axis=1),
        source=DATA_URL,
        name="winequality-red-train",
        targets="is_good",
    )

    # 3. Define models to train & compare
    models = {
        "LogisticRegression": (
            LogisticRegression(C=1.0, max_iter=1000, random_state=42),
            {"C": 1.0, "max_iter": 1000},
        ),
        "RandomForest": (
            RandomForestClassifier(
                n_estimators=150, max_depth=10, min_samples_split=4, random_state=42
            ),
            {"n_estimators": 150, "max_depth": 10, "min_samples_split": 4},
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(
                n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42
            ),
            {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 4},
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_roc_auc = -1.0
    best_pipeline = None
    best_model_name = ""

    # 4. Train, evaluate, and log each model to MLflow
    for model_name, (estimator, hyperparams) in models.items():
        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", estimator),
            ]
        )

        with mlflow.start_run(run_name=model_name):
            mlflow.log_input(train_dataset, context="training")

            # Tags
            mlflow.set_tags(
                {
                    "dataset": "UCI Red Wine Quality",
                    "task": "binary_classification",
                    "model_family": model_name,
                }
            )

            # Log parameters
            mlflow.log_params(
                {
                    "model_type": model_name,
                    "test_size": 0.2,
                    "random_state": 42,
                    "n_samples": len(df),
                    "n_features": X.shape[1],
                    **hyperparams,
                }
            )

            # Cross-validation + Fit
            cv_f1 = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="f1")
            pipeline.fit(X_train, y_train)

            # Predictions & Metrics
            y_pred = pipeline.predict(X_test)
            y_proba = pipeline.predict_proba(X_test)[:, 1]

            metrics = {
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision": float(precision_score(y_test, y_pred)),
                "recall": float(recall_score(y_test, y_pred)),
                "f1_score": float(f1_score(y_test, y_pred)),
                "roc_auc": float(roc_auc_score(y_test, y_proba)),
                "cv_f1_mean": float(cv_f1.mean()),
                "cv_f1_std": float(cv_f1.std()),
            }
            mlflow.log_metrics(metrics)

            # Save & log plots and classification report
            cm_path, roc_path = save_plots(y_test, y_pred, y_proba, model_name)
            mlflow.log_artifact(str(cm_path), artifact_path="plots")
            mlflow.log_artifact(str(roc_path), artifact_path="plots")

            report_text = classification_report(
                y_test, y_pred, target_names=["Standard (<6)", "Good (>=6)"]
            )
            report_path = ARTIFACTS_DIR / f"{model_name}_classification_report.txt"
            report_path.write_text(report_text, encoding="utf-8")
            mlflow.log_artifact(str(report_path), artifact_path="reports")

            # Log model with signature & input example
            signature = infer_signature(X_train, pipeline.predict(X_train))
            log_kwargs = {
                "sk_model": pipeline,
                "name": "model",
                "signature": signature,
                "input_example": X_test.iloc[:5],
            }
            if model_name in {"RandomForest", "GradientBoosting"}:
                log_kwargs["skops_trusted_types"] = ["sklearn.tree._tree.Tree"]
            mlflow.sklearn.log_model(**log_kwargs)

            print(
                f"[{model_name}] Accuracy={metrics['accuracy']:.4f} | "
                f"F1={metrics['f1_score']:.4f} | ROC-AUC={metrics['roc_auc']:.4f} | "
                f"CV-F1={metrics['cv_f1_mean']:.4f}"
            )

            if metrics["roc_auc"] > best_roc_auc:
                best_roc_auc = metrics["roc_auc"]
                best_pipeline = pipeline
                best_model_name = model_name

    # Export best model for Streamlit deployment
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(best_pipeline, best_model_path)
    print(f"\nSaved best model ({best_model_name}) to {best_model_path}")

    # 5. Verify recorded runs from MLflow
    runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        order_by=["metrics.roc_auc DESC"],
    )
    print("\n=== MLflow Recorded Runs Summary ===")
    cols = [
        "tags.mlflow.runName",
        "metrics.accuracy",
        "metrics.f1_score",
        "metrics.roc_auc",
        "metrics.cv_f1_mean",
        "status",
    ]
    print(runs[cols].to_string(index=False))


if __name__ == "__main__":
    main()
