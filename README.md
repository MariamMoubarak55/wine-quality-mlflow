# Wine Quality Classification with MLflow

An end-to-end machine learning classification pipeline using the **UCI Red Wine Quality** dataset, comparing three `scikit-learn` models and tracking parameters, metrics, artifacts, and models with **MLflow**.

## Dataset

- **Source:** [UCI Machine Learning Repository — Red Wine Quality](https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv)
- **Size:** 1,599 samples, 11 physicochemical features, 0 missing values
- **Task:** Binary classification — Good Wine (`quality >= 6`) vs. Standard Wine (`quality < 6`)
- **Split:** 80/20 stratified train/test split with `StandardScaler` inside a `scikit-learn` `Pipeline`

## Experiment Results (`Wine_Quality_Classification`)

| Model | Accuracy | F1-Score | ROC-AUC | 5-Fold CV F1 |
| :--- | :---: | :---: | :---: | :---: |
| **RandomForest** | **79.38%** | **0.8059** | **0.8837** | **0.8133** |
| GradientBoosting | 77.81% | 0.7815 | 0.8735 | 0.7931 |
| LogisticRegression | 74.06% | 0.7522 | 0.8242 | 0.7605 |

### Best Model Evaluation Plots (RandomForest)

| Confusion Matrix | ROC Curve |
| :---: | :---: |
| ![RandomForest Confusion Matrix](artifacts/RandomForest_confusion_matrix.png) | ![RandomForest ROC Curve](artifacts/RandomForest_roc_curve.png) |

## What Is Logged to MLflow

For every run, `train_mlflow.py` records:
- **Dataset:** Training dataset metadata via `mlflow.log_input`
- **Parameters:** Model family, hyperparameters, split ratio, dataset dimensions
- **Metrics:** `accuracy`, `precision`, `recall`, `f1_score`, `roc_auc`, `cv_f1_mean`, `cv_f1_std`
- **Artifacts:** Confusion matrix plot, ROC curve plot, and classification report
- **Model:** Full `scikit-learn` Pipeline with inferred signature and input example

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset, train models, and log runs to MLflow
python train_mlflow.py

# 3. Launch MLflow UI
mlflow ui --backend-store-uri "sqlite:///mlflow.db"

# 4. Run the interactive Streamlit web app locally
streamlit run app.py
```

## Deploy Live on Streamlit Community Cloud

Click the button below to publish the interactive app live for free:

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=MariamMoubarak55/wine-quality-mlflow&branch=main&mainModule=app.py)

Then open `http://127.0.0.1:5000` (for MLflow UI) or `http://localhost:8501` (for Streamlit) in your browser.
