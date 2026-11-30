from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"
DATA_PATH = BASE_DIR / "data" / "winequality-red.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

st.set_page_config(
    page_title="Wine Quality Predictor | MLflow",
    page_icon="🍷",
    layout="wide",
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, sep=";")


FEATURE_INFO = {
    "fixed acidity": (4.6, 15.9, 8.3, 0.1),
    "volatile acidity": (0.12, 1.58, 0.52, 0.01),
    "citric acid": (0.0, 1.0, 0.27, 0.01),
    "residual sugar": (0.9, 15.5, 2.5, 0.1),
    "chlorides": (0.012, 0.611, 0.087, 0.001),
    "free sulfur dioxide": (1.0, 72.0, 15.0, 1.0),
    "total sulfur dioxide": (6.0, 289.0, 46.0, 1.0),
    "density": (0.9900, 1.0037, 0.9967, 0.0001),
    "pH": (2.74, 4.01, 3.31, 0.01),
    "sulphates": (0.33, 2.0, 0.66, 0.01),
    "alcohol": (8.4, 14.9, 10.4, 0.1),
}

PRESETS = {
    "Good Wine Sample (Quality 7)": {
        "fixed acidity": 7.8,
        "volatile acidity": 0.34,
        "citric acid": 0.37,
        "residual sugar": 2.0,
        "chlorides": 0.072,
        "free sulfur dioxide": 18.0,
        "total sulfur dioxide": 38.0,
        "density": 0.9955,
        "pH": 3.28,
        "sulphates": 0.78,
        "alcohol": 12.1,
    },
    "Standard Wine Sample (Quality 5)": {
        "fixed acidity": 7.4,
        "volatile acidity": 0.70,
        "citric acid": 0.00,
        "residual sugar": 1.9,
        "chlorides": 0.076,
        "free sulfur dioxide": 11.0,
        "total sulfur dioxide": 34.0,
        "density": 0.9978,
        "pH": 3.51,
        "sulphates": 0.56,
        "alcohol": 9.4,
    },
}

MODEL_METRICS = pd.DataFrame(
    [
        {
            "Model": "RandomForest (Deployed)",
            "Accuracy": 0.7938,
            "F1-Score": 0.8059,
            "ROC-AUC": 0.8837,
            "5-Fold CV F1": 0.8133,
        },
        {
            "Model": "GradientBoosting",
            "Accuracy": 0.7781,
            "F1-Score": 0.7815,
            "ROC-AUC": 0.8735,
            "5-Fold CV F1": 0.7931,
        },
        {
            "Model": "LogisticRegression",
            "Accuracy": 0.7406,
            "F1-Score": 0.7522,
            "ROC-AUC": 0.8242,
            "5-Fold CV F1": 0.7605,
        },
    ]
)

st.title("🍷 Wine Quality Classification App")
st.caption(
    "Trained on the UCI Red Wine Quality dataset & tracked with MLflow (`Wine_Quality_Classification`)."
)

tab_predict, tab_mlflow, tab_data = st.tabs(
    ["🔮 Live Prediction", "📊 MLflow Model Comparison", "📁 Dataset Explorer"]
)

with tab_predict:
    model = load_model()

    preset_choice = st.radio(
        "Quick preset (optional):",
        ["Custom", *PRESETS.keys()],
        horizontal=True,
    )
    defaults = PRESETS.get(preset_choice, {})

    st.subheader("Physicochemical Features")
    cols = st.columns(3)
    user_input = {}
    for idx, (feat, (min_v, max_v, default_v, step_v)) in enumerate(
        FEATURE_INFO.items()
    ):
        val = defaults.get(feat, default_v)
        with cols[idx % 3]:
            user_input[feat] = st.slider(
                feat,
                min_value=float(min_v),
                max_value=float(max_v),
                value=float(val),
                step=float(step_v),
            )

    input_df = pd.DataFrame([user_input])
    proba = float(model.predict_proba(input_df)[0, 1])
    pred = int(model.predict(input_df)[0])

    st.divider()
    res_col1, res_col2 = st.columns(2)
    with res_col1:
        if pred == 1:
            st.success("### Prediction: Good Quality Wine (Quality >= 6)")
        else:
            st.warning("### Prediction: Standard Quality Wine (Quality < 6)")
    with res_col2:
        st.metric("Confidence (Good Wine Probability)", f"{proba * 100:.1f}%")
        st.progress(proba)

with tab_mlflow:
    st.subheader("Tracked MLflow Runs (`Wine_Quality_Classification`)")
    st.dataframe(
        MODEL_METRICS.style.format(
            {
                "Accuracy": "{:.2%}",
                "F1-Score": "{:.4f}",
                "ROC-AUC": "{:.4f}",
                "5-Fold CV F1": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    selected_model = st.selectbox(
        "Inspect model evaluation artifacts:",
        ["RandomForest", "GradientBoosting", "LogisticRegression"],
    )
    img_col1, img_col2 = st.columns(2)
    cm_img = ARTIFACTS_DIR / f"{selected_model}_confusion_matrix.png"
    roc_img = ARTIFACTS_DIR / f"{selected_model}_roc_curve.png"
    report_file = ARTIFACTS_DIR / f"{selected_model}_classification_report.txt"

    with img_col1:
        if cm_img.exists():
            st.image(str(cm_img), caption=f"{selected_model} Confusion Matrix")
    with img_col2:
        if roc_img.exists():
            st.image(str(roc_img), caption=f"{selected_model} ROC Curve")

    if report_file.exists():
        with st.expander("Classification Report"):
            st.code(report_file.read_text(encoding="utf-8"))

with tab_data:
    df = load_data()
    st.subheader("UCI Red Wine Quality Dataset")
    m1, m2, m3 = st.columns(3)
    m1.metric("Rows", f"{len(df):,}")
    m2.metric("Features", f"{df.shape[1] - 1}")
    m3.metric("Good Wines (>= 6)", f"{int((df['quality'] >= 6).sum()):,}")

    st.bar_chart(df["quality"].value_counts().sort_index())
    st.dataframe(df.head(50), use_container_width=True)
