from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import AdaBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

APP_TITLE = "AdaBoost Share Predictor"
DATA_PATH = Path(__file__).with_name("OnlineNewsPopularity.csv")
TARGET_COLUMN = "shares"

st.set_page_config(page_title=APP_TITLE, page_icon="📈", layout="wide")


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    return df


@st.cache_resource(show_spinner=False)
def train_model():
    df = load_data()
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' was not found in the dataset.")

    X = df.drop(columns=[TARGET_COLUMN]).select_dtypes(include=[np.number])
    y = df[TARGET_COLUMN]

    if X.empty:
        raise ValueError("No numeric predictor columns were found in the dataset.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = AdaBoostRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "mse": mean_squared_error(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred),
        "r2": r2_score(y_test, y_pred),
    }

    return model, X.columns.tolist(), metrics, df


def preprocess_uploaded_file(uploaded_file, feature_columns: list[str]):
    uploaded_df = pd.read_csv(uploaded_file)
    uploaded_df.columns = uploaded_df.columns.str.strip()

    if TARGET_COLUMN in uploaded_df.columns:
        uploaded_df = uploaded_df.drop(columns=[TARGET_COLUMN])

    uploaded_numeric = uploaded_df.select_dtypes(include=[np.number]).copy()
    missing_columns = [column for column in feature_columns if column not in uploaded_numeric.columns]

    if missing_columns:
        raise ValueError(
            "The uploaded file is missing these numeric columns: "
            + ", ".join(missing_columns)
        )

    return uploaded_numeric[feature_columns], uploaded_df


st.title("AdaBoost Share Predictor")
st.write(
    "Train an AdaBoost regressor on the Online News Popularity dataset and predict article shares."
)

try:
    model, feature_columns, metrics, data = train_model()
except Exception as error:
    st.error(f"Model could not be trained: {error}")
    st.stop()

left, middle, right = st.columns(3)
left.metric("Rows", f"{len(data):,}")
middle.metric("Numeric features", f"{len(feature_columns):,}")
right.metric("Target column", TARGET_COLUMN)

st.subheader("Model performance")
metric_left, metric_middle, metric_right = st.columns(3)
metric_left.metric("MSE", f"{metrics['mse']:.2f}")
metric_middle.metric("MAE", f"{metrics['mae']:.2f}")
metric_right.metric("R2", f"{metrics['r2']:.3f}")

with st.expander("Preview training data"):
    st.dataframe(data.head(10), use_container_width=True)

st.subheader("Predict from a CSV file")
uploaded_file = st.file_uploader(
    "Upload a CSV with the same numeric feature columns as the training data",
    type=["csv"],
)

if uploaded_file is not None:
    try:
        prediction_input, uploaded_preview = preprocess_uploaded_file(
            uploaded_file, feature_columns
        )
        predictions = model.predict(prediction_input)
        result = uploaded_preview.copy()
        result["predicted_shares"] = predictions

        st.success("Predictions generated successfully.")
        st.dataframe(result.head(20), use_container_width=True)

        csv_output = result.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download predictions as CSV",
            data=csv_output,
            file_name="ada_boost_predictions.csv",
            mime="text/csv",
        )
    except Exception as error:
        st.error(f"Unable to generate predictions: {error}")
else:
    st.info(
        "Upload a CSV to generate predictions. The app will keep only numeric columns and align them with the model features."
    )
