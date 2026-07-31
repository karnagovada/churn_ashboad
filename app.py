"""
Web dashboard for the Customer Churn Prediction mini-project (SRS section 3.3).

Run with:  python app.py
Then open: http://127.0.0.1:5000
"""
import base64
import io

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")  # no display needed, we only render PNGs
import matplotlib.pyplot as plt
from flask import Flask, render_template, request

app = Flask(__name__)

MODEL_PATH = "model.pkl"
SAMPLE_DATA_PATH = "data/dataset.csv"
bundle = joblib.load(MODEL_PATH)
pipeline = bundle["pipeline"]
metadata = bundle["metadata"]

NUMERIC_FEATURES = metadata["numeric_features"]
CATEGORICAL_FEATURES = metadata["categorical_features"]
CONTRACT_OPTIONS = ["Month-to-month", "One year", "Two year"]


def clean_input_df(df: pd.DataFrame) -> pd.DataFrame:
    """Same light cleaning as training: fill missing numerics with median,
    fill missing categoricals with the most common value."""
    df = df.copy()
    for col in NUMERIC_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_FEATURES:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])
    return df


def make_churn_chart(pred_labels: pd.Series) -> str:
    """Bar chart of predicted churn counts, returned as a base64 PNG string."""
    counts = pred_labels.value_counts().reindex(["No", "Yes"], fill_value=0)
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.bar(counts.index, counts.values, color=["#4C9A2A", "#D9534F"])
    ax.set_title("Predicted Churn Counts")
    ax.set_ylabel("Number of customers")
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


@app.route("/", methods=["GET"])
def home():
    return render_template(
        "index.html",
        accuracy=metadata["accuracy"],
        n_train=metadata["n_train"],
        n_test=metadata["n_test"],
        contract_options=CONTRACT_OPTIONS,
    )


@app.route("/predict_batch", methods=["POST"])
def predict_batch():
    data_source = request.form.get("data_source", "upload")
    file = request.files.get("csv_file")
    error = None
    table_html = None
    chart_b64 = None

    if data_source == "sample":
        df_or_error = None
        try:
            df_or_error = pd.read_csv(SAMPLE_DATA_PATH)
        except Exception as exc:
            error = f"Could not load the sample dataset: {exc}"
        source_df = df_or_error
    elif not file or file.filename == "":
        error = "Please choose a CSV file to upload, or pick the sample dataset instead."
        source_df = None
    else:
        try:
            source_df = pd.read_csv(file)
        except Exception as exc:
            error = f"Could not process that file: {exc}"
            source_df = None

    if source_df is not None and error is None:
        try:
            df = source_df
            missing_cols = [
                c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if c not in df.columns
            ]
            if missing_cols:
                error = f"CSV is missing required column(s): {', '.join(missing_cols)}"
            else:
                clean_df = clean_input_df(df)
                X = clean_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
                preds = pipeline.predict(X)
                pred_labels = pd.Series(preds).map({0: "No", 1: "Yes"})

                # Display the cleaned values (so a viewer never sees a raw
                # "NaN" cell) rather than the untouched upload.
                result_df = clean_df.copy()
                result_df["predicted_churn"] = pred_labels.values

                chart_b64 = make_churn_chart(pred_labels)
                table_html = result_df.fillna("—").to_html(
                    index=False, classes="result-table", border=0
                )
        except Exception as exc:  # keep the beginner dashboard resilient
            error = f"Could not process that file: {exc}"

    return render_template(
        "index.html",
        accuracy=metadata["accuracy"],
        n_train=metadata["n_train"],
        n_test=metadata["n_test"],
        contract_options=CONTRACT_OPTIONS,
        batch_error=error,
        table_html=table_html,
        chart_b64=chart_b64,
    )


@app.route("/predict_single", methods=["POST"])
def predict_single():
    single_result = None
    single_error = None
    try:
        age = float(request.form["age"])
        tenure_months = float(request.form["tenure_months"])
        monthly_charges = float(request.form["monthly_charges"])
        contract_type = request.form["contract_type"]

        row = pd.DataFrame(
            [{
                "age": age,
                "tenure_months": tenure_months,
                "monthly_charges": monthly_charges,
                "contract_type": contract_type,
            }]
        )
        pred = pipeline.predict(row)[0]
        proba = pipeline.predict_proba(row)[0][1]
        single_result = {
            "label": "Yes" if pred == 1 else "No",
            "probability": round(float(proba) * 100, 1),
        }
    except Exception as exc:
        single_error = f"Could not make a prediction: {exc}"

    return render_template(
        "index.html",
        accuracy=metadata["accuracy"],
        n_train=metadata["n_train"],
        n_test=metadata["n_test"],
        contract_options=CONTRACT_OPTIONS,
        single_result=single_result,
        single_error=single_error,
        form_values=request.form,
    )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
