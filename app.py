import streamlit as st
import pickle
import pandas as pd
import json

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix
)

# ---------------------------------------------------
# Page Configuration
# ---------------------------------------------------

st.set_page_config(page_title="Breast Cancer Classification App")
st.title("Breast Cancer Classification Model Comparison")
st.write("Dataset: UCI Breast Cancer Wisconsin (Diagnostic)")

# ---------------------------------------------------
# Paths
# ---------------------------------------------------

MODEL_PATH = "models/trained_models/"

def load_pickle(filename):
    with open(MODEL_PATH + filename, "rb") as f:
        return pickle.load(f)

# ---------------------------------------------------
# Load Models & Stored Metrics
# ---------------------------------------------------

models = {
    "Logistic Regression": load_pickle("logistic_model.pkl"),
    "Decision Tree": load_pickle("decision_tree_model.pkl"),
    "KNN": load_pickle("knn_model.pkl"),
    "Naive Bayes": load_pickle("naive_bayes_model.pkl"),
    "Random Forest": load_pickle("random_forest_model.pkl"),
    "XGBoost": load_pickle("xgboost_model.pkl")
}

scaler = load_pickle("scaler.pkl")

with open(MODEL_PATH + "default_metrics.json", "r") as f:
    default_metrics = json.load(f)

# ---------------------------------------------------
# UI Components
# ---------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload Test Dataset (CSV format)",
    type=["csv"]
)

model_choice = st.selectbox(
    "Select Classification Model",
    list(models.keys())
)

evaluate = st.button("Evaluate Model")

# ---------------------------------------------------
# Evaluation Logic
# ---------------------------------------------------

if evaluate:

    # --------------------------
    # Case 1: No Uploaded File
    # --------------------------

    if uploaded_file is None:

        st.warning("No file uploaded. Showing precomputed results on internal test dataset.")
        metrics = default_metrics[model_choice]

    # --------------------------
    # Case 2: Uploaded File
    # --------------------------

    else:

        test_data = pd.read_csv(uploaded_file)

        if "diagnosis" not in test_data.columns:
            st.error("Uploaded CSV must contain a 'diagnosis' column.")
            st.stop()

        y_test = test_data["diagnosis"]
        X_test = test_data.drop("diagnosis", axis=1)

        model = models[model_choice]

        if model_choice in ["Logistic Regression", "KNN"]:
            X_eval = scaler.transform(X_test)
        else:
            X_eval = X_test

        y_pred = model.predict(X_eval)
        y_prob = model.predict_proba(X_eval)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "auc": roc_auc_score(y_test, y_prob),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "mcc": matthews_corrcoef(y_test, y_pred),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
        }

    # ---------------------------------------------------
    # Display Metrics
    # ---------------------------------------------------

    st.subheader("Evaluation Metrics")

    st.write("Accuracy:", round(metrics["accuracy"], 4))
    st.write("AUC Score:", round(metrics["auc"], 4))
    st.write("Precision:", round(metrics["precision"], 4))
    st.write("Recall:", round(metrics["recall"], 4))
    st.write("F1 Score:", round(metrics["f1"], 4))
    st.write("Matthews Correlation Coefficient:", round(metrics["mcc"], 4))

    # ---------------------------------------------------
    # Display Confusion Matrix
    # ---------------------------------------------------

    st.subheader("Confusion Matrix")

    cm = metrics["confusion_matrix"]

    cm_df = pd.DataFrame(
        cm,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    )

    st.table(cm_df)

else:
    st.info("Select a model and click 'Evaluate Model' to view results.")
