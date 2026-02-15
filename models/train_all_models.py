# models/train_all_models.py

import os
import pickle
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

from data_loader import load_data
from logistic_model import train_logistic
from decision_tree_model import train_decision_tree
from knn_model import train_knn
from naive_bayes_model import train_naive_bayes
from random_forest_model import train_random_forest
from xgboost_model import train_xgboost


# ---------------------------------------------------
# Utility Functions
# ---------------------------------------------------

def save_pickle(obj, filepath):
    with open(filepath, "wb") as f:
        pickle.dump(obj, f)


def compute_metrics(model, X, y):
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "auc": float(roc_auc_score(y, y_prob)),
        "precision": float(precision_score(y, y_pred)),
        "recall": float(recall_score(y, y_pred)),
        "f1": float(f1_score(y, y_pred)),
        "mcc": float(matthews_corrcoef(y, y_pred)),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist()
    }


# ---------------------------------------------------
# Main Training Pipeline
# ---------------------------------------------------

def main():

    # Ensure directory exists
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, "trained_models")
    os.makedirs(model_dir, exist_ok=True)

    # Load data
    X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler = load_data()

    # ----------------------------
    # Train Models
    # ----------------------------

    logistic = train_logistic(X_train_scaled, y_train)
    decision_tree = train_decision_tree(X_train, y_train)
    knn = train_knn(X_train_scaled, y_train)
    naive_bayes = train_naive_bayes(X_train, y_train)
    random_forest = train_random_forest(X_train, y_train)
    xgboost = train_xgboost(X_train, y_train)

    # ----------------------------
    # Save Models
    # ----------------------------

    save_pickle(logistic, os.path.join(model_dir, "logistic_model.pkl"))
    save_pickle(decision_tree, os.path.join(model_dir, "decision_tree_model.pkl"))
    save_pickle(knn, os.path.join(model_dir, "knn_model.pkl"))
    save_pickle(naive_bayes, os.path.join(model_dir, "naive_bayes_model.pkl"))
    save_pickle(random_forest, os.path.join(model_dir, "random_forest_model.pkl"))
    save_pickle(xgboost, os.path.join(model_dir, "xgboost_model.pkl"))
    save_pickle(scaler, os.path.join(model_dir, "scaler.pkl"))

    # ----------------------------
    # Compute Default Test Metrics
    # ----------------------------

    default_metrics = {
        "Logistic Regression": compute_metrics(logistic, X_test_scaled, y_test),
        "Decision Tree": compute_metrics(decision_tree, X_test, y_test),
        "KNN": compute_metrics(knn, X_test_scaled, y_test),
        "Naive Bayes": compute_metrics(naive_bayes, X_test, y_test),
        "Random Forest": compute_metrics(random_forest, X_test, y_test),
        "XGBoost": compute_metrics(xgboost, X_test, y_test),
    }

    with open(os.path.join(model_dir, "default_metrics.json"), "w") as f:
        json.dump(default_metrics, f, indent=4)

    print("All models trained and saved successfully!")
    print("Default test metrics saved!")


if __name__ == "__main__":
    main()
