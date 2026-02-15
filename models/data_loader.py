import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data():

    # Path to store local dataset
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_dir, "breast_cancer_data.csv")

    # If dataset already exists locally → load from disk
    if os.path.exists(dataset_path):
        df = pd.read_csv(dataset_path)
    else:
        # Download from UCI once
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"

        columns = [
            "id", "diagnosis",
            "mean_radius", "mean_texture", "mean_perimeter", "mean_area",
            "mean_smoothness", "mean_compactness", "mean_concavity",
            "mean_concave_points", "mean_symmetry", "mean_fractal_dimension",
            "radius_error", "texture_error", "perimeter_error", "area_error",
            "smoothness_error", "compactness_error", "concavity_error",
            "concave_points_error", "symmetry_error", "fractal_dimension_error",
            "worst_radius", "worst_texture", "worst_perimeter", "worst_area",
            "worst_smoothness", "worst_compactness", "worst_concavity",
            "worst_concave_points", "worst_symmetry", "worst_fractal_dimension"
        ]

        df = pd.read_csv(url, header=None, names=columns)

        df.drop("id", axis=1, inplace=True)
        df["diagnosis"] = df["diagnosis"].map({"M": 0, "B": 1})

        # Force numeric stability
        df = df.astype("float64")

        # Save locally
        df.to_csv(dataset_path, index=False)

    # Split data
    X = df.drop("diagnosis", axis=1)
    y = df["diagnosis"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler
