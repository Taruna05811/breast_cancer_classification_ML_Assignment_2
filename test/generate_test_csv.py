import os
import sys
import pandas as pd

# ---------------------------------------
# Add project root to Python path
# ---------------------------------------

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

sys.path.append(PROJECT_ROOT)

# Now we can import from models
from models.data_loader import load_data

# ---------------------------------------
# Ensure test folder exists
# ---------------------------------------

os.makedirs(CURRENT_DIR, exist_ok=True)

# ---------------------------------------
# Load dataset
# ---------------------------------------

X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler = load_data()

# Combine features + target
test_df = X_test.copy()
test_df["diagnosis"] = y_test

# Save CSV inside test folder
test_path = os.path.join(CURRENT_DIR, "sample_test_upload.csv")
test_df.to_csv(test_path, index=False)

print(f"Sample test CSV generated at: {test_path}")
