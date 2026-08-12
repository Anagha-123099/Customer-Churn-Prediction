"""
train.py
--------
Trains a Logistic Regression model to predict customer churn.

This script:
1. Loads the dataset (from Kaggle via kagglehub, or a local CSV as fallback).
2. Cleans the data and encodes categorical columns.
3. Splits the data into train/test sets and scales the features.
4. Trains a Logistic Regression model.
5. Prints evaluation metrics (accuracy, classification report, confusion matrix).
6. Saves the trained model, scaler, and encoders to the "models" folder
   so that app.py can load them later and make predictions.

Run this once before running the Streamlit app:
    python train.py
"""

import os
import joblib
import pandas as pd

# Folder where this script lives — we always save the "models" folder here,
# right next to train.py, no matter where you run the script from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ---------------------------------------------------------
# 1. Load the Dataset
# ---------------------------------------------------------
FILENAME = "customer_churn_dataset-training-master.csv"

try:
    import kagglehub
    path = kagglehub.dataset_download("muhammadshahidazeem/customer-churn-dataset")
    full_file_path = f"{path}/{FILENAME}"
    df = pd.read_csv(full_file_path)
    print("Loaded dataset via kagglehub.")
except Exception as e:
    print("kagglehub download failed, trying local file instead. Error was:", e)
    df = pd.read_csv(FILENAME)
    print("Loaded dataset from local file.")

print("Dataset shape:", df.shape)


# ---------------------------------------------------------
# 2. Clean & Prepare the Data
# ---------------------------------------------------------
if "CustomerID" in df.columns:
    df = df.drop(columns=["CustomerID"])

df = df.dropna()

categorical_cols = ["Gender", "Subscription Type", "Contract Length"]

# Keep a separate LabelEncoder per column so app.py can use the exact
# same category -> number mapping that was used during training.
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

print("Data cleaned and categorical columns encoded.")


# ---------------------------------------------------------
# 3. Split Features & Target
# ---------------------------------------------------------
X = df.drop("Churn", axis=1)
y = df["Churn"]

print("Input Features:", list(X.columns))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# ---------------------------------------------------------
# 4. Scale the Features
# ---------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ---------------------------------------------------------
# 5. Train the Model
# ---------------------------------------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)
print("Model training completed!")


# ---------------------------------------------------------
# 6. Evaluate the Model
# ---------------------------------------------------------
y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ---------------------------------------------------------
# 7. Save the Model, Scaler, and Encoders
# ---------------------------------------------------------
# app.py will load these files instead of retraining every time.
# This creates a "models" folder right next to train.py (if it doesn't
# already exist) and saves all .pkl files inside it.
os.makedirs(MODELS_DIR, exist_ok=True)

joblib.dump(model, os.path.join(MODELS_DIR, "churn_model.pkl"))
joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
joblib.dump(encoders, os.path.join(MODELS_DIR, "encoders.pkl"))
joblib.dump(list(X.columns), os.path.join(MODELS_DIR, "feature_columns.pkl"))

print(f"\nSaved model, scaler, encoders, and feature column order to: {MODELS_DIR}")
