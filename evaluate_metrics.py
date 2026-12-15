
import os
import glob
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# Load existing saved files (do not train again)
model = joblib.load("models/mlp_model.pkl")
scaler = joblib.load("models/scaler.pkl")
imputer = joblib.load("models/imputer.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")
feature_names = joblib.load("models/feature_names.pkl")

# Load the same processed CSV files
files = glob.glob("data/processed/*.csv")
frames = []

for file in files:
    print("Loading:", os.path.basename(file))
    df = pd.read_csv(file, low_memory=False)

    if len(df) > 20000:
        df = df.sample(n=20000, random_state=42)

    frames.append(df)

if not frames:
    raise FileNotFoundError("No processed CSV files found.")

data = pd.concat(frames, ignore_index=True)

data.columns = data.columns.str.strip()
data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna(subset=["Label"])

# Prepare features and labels
X = data.drop(columns=["Label"])
y = data["Label"].astype(str).str.strip()

X = X.select_dtypes(include=[np.number])
X = X.dropna(axis=1, how="all")

# Match the exact feature order used during training
X = X[feature_names]

# Use the saved preprocessing objects
X = pd.DataFrame(
    imputer.transform(X),
    columns=feature_names
)

y = label_encoder.transform(y)

# Apply the same class filtering
label_counts = pd.Series(y).value_counts()
valid_classes = label_counts[label_counts >= 2].index
mask = np.isin(y, valid_classes)

X = X.loc[mask].reset_index(drop=True)
y = y[mask]

# Recreate the original test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Use the saved scaler and trained model
X_test = scaler.transform(X_test)
predictions = model.predict(X_test)

# Calculate actual evaluation metrics
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(
    y_test, predictions, average="weighted", zero_division=0
)
recall = recall_score(
    y_test, predictions, average="weighted", zero_division=0
)
f1 = f1_score(
    y_test, predictions, average="weighted", zero_division=0
)

print("\n========== MLP MODEL EVALUATION ==========")
print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1-score:  {f1 * 100:.2f}%")

print("\n========== CLASSIFICATION REPORT ==========")

present_labels = np.unique(
    np.concatenate([y_test, predictions])
)

print(classification_report(
    y_test,
    predictions,
    labels=present_labels,
    target_names=label_encoder.inverse_transform(present_labels),
    zero_division=0
))

print("Evaluation completed.")
