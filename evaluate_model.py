
import glob
import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Load original saved model files
model = joblib.load("models/mlp_model.pkl")
scaler = joblib.load("models/scaler.pkl")
imputer = joblib.load("models/imputer.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")
feature_names = joblib.load("models/feature_names.pkl")

# Load processed CSV files
files = sorted(glob.glob("data/processed/*.csv"))
frames = []

for file in files:
    print("Loading:", os.path.basename(file))

    df = pd.read_csv(file, low_memory=False)

    if len(df) > 20000:
        df = df.sample(n=20000, random_state=42)

    frames.append(df)

data = pd.concat(frames, ignore_index=True)

print("Dataset shape:", data.shape)

# Reproduce original preprocessing
data.columns = data.columns.str.strip()
data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna(subset=["Label"])

X = data.drop(columns=["Label"])
y = data["Label"].astype(str).str.strip()

X = X.select_dtypes(include=[np.number])
X = X.dropna(axis=1, how="all")

# Match saved model features
X = X.reindex(columns=feature_names)

X = pd.DataFrame(
    imputer.transform(X),
    columns=feature_names
)

# Encode labels using saved encoder
known_labels = set(label_encoder.classes_)
mask = y.isin(known_labels)

X = X.loc[mask].reset_index(drop=True)
y = y.loc[mask].reset_index(drop=True)

y = label_encoder.transform(y)

# Remove classes with fewer than 2 records
counts = pd.Series(y).value_counts()
valid_classes = counts[counts >= 2].index

mask = np.isin(y, valid_classes)

X = X.loc[mask].reset_index(drop=True)
y = y[mask]

# Reproduce original train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Use saved scaler
X_test = scaler.transform(X_test)

# Predict using saved model
predictions = model.predict(X_test)

print("\n========== ORIGINAL MLP EVALUATION ==========")

print(
    "Accuracy:",
    accuracy_score(y_test, predictions) * 100,
    "%"
)

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    labels=np.arange(len(label_encoder.classes_)),
    target_names=label_encoder.classes_,
    zero_division=0
))

# Create output folder
os.makedirs("evaluation_results", exist_ok=True)

# Generate confusion matrix
cm = confusion_matrix(
    y_test,
    predictions,
    labels=np.arange(len(label_encoder.classes_))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=label_encoder.classes_
)

fig, ax = plt.subplots(figsize=(12, 10))

display.plot(
    ax=ax,
    xticks_rotation=90,
    cmap="Blues",
    colorbar=False
)

plt.title("Original MLP Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "evaluation_results/confusion_matrix.png",
    dpi=300
)

plt.close()

# Generate evaluation metrics graph
report = classification_report(
    y_test,
    predictions,
    labels=np.arange(len(label_encoder.classes_)),
    target_names=label_encoder.classes_,
    output_dict=True,
    zero_division=0
)

metrics = {
    "Accuracy": accuracy_score(y_test, predictions),
    "Weighted Precision": report["weighted avg"]["precision"],
    "Weighted Recall": report["weighted avg"]["recall"],
    "Weighted F1-score": report["weighted avg"]["f1-score"]
}

plt.figure(figsize=(9, 5))

plt.bar(
    metrics.keys(),
    [value * 100 for value in metrics.values()]
)

plt.ylabel("Percentage (%)")
plt.ylim(0, 100)
plt.title("Original MLP Evaluation Metrics")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    "evaluation_results/evaluation_metrics.png",
    dpi=300
)

plt.close()

print("\nEvaluation graphs saved successfully.")
print("Folder: evaluation_results")
