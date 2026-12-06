
import os
import glob
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load a limited sample from each CSV
files = glob.glob("data/processed/*.csv")
frames = []

for file in files:
    print("Loading:", os.path.basename(file))

    df = pd.read_csv(file, low_memory=False)

    # Keep at most 20,000 records from each file
    if len(df) > 20000:
        df = df.sample(n=20000, random_state=42)

    frames.append(df)

data = pd.concat(frames, ignore_index=True)

print("Sample dataset shape:", data.shape)

# Clean data
data.columns = data.columns.str.strip()
data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna(subset=["Label"])

# Separate features and labels
X = data.drop(columns=["Label"])
y = data["Label"].astype(str).str.strip()

# Select numerical columns
X = X.select_dtypes(include=[np.number])
X = X.dropna(axis=1, how="all")

# Fill missing values
imputer = SimpleImputer(strategy="median")
X = pd.DataFrame(
    imputer.fit_transform(X),
    columns=X.columns
)

# Encode labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# Remove classes with fewer than 2 records
label_counts = pd.Series(y).value_counts()

valid_classes = label_counts[label_counts >= 2].index

mask = np.isin(y, valid_classes)

X = X.loc[mask].reset_index(drop=True)
y = y[mask]

print("Class counts after filtering:")
print(pd.Series(y).value_counts())

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train MLP
print("Training MLP model...")

model = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    max_iter=20,
    random_state=42,
    early_stopping=True
)

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, predictions))

print("\nClassification Report:")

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

# Save files
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/mlp_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(imputer, "models/imputer.pkl")
joblib.dump(label_encoder, "models/label_encoder.pkl")
joblib.dump(list(X.columns), "models/feature_names.pkl")

print("\nMLP training completed!")
print("Model saved successfully in models/")
