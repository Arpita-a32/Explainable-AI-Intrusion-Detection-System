
import os
import glob
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler


# SETTINGS
RANDOM_STATE = 42
MIN_CLASS_SAMPLES = 20
BENIGN_TARGET = 30000
MINORITY_TARGET = 1000

# LOAD THE SAME DATA FILES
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

# CLEAN DATA
data.columns = data.columns.str.strip()
data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna(subset=["Label"])

X = data.drop(columns=["Label"])
y = data["Label"].astype(str).str.strip()

X = X.select_dtypes(include=[np.number])
X = X.dropna(axis=1, how="all")

# USE THE SAME FEATURE ORDER
feature_names = joblib.load("models/feature_names.pkl")
X = X[feature_names]

# REMOVE CLASSES WITH FEWER THAN 20 RECORDS
class_counts = y.value_counts()
valid_classes = class_counts[
    class_counts >= MIN_CLASS_SAMPLES
].index

mask = y.isin(valid_classes)
X = X.loc[mask].reset_index(drop=True)
y = y.loc[mask].reset_index(drop=True)

print("\nClasses included:")
print(y.value_counts())

print("\nClasses excluded due to insufficient records:")
print(class_counts[class_counts < MIN_CLASS_SAMPLES])

# SPLIT BEFORE PREPROCESSING AND BALANCING
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

# FIT PREPROCESSING ONLY ON TRAINING DATA
imputer = SimpleImputer(
    strategy="median",
    keep_empty_features=True
)

X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=feature_names
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=feature_names
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# UNDERSAMPLE BENIGN TRAFFIC
train_counts = y_train.value_counts()

if "BENIGN" in train_counts and train_counts["BENIGN"] > BENIGN_TARGET:
    under_sampler = RandomUnderSampler(
        sampling_strategy={"BENIGN": BENIGN_TARGET},
        random_state=RANDOM_STATE
    )

    X_train, y_train = under_sampler.fit_resample(
        X_train, y_train
    )

# OVERSAMPLE MINORITY ATTACK CLASSES
train_counts = pd.Series(y_train).value_counts()

oversampling_strategy = {
    label: MINORITY_TARGET
    for label, count in train_counts.items()
    if label != "BENIGN" and count < MINORITY_TARGET
}

if oversampling_strategy:
    over_sampler = RandomOverSampler(
        sampling_strategy=oversampling_strategy,
        random_state=RANDOM_STATE
    )

    X_train, y_train = over_sampler.fit_resample(
        X_train, y_train
    )

print("\nBalanced training distribution:")
print(pd.Series(y_train).value_counts())

# TRAIN A SEPARATE MLP MODEL
print("\nTraining balanced MLP model...")

model = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    max_iter=60,
    random_state=RANDOM_STATE,
    early_stopping=True
)

model.fit(X_train, y_train)

# EVALUATE ON THE ORIGINAL, UNBALANCED TEST SET
predictions = model.predict(X_test)

print("\n========== BALANCED MLP EVALUATION ==========")

print(f"Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

# SAVE SEPARATELY - DO NOT OVERWRITE ORIGINAL MODEL
os.makedirs("models_balanced", exist_ok=True)

joblib.dump(model, "models_balanced/mlp_balanced_model.pkl")
joblib.dump(scaler, "models_balanced/scaler.pkl")
joblib.dump(imputer, "models_balanced/imputer.pkl")
joblib.dump(feature_names, "models_balanced/feature_names.pkl")

print("\nBalanced model training completed!")
print("New model saved in models_balanced/")
print("Original models folder was not changed.")
