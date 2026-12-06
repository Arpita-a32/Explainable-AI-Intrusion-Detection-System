
import joblib
import pandas as pd
import numpy as np

# Load existing trained model and preprocessing files
model = joblib.load("models/mlp_model.pkl")
scaler = joblib.load("models/scaler.pkl")
imputer = joblib.load("models/imputer.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")
feature_names = joblib.load("models/feature_names.pkl")


def get_class_name(class_id):
    """
    Safely map the model's encoded class ID
    to its original class name.
    """
    try:
        index = int(class_id)

        if 0 <= index < len(label_encoder.classes_):
            return str(label_encoder.classes_[index])

    except (ValueError, TypeError):
        pass

    return str(class_id)


def predict_dataframe(df):

    # Prepare uploaded dataset
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    df = df.loc[:, ~df.columns.duplicated()]

    # Select exactly the training features
    X = df.reindex(columns=feature_names)

    # Convert values to numeric
    for column in feature_names:
        X[column] = pd.to_numeric(
            X[column], errors="coerce"
        )

    # Replace infinite values
    X = X.replace([np.inf, -np.inf], np.nan)

    # Apply saved preprocessing
    X_imputed = imputer.transform(X)
    X_scaled = scaler.transform(X_imputed)

    # Get model predictions
    predictions = model.predict(X_scaled)
    probabilities = model.predict_proba(X_scaled)

    # Use actual class IDs supported by the model
    model_class_ids = model.classes_

    results = []

    for i, predicted_id in enumerate(predictions):

        predicted_label = get_class_name(predicted_id)

        # Match probability columns to actual model classes
        probability_results = {}

        for column_index, class_id in enumerate(model_class_ids):

            class_name = get_class_name(class_id)

            probability_results[class_name] = round(
                float(probabilities[i, column_index]) * 100,
                2
            )

        confidence = float(np.max(probabilities[i])) * 100

        results.append({
            "row": i + 1,
            "prediction": predicted_label,
            "confidence": round(confidence, 2),
            "probabilities": probability_results
        })

    return results
