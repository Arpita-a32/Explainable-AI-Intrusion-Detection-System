
import os
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import shap

from lime.lime_tabular import LimeTabularExplainer

from model_utils import (
    model,
    scaler,
    imputer,
    feature_names,
    get_class_name
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def generate_explanations(df, row_index):
    print("===== LIME FUNCTION STARTED =====", flush=True)

    # Prepare uploaded CSV
    data = df.copy()
    data.columns = data.columns.astype(str).str.strip()
    data = data.loc[:, ~data.columns.duplicated()]

    X = data.reindex(columns=feature_names)

    for column in feature_names:
        X[column] = np.asarray(
            __import__("pandas").to_numeric(
                X[column], errors="coerce"
            )
        )

    X = X.replace([np.inf, -np.inf], np.nan)

    X_imputed = imputer.transform(X)
    X_scaled = scaler.transform(X_imputed)

    if len(X_scaled) == 0:
        raise ValueError("No records available for explanation.")

    if row_index < 0 or row_index >= len(X_scaled):
        raise ValueError("Invalid record selected.")

    # Select uploaded record
    selected_record = X_scaled[row_index:row_index + 1]

    # Create background sample
    background_size = min(10, len(X_scaled))

    background_indices = np.linspace(
        0,
        len(X_scaled) - 1,
        num=background_size,
        dtype=int
    )

    background = X_scaled[background_indices]

    # Get model class names in probability-column order
    class_names = [
        get_class_name(class_id)
        for class_id in model.classes_
    ]

    # Get MLP prediction
    sample_probabilities = model.predict_proba(
        selected_record
    )[0]

    predicted_position = int(
        np.argmax(sample_probabilities)
    )

    predicted_class = class_names[predicted_position]

    print("LIME class mapping:", list(enumerate(class_names)))
    print("MLP predicted class:", predicted_class)
    print(
        "MLP confidence:",
        round(float(sample_probabilities[predicted_position]) * 100, 2),
        "%"
    )

    # =====================================
    # LIME EXPLANATION
    # =====================================

    lime_explainer = LimeTabularExplainer(
        training_data=background,
        feature_names=[str(name) for name in feature_names],
        class_names=class_names,
        mode="classification",
        discretize_continuous=True,
        random_state=42
    )

    lime_result = lime_explainer.explain_instance(
        data_row=selected_record[0],
        predict_fn=model.predict_proba,
        labels=(predicted_position,),
        num_features=min(10, len(feature_names)),
        num_samples=500
    )

    lime_path = os.path.join(
        BASE_DIR,
        "lime_explanation.html"
    )

    lime_result.save_to_file(lime_path)

    print("LIME report saved:", lime_path)

    # =====================================
    # SHAP EXPLANATION
    # =====================================

    shap_explainer = shap.KernelExplainer(
        model.predict_proba,
        background
    )

    shap_values = shap_explainer.shap_values(
        selected_record,
        nsamples=100
    )

    # Use the same predicted class as LIME
    class_position = predicted_position

    if isinstance(shap_values, list):

        selected_values = np.asarray(
            shap_values[class_position]
        )[0]

    else:

        values_array = np.asarray(shap_values)

        if values_array.ndim == 3:

            if values_array.shape[0] == 1:
                selected_values = values_array[
                    0, :, class_position
                ]

            elif values_array.shape[1] == 1:
                selected_values = values_array[
                    class_position, 0, :
                ]

            else:
                raise ValueError(
                    "Unexpected SHAP output dimensions."
                )

        elif values_array.ndim == 2:
            selected_values = values_array[0]

        elif values_array.ndim == 1:
            selected_values = values_array

        else:
            raise ValueError(
                "Unsupported SHAP output format."
            )

    selected_values = np.asarray(
        selected_values
    ).reshape(-1)

    if len(selected_values) != len(feature_names):
        raise ValueError(
            "SHAP values do not match the feature count."
        )

    # =====================================
    # SAVE SHAP GRAPH
    # =====================================

    static_dir = os.path.join(BASE_DIR, "static")
    os.makedirs(static_dir, exist_ok=True)

    shap_path = os.path.join(
        static_dir,
        "shap_summary.png"
    )

    top_count = min(10, len(selected_values))

    top_indices = np.argsort(
        np.abs(selected_values)
    )[-top_count:]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        [str(feature_names[i]) for i in top_indices],
        selected_values[top_indices]
    )

    ax.axvline(0, linewidth=1)

    ax.set_title(
        f"SHAP Explanation - Predicted: {predicted_class}"
    )

    ax.set_xlabel("SHAP contribution")

    fig.tight_layout()
    fig.savefig(shap_path, dpi=150)
    plt.close(fig)

    print("SHAP graph saved:", shap_path)

    return {
        "record": row_index + 1,
        "prediction": predicted_class
    }
