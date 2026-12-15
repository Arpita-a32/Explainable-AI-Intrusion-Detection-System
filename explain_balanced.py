
import os
import joblib
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer

# LOAD BALANCED MODEL
model = joblib.load("models_balanced/mlp_balanced_model.pkl")
scaler = joblib.load("models_balanced/scaler.pkl")
imputer = joblib.load("models_balanced/imputer.pkl")
feature_names = joblib.load("models_balanced/feature_names.pkl")

print("Balanced model and preprocessing files loaded!")

# LOAD SAMPLE DATA
data = pd.read_csv(
    "data/processed/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    nrows=100,
    low_memory=False
)

# PREPARE FEATURES
X = data.reindex(columns=feature_names)
X = X.replace([np.inf, -np.inf], np.nan)

X = pd.DataFrame(
    imputer.transform(X),
    columns=feature_names
)

X_scaled = scaler.transform(X)

# SELECT ONE SAMPLE
sample = X_scaled[0:1]

# PREDICTION
prediction = model.predict(sample)[0]
prediction_name = str(prediction)

print("\nPredicted Traffic:", prediction_name)

# OUTPUT FOLDER
os.makedirs("balanced_explanations", exist_ok=True)

# LIME EXPLANATION
print("\nGenerating LIME explanation...")

lime_explainer = LimeTabularExplainer(
    training_data=X_scaled,
    feature_names=feature_names,
    class_names=[str(c) for c in model.classes_],
    mode="classification",
    random_state=42
)

lime_exp = lime_explainer.explain_instance(
    sample[0],
    model.predict_proba,
    num_features=10
)

lime_exp.save_to_file(
    "balanced_explanations/lime_explanation.html"
)

print("LIME explanation saved!")

# SHAP EXPLANATION
print("\nGenerating SHAP explanation...")

background = shap.sample(
    X_scaled,
    min(20, len(X_scaled)),
    random_state=42
)

explainer = shap.KernelExplainer(
    model.predict_proba,
    background
)

shap_values = explainer.shap_values(
    sample,
    nsamples=50
)

# FIND PREDICTED CLASS INDEX
prediction_index = list(model.classes_).index(prediction)

# HANDLE SHAP OUTPUT FORMAT
if isinstance(shap_values, list):
    class_shap = shap_values[prediction_index]
else:
    values = np.asarray(shap_values)

    if values.ndim == 3:
        if values.shape[-1] == len(model.classes_):
            class_shap = values[:, :, prediction_index]
        elif values.shape[0] == len(model.classes_):
            class_shap = values[prediction_index]
        else:
            raise ValueError(
                "Unexpected SHAP output shape: "
                + str(values.shape)
            )
    else:
        class_shap = values

# SAVE SHAP GRAPH
plt.figure()

shap.summary_plot(
    class_shap,
    sample,
    feature_names=feature_names,
    plot_type="bar",
    show=False
)

plt.savefig(
    "balanced_explanations/shap_summary.png",
    bbox_inches="tight"
)

plt.close()

print("SHAP graph saved!")

print("\nBalanced model XAI explanation completed!")
