
import joblib
import pandas as pd
import numpy as np

from lime.lime_tabular import LimeTabularExplainer
import shap

# Load saved model and preprocessing objects
model = joblib.load("models/mlp_model.pkl")
scaler = joblib.load("models/scaler.pkl")
imputer = joblib.load("models/imputer.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")
feature_names = joblib.load("models/feature_names.pkl")

print("Model and preprocessing files loaded!")

# Load a small sample for explanations
data = pd.read_csv(
    "data/processed/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    nrows=100
)

# Prepare numerical features
X = data.reindex(columns=feature_names)
X = X.replace([np.inf, -np.inf], np.nan)

X = pd.DataFrame(
    imputer.transform(X),
    columns=feature_names
)

X_scaled = scaler.transform(X)

# Explain one prediction
sample = X_scaled[0:1]

prediction = model.predict(sample)[0]
prediction_name = label_encoder.inverse_transform([prediction])[0]

print("\nPredicted Traffic:", prediction_name)

# LIME explanation
print("\nGenerating LIME explanation...")

lime_explainer = LimeTabularExplainer(
    training_data=X_scaled,
    feature_names=feature_names,
    class_names=list(label_encoder.classes_),
    mode="classification"
)

lime_exp = lime_explainer.explain_instance(
    sample[0],
    model.predict_proba,
    num_features=10
)

lime_exp.save_to_file("lime_explanation.html")

print("LIME explanation saved!")

# SHAP explanation
print("\nGenerating SHAP explanation...")

background = shap.sample(X_scaled, 20, random_state=42)

explainer = shap.KernelExplainer(
    model.predict_proba,
    background
)

shap_values = explainer.shap_values(
    sample,
    nsamples=50
)

print("SHAP explanation generated!")
import matplotlib.pyplot as plt

# Get SHAP values for the predicted class
if isinstance(shap_values, list):
    class_shap = shap_values[prediction]
else:
    class_shap = shap_values

# Save SHAP feature importance graph
shap.summary_plot(
    class_shap,
    X_scaled[:1],
    feature_names=feature_names,
    plot_type="bar",
    show=False
)

plt.savefig("shap_summary.png", bbox_inches="tight")
plt.close()

print("SHAP graph saved as shap_summary.png")

print("\nXAI explanation completed!")
