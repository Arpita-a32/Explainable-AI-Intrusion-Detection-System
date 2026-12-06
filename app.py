
from flask import Flask, render_template, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge
from model_utils import predict_dataframe
import pandas as pd
import os

# Create Flask application
app = Flask(__name__)

# Project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Maximum upload size: 500 MB
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024


# HOME PAGE
@app.route("/")
def home():
    return render_template("index.html")


# UPLOAD CSV AND PREDICT
@app.route("/upload", methods=["POST"])
def upload():

    if "file" not in request.files:
        return render_template(
            "index.html",
            error="Please select a CSV file."
        )

    file = request.files["file"]

    if file.filename == "":
        return render_template(
            "index.html",
            error="No file selected."
        )

    if not file.filename.lower().endswith(".csv"):
        return render_template(
            "index.html",
            error="Please upload a CSV file only."
        )

    try:
        # Read first 5,000 rows
        df = pd.read_csv(
            file.stream,
            nrows=5000,
            low_memory=False
        )

        if df.empty:
            raise ValueError("The uploaded CSV is empty.")

        # Run existing trained MLP model
        results = predict_dataframe(df)

        print(
            "UPLOAD ROUTE REACHED - PREDICTIONS COMPLETED",
            flush=True
        )

        print(
            "ABOUT TO GENERATE LIME AND SHAP",
            flush=True
        )

        # GENERATE LIME AND SHAP EXPLANATIONS
        xai_message = ""

        try:
            from explain_upload import generate_explanations

            print("EXPLANATION MODULE IMPORTED", flush=True)

            # Select first non-BENIGN prediction
            explanation_index = next(
                (
                    i for i, result in enumerate(results)
                    if result["prediction"].strip().upper() != "BENIGN"
                ),
                0
            )

            print(
                "SELECTED EXPLANATION RECORD:",
                explanation_index + 1,
                flush=True
            )

            explanation_info = generate_explanations(
                df,
                explanation_index
            )

            xai_message = (
                f"New LIME and SHAP explanations generated "
                f"for record {explanation_info['record']} "
                f"(prediction: {explanation_info['prediction']})."
            )

            print("XAI GENERATION COMPLETED", flush=True)

        except Exception as xai_error:

            print(
                "XAI ERROR:",
                repr(xai_error),
                flush=True
            )

            xai_message = (
                "Predictions completed, but explanation "
                "generation failed: " + str(xai_error)
            )

        # COUNT PREDICTED CLASSES
        class_counts = {}

        for result in results:
            label = result["prediction"]
            class_counts[label] = class_counts.get(label, 0) + 1

        total = len(results)

        benign_count = sum(
            count
            for label, count in class_counts.items()
            if label.strip().upper() == "BENIGN"
        )

        attack_count = total - benign_count

        # DISPLAY RESULTS
        return render_template(
            "index.html",
            total=total,
            benign=benign_count,
            attacks=attack_count,
            class_counts=class_counts,
            results=results[:20],
            uploaded=True,
            xai_message=xai_message
        )

    except Exception as e:

        print("UPLOAD ERROR:", repr(e), flush=True)

        return render_template(
            "index.html",
            error="Unable to process CSV: " + str(e)
        )


# LIME EXPLANATION
@app.route("/lime-report")
def lime_report():

    path = os.path.join(
        BASE_DIR,
        "lime_explanation.html"
    )

    if os.path.exists(path):
        return send_file(path)

    return "LIME report not found.", 404


# SHAP EXPLANATION
@app.route("/shap-image")
def shap_image():

    path = os.path.join(
        BASE_DIR,
        "static",
        "shap_summary.png"
    )

    if os.path.exists(path):
        return send_file(path)

    return "SHAP image not found.", 404


# HANDLE LARGE FILES
@app.errorhandler(RequestEntityTooLarge)
def handle_large_file(error):

    return render_template(
        "index.html",
        error="File is too large. Maximum allowed size is 500 MB."
    ), 413


# RUN APPLICATION
if __name__ == "__main__":
    app.run(debug=True)
