
from flask import (
    Flask, render_template, request, send_file,
    redirect, url_for, flash
)

from flask_login import (
    LoginManager, UserMixin, login_user,
    login_required, logout_user, current_user
)

from werkzeug.security import (
    generate_password_hash, check_password_hash
)

from werkzeug.exceptions import RequestEntityTooLarge

from model_utils import predict_dataframe

import pandas as pd
import sqlite3
import os


# ==========================================
# FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_PATH = os.path.join(BASE_DIR, "users.db")

app.config["SECRET_KEY"] = os.environ.get(
    "SECRET_KEY",
    "xai-ids-development-key-change-before-deployment"
)

app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024


# ==========================================
# FLASK LOGIN
# ==========================================

login_manager = LoginManager()
login_manager.init_app(app)

login_manager.login_view = "login"
login_manager.login_message = "Please log in first."
login_manager.login_message_category = "error"


# ==========================================
# DATABASE CONNECTION
# ==========================================

def get_db_connection():

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


# ==========================================
# CREATE USER TABLE
# ==========================================

def init_db():

    connection = get_db_connection()

    connection.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL COLLATE NOCASE UNIQUE,
            password_hash TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


# ==========================================
# USER CLASS
# ==========================================

class User(UserMixin):

    def __init__(self, user_id, name, email, password_hash):

        self.id = str(user_id)
        self.name = name
        self.email = email
        self.password_hash = password_hash


# ==========================================
# FIND USER BY EMAIL
# ==========================================

def get_user_by_email(email):

    connection = get_db_connection()

    user_data = connection.execute(
        "SELECT * FROM users WHERE email = ?",
        (email,)
    ).fetchone()

    connection.close()

    if user_data:

        return User(
            user_data["id"],
            user_data["name"],
            user_data["email"],
            user_data["password_hash"]
        )

    return None


# ==========================================
# LOAD USER SESSION
# ==========================================

@login_manager.user_loader
def load_user(user_id):

    connection = get_db_connection()

    user_data = connection.execute(
        "SELECT * FROM users WHERE id = ?",
        (user_id,)
    ).fetchone()

    connection.close()

    if user_data:

        return User(
            user_data["id"],
            user_data["name"],
            user_data["email"],
            user_data["password_hash"]
        )

    return None


# ==========================================
# REGISTER
# ==========================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if current_user.is_authenticated:
        return redirect(url_for("home"))

    if request.method == "POST":

        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not name or not email or not password:
            flash("Please fill in all fields.", "error")
            return redirect(url_for("register"))

        if len(name) > 100 or len(email) > 254:
            flash("Name or email is too long.", "error")
            return redirect(url_for("register"))

        if len(password) < 8:
            flash("Password must have at least 8 characters.", "error")
            return redirect(url_for("register"))

        if password != confirm_password:
            flash("Passwords do not match.", "error")
            return redirect(url_for("register"))

        if get_user_by_email(email):
            flash("Email already registered.", "error")
            return redirect(url_for("register"))

        password_hash = generate_password_hash(password)

        connection = get_db_connection()

        try:

            connection.execute(
                """
                INSERT INTO users (name, email, password_hash)
                VALUES (?, ?, ?)
                """,
                (name, email, password_hash)
            )

            connection.commit()

            flash(
                "Registration successful! Please log in.",
                "success"
            )

            return redirect(url_for("login"))

        except sqlite3.IntegrityError:

            flash("This email is already registered.", "error")
            return redirect(url_for("register"))

        finally:
            connection.close()

    return render_template("register.html")


# ==========================================
# LOGIN
# ==========================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if current_user.is_authenticated:
        return redirect(url_for("home"))

    if request.method == "POST":

        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not email or not password:
            flash("Enter your email and password.", "error")
            return redirect(url_for("login"))

        user = get_user_by_email(email)

        if user and check_password_hash(
            user.password_hash,
            password
        ):

            login_user(user)

            flash("Login successful!", "success")

            return redirect(url_for("home"))

        flash("Invalid email or password.", "error")

        return redirect(url_for("login"))

    return render_template("login.html")


# ==========================================
# LOGOUT
# ==========================================

@app.route("/logout")
@login_required
def logout():

    logout_user()

    flash("You have logged out successfully.", "success")

    return redirect(url_for("login"))


# ==========================================
# DASHBOARD
# ==========================================

@app.route("/")
@login_required
def home():

    return render_template(
        "index.html",
        user=current_user
    )


# ==========================================
# CSV UPLOAD AND MLP PREDICTION
# ==========================================

@app.route("/upload", methods=["POST"])
@login_required
def upload():

    if "file" not in request.files:

        return render_template(
            "index.html",
            error="Please select a CSV file.",
            user=current_user
        )

    file = request.files["file"]

    if file.filename == "":

        return render_template(
            "index.html",
            error="No file selected.",
            user=current_user
        )

    if not file.filename.lower().endswith(".csv"):

        return render_template(
            "index.html",
            error="Please upload a CSV file only.",
            user=current_user
        )

    try:

        df = pd.read_csv(
            file.stream,
            nrows=5000,
            low_memory=False
        )

        if df.empty:
            raise ValueError("The uploaded CSV is empty.")

        # Existing trained MLP model
        results = predict_dataframe(df)

        print("MLP PREDICTIONS COMPLETED", flush=True)

        # ==================================
        # LIME AND SHAP EXPLANATIONS
        # ==================================

        xai_message = ""

        try:

            from explain_upload import generate_explanations

            explanation_index = next(
                (
                    i for i, result in enumerate(results)
                    if result["prediction"].strip().upper() != "BENIGN"
                ),
                0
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

            print("LIME AND SHAP GENERATED", flush=True)

        except Exception as xai_error:

            print("XAI ERROR:", repr(xai_error), flush=True)

            xai_message = (
                "Predictions completed, but explanation generation "
                "failed: " + str(xai_error)
            )

        # ==================================
        # COUNT PREDICTIONS
        # ==================================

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

        return render_template(
            "index.html",
            total=total,
            benign=benign_count,
            attacks=attack_count,
            class_counts=class_counts,
            results=results[:20],
            uploaded=True,
            xai_message=xai_message,
            user=current_user
        )

    except Exception as e:

        print("UPLOAD ERROR:", repr(e), flush=True)

        return render_template(
            "index.html",
            error="Unable to process CSV: " + str(e),
            user=current_user
        )


# ==========================================
# LIME REPORT
# ==========================================

@app.route("/lime-report")
@login_required
def lime_report():

    path = os.path.join(
        BASE_DIR,
        "lime_explanation.html"
    )

    if os.path.exists(path):
        return send_file(path)

    return "LIME report not found.", 404


# ==========================================
# SHAP IMAGE
# ==========================================

@app.route("/shap-image")
@login_required
def shap_image():

    path = os.path.join(
        BASE_DIR,
        "static",
        "shap_summary.png"
    )

    if os.path.exists(path):
        return send_file(path)

    return "SHAP image not found.", 404


# ==========================================
# FILE SIZE ERROR
# ==========================================

@app.errorhandler(RequestEntityTooLarge)
def handle_large_file(error):

    return render_template(
        "index.html",
        error="File is too large. Maximum allowed size is 500 MB."
    ), 413


# ==========================================
# START APPLICATION
# ==========================================

if __name__ == "__main__":

    init_db()

    print("XAI-IDS USER DATABASE READY", flush=True)

    app.run(host="0.0.0.0", port=5000, debug=False)
