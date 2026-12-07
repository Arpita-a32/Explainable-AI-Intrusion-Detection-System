# Explainable AI-Based Intrusion Detection System (XAI-IDS)

## 1. Project Overview

The Explainable AI-Based Intrusion Detection System (XAI-IDS) is a web-based cybersecurity application that uses Machine Learning to identify suspicious network traffic.

The system uses a Multi-Layer Perceptron (MLP) model to classify network traffic and Explainable AI techniques such as LIME and SHAP to explain the model's predictions.

The application provides a user-friendly dashboard where users can log in, upload network traffic CSV files, view prediction results, and understand the factors influencing the model's decisions.

## 2. Technologies Used

- Python 3.12
- Flask
- Machine Learning
- Multi-Layer Perceptron (MLP)
- LIME
- SHAP
- CIC-IDS2017 Dataset
- HTML, CSS and JavaScript
- SQLite
- Docker
- Git and GitHub
- GitHub Actions
- Pytest

## 3. Main Features

1. User registration and login.
2. Secure user session management.
3. CSV file upload for network traffic analysis.
4. Network traffic classification using an MLP model.
5. Identification of normal and suspicious traffic.
6. LIME-based prediction explanations.
7. SHAP-based feature importance visualization.
8. Interactive cybersecurity dashboard.
9. Docker-based application containerization.
10. Automated testing using Pytest.

## 4. Project Structure


## 4. Project Structure

```text
XAI-IDS/
├── app.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
├── README.md
├── models/
│   ├── mlp_model.pkl
│   ├── scaler.pkl
│   ├── imputer.pkl
│   ├── label_encoder.pkl
│   └── feature_names.pkl
├── templates/
│   ├── login.html
│   ├── register.html
│   └── index.html
├── static/
│   ├── style.css
│   └── shap_summary.png
├── tests/
│   └── test_app.py
└── .github/
        └── ci-cd.yml
```


*Note: This is the main project structure. Other files may also be present.*

## 5. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/Arpita-a32/Explainable-AI-Intrusion-Detection-System.git
cd Explainable-AI-Intrusion-Detection-System
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Environment

Windows:

```bash
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

## 6. Run the Application

Start the Flask application:

```bash
python app.py
```

Open the following address in your browser:

```text
http://127.0.0.1:5000
```

Register an account or log in to access the dashboard.

## 7. Docker Implementation

Build the Docker image:

```bash
docker build -t xai-ids .
```

Run the Docker container:

```bash
docker run -d --name xai-ids-container -p 5000:5000 xai-ids
```

Open:

```text
http://localhost:5000
```

## 8. Automated Testing

The project uses Pytest to test application routes.

Run tests using:

```bash
python -m pytest -v
```

## 9. CI/CD Implementation

GitHub Actions is configured to automate the project workflow.

The workflow includes:

- Checking out the repository.
- Setting up Python 3.12.
- Installing project dependencies.
- Running automated tests.
- Building the Docker image.

The GitHub Actions workflow will be verified after the final project push.

## 10. Dataset

The CIC-IDS2017 dataset is used for network traffic analysis and model development.

It contains network traffic records representing benign and different types of attack activity.

## 11. Explainable AI

### LIME

LIME explains individual model predictions by showing which input features influenced a particular classification.

### SHAP

SHAP explains model predictions by estimating the contribution of individual features to the prediction.

Both techniques help make the model's decisions easier to understand.

## 12. Project Objective

The objective of this project is to develop a web-based, explainable intrusion detection system that uses Machine Learning to classify network traffic and provides understandable explanations for its predictions.

## 13. Future Scope

- Real-time network traffic monitoring.
- Integration with additional Machine Learning models.
- Improved detection of unknown threats.
- Cloud deployment.
- Advanced security monitoring and reporting.

## 14. Author

**Arpita Chaugule**
**Vaishanvi Habbu**

Explainable AI-Based Intrusion Detection System (XAI-IDS)