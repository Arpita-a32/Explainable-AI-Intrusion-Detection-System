
# Explainable AI-Based Intrusion Detection System (XAI-IDS)

## Project Overview
This project develops an AI-based Intrusion Detection System using Machine Learning to identify suspicious network traffic.

It uses a Multi-Layer Perceptron (MLP) model and Explainable AI techniques such as LIME and SHAP to explain model predictions.

## Technologies Used
- Python
- Flask
- Machine Learning
- Multi-Layer Perceptron (MLP)
- LIME
- SHAP
- CIC-IDS2017 Dataset
- HTML
- CSS
- JavaScript
- Docker
- Git and GitHub
- GitHub Actions

## Main Features
1. Network traffic data preprocessing.
2. Intrusion detection using MLP.
3. Normal and suspicious traffic classification.
4. Model explanation using LIME.
5. Model explanation using SHAP.
6. Web-based dashboard.

## Project Structure
- app.py
- model_utils.py
- data_preprocessing.py
- train_model.py
- explain.py
- data/
- models/
- templates/
- static/
- tests/

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Application

```bash
python app.py
```

## Dataset
CIC-IDS2017 dataset is used for training and evaluating the intrusion detection model.

## Explainability
LIME and SHAP explain the important features influencing model predictions.

## DevOps Implementation
- Git for version control.
- GitHub for code hosting.
- Docker for containerization.
- GitHub Actions for CI/CD.

## Project Objective
To build an explainable and automated intrusion detection system that identifies suspicious network traffic and provides understandable explanations.
