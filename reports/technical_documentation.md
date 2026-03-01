# Technical Documentation

## 1. Problem Definition

Predict customer churn using classification models.

## 2. Dataset

-   500 rows
-   4 features
-   Target variable: Churn

## 3. Workflow

-   Data cleaning & preprocessing
-   Feature encoding
-   Train-test split
-   Model training (Logistic Regression & Random Forest)
-   Model evaluation
-   Deployment with Flask API

## 4. Model Selection

Random Forest selected due to better accuracy and recall performance.

## 5. Evaluation Metrics

-   Accuracy
-   Precision
-   Recall
-   F1-score
-   Confusion Matrix

## 6. Deployment Architecture

Flask API serving trained model with serialized scaler and model using
joblib.

## 7. Future Improvements

-   Hyperparameter tuning
-   Model explainability (SHAP)
-   Cloud deployment
