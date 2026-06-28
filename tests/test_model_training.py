import unittest
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from models.model_training import train_and_log_model, find_best_model
from app.data_preprocessing import preprocess_data
import mlflow

class TestModelTraining(unittest.TestCase):

    def setUp(self):
        # Create a dummy DataFrame for testing
        self.df = pd.DataFrame({
            'customer_id': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            'age': [25, 30, 35, 28, 40, 22, 45, 33, 29, 38],
            'income': [50000, 60000, 75000, 45000, 90000, 35000, 100000, 55000, 48000, 80000],
            'loan_amount': [10000, 15000, 20000, 8000, 30000, 5000, 40000, 12000, 9000, 25000],
            'credit_score': [720, 680, 750, 650, 780, 600, 800, 700, 670, 760],
            'employment_duration': [3, 5, 8, 2, 10, 1, 12, 4, 2, 7],
            'loan_intent': ['personal', 'education', 'home', 'personal', 'business', 'education', 'home', 'personal', 'business', 'home'],
            'loan_grade': ['A', 'B', 'A', 'C', 'A', 'D', 'A', 'B', 'C', 'A'],
            'loan_status': [0, 1, 0, 1, 0, 1, 0, 0, 1, 0] # 0 for approved, 1 for default
        })
        self.X_train, self.X_test, self.y_train, self.y_test, _, _ = preprocess_data(self.df.copy())
        mlflow.set_tracking_uri("sqlite:///mlruns.db") # Use a local SQLite DB for MLflow tracking

    def test_train_and_log_model(self):
        model, metrics = train_and_log_model(self.X_train, self.y_train, self.X_test, self.y_test, model_name='LogisticRegression')
        self.assertIsInstance(model, LogisticRegression)
        self.assertIn('accuracy', metrics)
        self.assertGreaterEqual(metrics['accuracy'], 0.0)

    def test_find_best_model(self):
        model_configs = {
            'LogisticRegression': {},
            'RandomForestClassifier': {'n_estimators': 10}
        }
        best_model, best_model_name, best_metrics = find_best_model(self.X_train, self.y_train, self.X_test, self.y_test, model_configs)
        self.assertIsNotNone(best_model)
        self.assertIn(best_model_name, model_configs.keys())
        self.assertIn('roc_auc', best_metrics)

if __name__ == '__main__':
    unittest.main()
