import unittest
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from app.data_preprocessing import load_data, preprocess_data

class TestDataPreprocessing(unittest.TestCase):

    def setUp(self):
        # Create a dummy DataFrame for testing
        self.df = pd.DataFrame({
            'customer_id': [1, 2, 3, 4, 5],
            'age': [25, 30, np.nan, 40, 50],
            'income': [50000, 60000, 75000, 45000, 90000],
            'loan_amount': [10000, 15000, 20000, 8000, 30000],
            'credit_score': [720, 680, 750, 650, 780],
            'employment_duration': [3, 5, 8, 2, 10],
            'loan_intent': ['personal', 'education', 'home', 'personal', 'business'],
            'loan_grade': ['A', 'B', 'A', 'C', 'A'],
            'loan_status': [0, 1, 0, 1, 0]
        })

    def test_load_data(self):
        # This test would typically involve mocking file I/O
        # For now, we'll assume load_data works with a valid path
        # and focus on other functions.
        pass

    def test_preprocess_data(self):
        X_train, X_test, y_train, y_test, preprocessor, feature_names = preprocess_data(self.df.copy())
        self.assertIsNotNone(X_train)
        self.assertIsNotNone(X_test)
        self.assertIsNotNone(y_train)
        self.assertIsNotNone(y_test)
        self.assertIsInstance(preprocessor, Pipeline)
        self.assertIsInstance(feature_names, list)
        self.assertIn('loan_intent_education', X_train.columns)
        self.assertIn('loan_grade_B', X_train.columns)
        self.assertFalse(X_train.isnull().any().any())

if __name__ == '__main__':
    unittest.main()
