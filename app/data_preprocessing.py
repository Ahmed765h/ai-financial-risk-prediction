import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from typing import Tuple, List

def load_data(file_path: str) -> pd.DataFrame:
    """Loads data from a CSV file."""
    try:
        df = pd.read_csv(file_path)
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return pd.DataFrame()

def preprocess_data(df: pd.DataFrame, target_column: str = 'loan_status') -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, Pipeline, List[str]]:
    """Combines all preprocessing steps including missing value handling, feature engineering, and scaling."""
    if df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.Series(), pd.Series(), Pipeline([]), []

    # Drop customer_id as it's not a feature
    if 'customer_id' in df.columns:
        df = df.drop(columns=['customer_id'])

    # Separate target variable
    if target_column not in df.columns:
        print(f"Target column '{target_column}' not found in data.")
        return pd.DataFrame(), pd.DataFrame(), pd.Series(), pd.Series(), Pipeline([]), []

    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Identify categorical and numerical columns
    categorical_features = X.select_dtypes(include=['object', 'category']).columns
    numerical_features = X.select_dtypes(include=np.number).columns

    # Preprocessing pipelines for numerical and categorical features
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Create a column transformer to apply different transformations to different columns
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # Create a full preprocessing pipeline
    full_pipeline = Pipeline(steps=[('preprocessor', preprocessor)])

    # Fit and transform the data
    X_processed = full_pipeline.fit_transform(X)

    # Get feature names after one-hot encoding
    try:
        feature_names = full_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_features).tolist()
    except AttributeError:
        feature_names = [] # Handle case where there are no categorical features
    
    processed_feature_names = numerical_features.tolist() + feature_names
    X_processed_df = pd.DataFrame(X_processed, columns=processed_feature_names)

    X_train, X_test, y_train, y_test = train_test_split(X_processed_df, y, test_size=0.2, random_state=42, stratify=y)

    return X_train, X_test, y_train, y_test, full_pipeline, processed_feature_names

# Import SimpleImputer here to avoid circular dependency if it's used in other modules
from sklearn.impute import SimpleImputer
