import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm
import mlflow.catboost
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import pandas as pd
from typing import Dict, Any, Tuple, List

def train_and_log_model(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, model_name: str, params: Dict[str, Any] = None) -> Tuple[Any, Dict[str, float]]:
    """Trains a specified ML model, logs it with MLflow, and returns the model and its metrics."""
    if params is None:
        params = {}

    with mlflow.start_run(run_name=model_name) as run:
        mlflow.log_params(params)

        if model_name == "LogisticRegression":
            model = LogisticRegression(random_state=42, **params)
        elif model_name == "RandomForestClassifier":
            model = RandomForestClassifier(random_state=42, **params)
        elif model_name == "XGBClassifier":
            model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric=\'logloss\', **params)
        elif model_name == "LGBMClassifier":
            model = LGBMClassifier(random_state=42, **params)
        elif model_name == "CatBoostClassifier":
            model = CatBoostClassifier(random_state=42, verbose=0, **params)
        else:
            raise ValueError(f"Unknown model name: {model_name}")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_proba)

        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc": roc_auc,
        }
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "model")

        return model, metrics

def find_best_model(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series, model_configs: Dict[str, Dict[str, Any]]) -> Tuple[Any, str, Dict[str, float]]:
    """Trains multiple models and returns the best performing one based on ROC AUC."""
    best_roc_auc = -1
    best_model = None
    best_model_name = ""
    best_metrics = {}

    for model_name, params in model_configs.items():
        print(f"\nTraining {model_name}...")
        model, metrics = train_and_log_model(X_train, y_train, X_test, y_test, model_name, params)
        print(f"{model_name} ROC AUC: {metrics["roc_auc"]:.4f}")

        if metrics["roc_auc"] > best_roc_auc:
            best_roc_auc = metrics["roc_auc"]
            best_model = model
            best_model_name = model_name
            best_metrics = metrics

    return best_model, best_model_name, best_metrics

def save_model(model: Any, path: str):
    """Saves a trained model to disk."""
    joblib.dump(model, path)

def load_model(path: str) -> Any:
    """Loads a trained model from disk."""
    return joblib.load(path)
