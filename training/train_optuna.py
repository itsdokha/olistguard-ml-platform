"""Optuna search with nested MLflow runs and a packaged PyFunc model."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from pyfunc_model import FraudPyFuncModel


ROOT = Path(__file__).resolve().parents[1]
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_NAME = "olistguard_fraud_hpo"
FEATURE_COLS = [
    "total_items_count", "total_products_price", "total_freight_value",
    "freight_ratio", "total_payment_value", "max_installments",
    "payment_sequential_count", "has_credit_card", "has_voucher",
    "has_boleto", "order_hour", "order_dayofweek",
    "prior_orders_last_7d", "avg_payment_value", "max_installments_hist",
    "credit_card_ratio",
]


def load_data() -> pd.DataFrame:
    path = ROOT / "data" / "train_fraud.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Create data first with: uv run dvc repro dvc_pipeline/dvc.yaml ({path})")
    return pd.read_parquet(path)


def run_hpo_study(n_trials: int = 5) -> str:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    df = load_data()
    X = df[FEATURE_COLS].copy()
    y = df["is_fraud"].astype(int)
    if y.nunique() != 2 or y.value_counts().min() < 3:
        raise ValueError("Training data needs at least three examples of each class")
    scale_pos_weight = float((y == 0).sum() / (y == 1).sum())
    iterations = 30 if os.getenv("HPO_FAST") == "1" else 150

    with mlflow.start_run(run_name="optuna_study_master") as parent:
        mlflow.log_params({"n_trials": n_trials, "scale_pos_weight": scale_pos_weight})

        def objective(trial: optuna.Trial) -> float:
            params = {
                "depth": trial.suggest_int("depth", 4, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            }
            scores = []
            with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                mlflow.log_params(params)
                folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
                for fold, (train_idx, val_idx) in enumerate(folds.split(X, y)):
                    model = CatBoostClassifier(
                        iterations=iterations,
                        scale_pos_weight=scale_pos_weight,
                        random_seed=42 + fold,
                        verbose=False,
                        allow_writing_files=False,
                        **params,
                    )
                    model.fit(X.iloc[train_idx], y.iloc[train_idx])
                    score = average_precision_score(y.iloc[val_idx], model.predict_proba(X.iloc[val_idx])[:, 1])
                    scores.append(float(score))
                    mlflow.log_metric("fold_pr_auc", score, step=fold)
                mean_pr_auc = float(np.mean(scores))
                mlflow.log_metric("val_pr_auc", mean_pr_auc)
            return mean_pr_auc

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=n_trials)
        mlflow.log_params({f"best_{key}": value for key, value in study.best_params.items()})
        mlflow.log_metric("best_pr_auc", study.best_value)
        model = CatBoostClassifier(
            iterations=iterations if os.getenv("HPO_FAST") == "1" else 300,
            scale_pos_weight=scale_pos_weight,
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
            **study.best_params,
        )
        model.fit(X, y)
        with TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.cbm"
            model.save_model(str(model_path))
            info = mlflow.pyfunc.log_model(
                name="model",
                python_model=FraudPyFuncModel(),
                artifacts={"catboost_model": str(model_path)},
                code_paths=[str(ROOT / "training")],
                pip_requirements=["catboost>=1.2.10", "mlflow>=3.15.1", "pandas>=2.0.0"],
            )
        mlflow.set_tag("model_uri", info.model_uri)
        print(f"Run ID: {parent.info.run_id}")
        print(f"Model URI: {info.model_uri}")
        return parent.info.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    run_hpo_study(args.trials)
