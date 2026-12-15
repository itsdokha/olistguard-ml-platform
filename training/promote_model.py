"""Register a logged PyFunc model and assign its Champion alias."""

import argparse
import os

import mlflow
from mlflow.tracking import MlflowClient


MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
REGISTERED_MODEL_NAME = "OlistGuard_FraudClassifier"


def promote_to_champion(run_id: str) -> str:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = MlflowClient()
    run = client.get_run(run_id)
    model_uri = run.data.tags.get("model_uri")
    if not model_uri:
        raise ValueError(f"Run {run_id} has no logged model_uri tag")
    version = mlflow.register_model(model_uri, REGISTERED_MODEL_NAME)
    client.set_registered_model_alias(REGISTERED_MODEL_NAME, "Champion", version.version)
    print(f"{REGISTERED_MODEL_NAME} version {version.version} is Champion")
    return version.version


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    args = parser.parse_args()
    promote_to_champion(args.run_id)
