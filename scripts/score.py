"""Retrieve customer features from Feast and score one demonstration order."""

import argparse
import os
from pathlib import Path

from feast import FeatureStore
import mlflow
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CUSTOMER_FEATURES = [
    "prior_orders_last_7d", "avg_payment_value", "max_installments_hist",
    "credit_card_ratio",
]
ORDER_FEATURES = [
    "total_items_count", "total_products_price", "total_freight_value",
    "freight_ratio", "total_payment_value", "max_installments",
    "payment_sequential_count", "has_credit_card", "has_voucher",
    "has_boleto", "order_hour", "order_dayofweek",
]


def score(customer_id: str, order: pd.DataFrame) -> float:
    if len(order) != 1:
        raise ValueError("Exactly one order is required")
    missing = set(ORDER_FEATURES) - set(order.columns)
    if missing:
        raise ValueError(f"Missing order fields: {sorted(missing)}")
    store = FeatureStore(repo_path=str(ROOT / "feature_store"))
    response = store.get_online_features(
        features=[f"customer_activity_features:{name}" for name in CUSTOMER_FEATURES],
        entity_rows=[{"customer_id": customer_id}],
    ).to_dict()
    features = {name: response[name][0] for name in CUSTOMER_FEATURES}
    if any(value is None for value in features.values()):
        raise ValueError(f"No materialized features for {customer_id}")
    frame = order[ORDER_FEATURES].copy().reset_index(drop=True)
    for name, value in features.items():
        frame[name] = value
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    model = mlflow.pyfunc.load_model("models:/OlistGuard_FraudClassifier@Champion")
    return float(model.predict(frame)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("customer_id", nargs="?")
    args = parser.parse_args()
    example = pd.read_parquet(ROOT / "data" / "test_fraud.parquet").iloc[[0]]
    print(score(args.customer_id or example.iloc[0]["customer_id"], example))
