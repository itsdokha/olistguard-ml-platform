"""Create a deterministic demonstration dataset for the pipeline."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ORDER_FEATURES = [
    "total_items_count", "total_products_price", "total_freight_value",
    "freight_ratio", "total_payment_value", "max_installments",
    "payment_sequential_count", "has_credit_card", "has_voucher",
    "has_boleto", "order_hour", "order_dayofweek",
]
CUSTOMER_FEATURES = [
    "prior_orders_last_7d", "avg_payment_value", "max_installments_hist",
    "credit_card_ratio",
]


def prepare(params_path: Path, output_dir: Path, feature_dir: Path) -> None:
    cfg = yaml.safe_load(params_path.read_text(encoding="utf-8"))["data"]
    rng = np.random.default_rng(cfg["random_seed"])
    n = int(cfg["n_rows"])
    n_customers = int(cfg["n_customers"])
    if n < 100 or n_customers < 10:
        raise ValueError("The demonstration needs at least 100 rows and 10 customers")

    customer_ids = [f"customer_{i:04d}" for i in range(n_customers)]
    customer = pd.DataFrame({
        "customer_id": customer_ids,
        "prior_orders_last_7d": rng.poisson(2.5, n_customers).astype("int64"),
        "avg_payment_value": rng.uniform(35, 430, n_customers).astype("float32"),
        "max_installments_hist": rng.integers(1, 13, n_customers).astype("int64"),
        "credit_card_ratio": rng.uniform(0, 1, n_customers).astype("float32"),
    })
    timestamp = pd.Timestamp(cfg["snapshot_date"], tz="UTC")
    customer["event_timestamp"] = timestamp
    customer["created_timestamp"] = timestamp

    orders = pd.DataFrame({"customer_id": rng.choice(customer_ids, n)})
    orders["total_items_count"] = rng.integers(1, 8, n)
    orders["total_products_price"] = rng.gamma(2.2, 55, n)
    orders["total_freight_value"] = rng.uniform(3, 70, n)
    orders["freight_ratio"] = orders["total_freight_value"] / orders["total_products_price"]
    orders["total_payment_value"] = orders["total_products_price"] + orders["total_freight_value"]
    orders["max_installments"] = rng.integers(1, 13, n)
    orders["payment_sequential_count"] = rng.integers(1, 4, n)
    payment = rng.choice(3, size=n, p=[0.7, 0.1, 0.2])
    orders["has_credit_card"] = (payment == 0).astype(int)
    orders["has_voucher"] = (payment == 1).astype(int)
    orders["has_boleto"] = (payment == 2).astype(int)
    orders["order_hour"] = rng.integers(0, 24, n)
    orders["order_dayofweek"] = rng.integers(0, 7, n)
    orders = orders.merge(customer.drop(columns=["event_timestamp", "created_timestamp"]), on="customer_id", validate="many_to_one")
    score = (
        -3.2 + 0.007 * orders["total_payment_value"]
        + 0.13 * orders["max_installments"]
        + 0.24 * orders["prior_orders_last_7d"]
        - 1.1 * orders["credit_card_ratio"]
        + 0.7 * orders["has_boleto"]
    )
    probability = 1 / (1 + np.exp(-score))
    orders["is_fraud"] = rng.binomial(1, probability).astype(int)
    shuffled = orders.sample(frac=1, random_state=cfg["random_seed"]).reset_index(drop=True)
    cut = int(n * 0.8)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_dir.mkdir(parents=True, exist_ok=True)
    shuffled.iloc[:cut].to_parquet(output_dir / "train_fraud.parquet", index=False)
    shuffled.iloc[cut:].to_parquet(output_dir / "test_fraud.parquet", index=False)
    customer.to_parquet(feature_dir / "customer_features.parquet", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=Path, default=Path("dvc_pipeline/params.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--feature-dir", type=Path, default=Path("feature_store/data"))
    args = parser.parse_args()
    prepare(args.params, args.output_dir, args.feature_dir)
