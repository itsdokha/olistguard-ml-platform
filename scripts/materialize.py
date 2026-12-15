"""Apply Feast definitions and materialize the configured snapshot to Redis."""

from datetime import timedelta
from pathlib import Path

from feast import FeatureStore
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    cfg = yaml.safe_load((ROOT / "dvc_pipeline" / "params.yaml").read_text(encoding="utf-8"))["data"]
    snapshot = pd.Timestamp(cfg["snapshot_date"], tz="UTC").to_pydatetime()
    store = FeatureStore(repo_path=str(ROOT / "feature_store"))
    store.apply()
    store.materialize(snapshot - timedelta(days=1), snapshot + timedelta(days=1))
    print("Customer features materialized in Redis")


if __name__ == "__main__":
    main()
