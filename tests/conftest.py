"""Test setup: a small synthetic dataset and a throw-away MLflow store,
so the tests never touch the real data or the real model registry."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

TMP = Path(__file__).parent / ".tmp"
TMP.mkdir(exist_ok=True)
os.environ["DATA_PATH"] = str(TMP / "hourly.parquet")
os.environ["REPORTS_DIR"] = str(TMP / "reports")
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{TMP / 'mlflow.db'}"
sys.path.insert(0, str(Path(__file__).parent.parent))


def synthetic_hourly(seed: int = 0) -> pd.DataFrame:
    """3 zones, Jan 2019 -> Apr 2020, daily + weekly pattern. Demand collapses from 2020-03-15."""
    from src.prepare import build_features

    rng = np.random.default_rng(seed)
    hours = pd.date_range("2019-01-01", "2020-04-30 23:00", freq="h")
    rows = []
    for zone, scale in [(132, 60), (161, 40), (237, 25)]:
        daily = 1 + np.sin((hours.hour - 6) / 24 * 2 * np.pi)
        weekly = np.where(hours.dayofweek >= 5, 0.7, 1.0)
        covid = np.where(hours >= "2020-03-15", 0.1, 1.0)
        rows.append(pd.DataFrame({"PULocationID": zone, "hour": hours,
                                  "pickups": rng.poisson(scale * daily * weekly * covid)}))
    return build_features(pd.concat(rows, ignore_index=True))


@pytest.fixture(scope="session")
def trained_model():
    """Build data, train and promote one model (v1). Shared by all tests."""
    import shutil
    for p in [TMP / "mlflow.db", TMP / "reports", TMP / "mlruns"]:
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    os.chdir(TMP)  # MLflow writes model artifacts to ./mlruns
    synthetic_hourly().to_parquet(os.environ["DATA_PATH"], index=False)

    from src.config import PARAMS
    from src.train import train
    r = PARAMS["reference"]
    return train(r["train_start"], r["train_end"], r["valid_start"], r["valid_end"], promote=True)
