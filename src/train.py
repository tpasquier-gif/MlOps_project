"""Train the demand model, log everything to MLflow, register it in the Model Registry.

Usage:
    python -m src.train                 # train on the reference period from params.yaml
    python -m src.train --promote       # also make it the production model (alias "champion")

Each run logs: parameters, metrics, the git commit, the data hash, and the model.
"""
import argparse

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.config import (
    DATA_PATH, FEATURES, MODEL_NAME, PARAMS, TARGET,
    file_md5, git_commit, git_is_dirty, setup_mlflow,
)


def load_period(start: str, end: str, path=DATA_PATH) -> pd.DataFrame:
    """Return the rows between two dates (end date included)."""
    df = pd.read_parquet(path)
    end_ts = pd.Timestamp(end) + pd.Timedelta(days=1)  # end date is inclusive
    return df[(df["hour"] >= pd.Timestamp(start)) & (df["hour"] < end_ts)]


def wape(y_true, y_pred) -> float:
    """Weighted absolute percentage error: total error / total demand. Comparable across busy and quiet periods."""
    total = float(np.sum(y_true))
    return float(np.sum(np.abs(np.asarray(y_true) - np.asarray(y_pred))) / total) if total else float("nan")


def evaluate(model, df: pd.DataFrame) -> dict:
    """Return MAE, RMSE, WAPE and the naive-baseline MAE of a model on a dataset."""
    pred = np.clip(model.predict(df[FEATURES]), 0, None)
    return {
        "wape": wape(df[TARGET], pred),
        "mae": mean_absolute_error(df[TARGET], pred),
        "rmse": root_mean_squared_error(df[TARGET], pred),
        # Naive baseline: "next hour = this hour". The model must beat it.
        "baseline_mae": mean_absolute_error(df[TARGET], df["lag_1"]),
    }


def train(train_start, train_end, valid_start, valid_end, promote=False, reason="manual") -> dict:
    """Train a model on one period, validate on the next, log everything to MLflow and register it."""
    setup_mlflow("training")
    mp = PARAMS["model"]
    train_df = load_period(train_start, train_end)
    valid_df = load_period(valid_start, valid_end)
    if train_df.empty or valid_df.empty:
        raise ValueError("Empty train or validation set: check the dates in params.yaml")

    with mlflow.start_run() as run:
        mlflow.set_tags({
            "git_commit": git_commit(),
            "git_dirty": git_is_dirty(),
            "data_md5": file_md5(DATA_PATH),
            "trigger_reason": reason,
        })
        mlflow.log_params({
            **{k: v for k, v in mp.items() if k != "name"},
            "train_start": train_start, "train_end": train_end,
            "valid_start": valid_start, "valid_end": valid_end,
            "n_train_rows": len(train_df), "n_valid_rows": len(valid_df),
            "features": ",".join(FEATURES),
        })

        model = HistGradientBoostingRegressor(
            max_iter=mp["max_iter"], learning_rate=mp["learning_rate"],
            max_leaf_nodes=mp["max_leaf_nodes"], random_state=42,
        )
        model.fit(train_df[FEATURES], train_df[TARGET])

        metrics = {f"valid_{k}": v for k, v in evaluate(model, valid_df).items()}
        mlflow.log_metrics(metrics)

        info = mlflow.sklearn.log_model(
            model, name="model",
            signature=infer_signature(valid_df[FEATURES].head(100), model.predict(valid_df[FEATURES].head(100))),
            input_example=valid_df[FEATURES].head(3),
            registered_model_name=MODEL_NAME,
            # MLflow saves sklearn models with skops (safe format). We created this
            # model ourselves, so we tell skops to trust the tree structure it contains.
            skops_trusted_types=["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"],
        )
        version = info.registered_model_version
        client = MlflowClient()
        client.set_model_version_tag(MODEL_NAME, version, "valid_mae", f"{metrics['valid_mae']:.4f}")
        client.set_model_version_tag(MODEL_NAME, version, "valid_wape", f"{metrics['valid_wape']:.4f}")

        if promote:
            from src.registry import promote as promote_version
            promote_version(version, reason=reason)

        print(f"Run {run.info.run_id} -> {MODEL_NAME} v{version}")
        print({k: round(v, 3) for k, v in metrics.items()})
        if promote:
            print(f"v{version} is now the production model")
        return {"version": str(version), "run_id": run.info.run_id, **metrics}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--promote", action="store_true", help="make this model the production model")
    args = p.parse_args()
    r = PARAMS["reference"]
    train(r["train_start"], r["train_end"], r["valid_start"], r["valid_end"], promote=args.promote)
