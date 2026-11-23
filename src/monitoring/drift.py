"""Drift monitoring: compare a recent window of data to the reference period.

Three kinds of checks:
  1. Data quality  - missing columns, negative counts, empty data
  2. Data drift    - PSI (Population Stability Index) of the demand and the features,
                     plus "silent zones" (busy zones that suddenly report 0 pickups)
  3. Model drift   - error of the production model on the window vs. its validation error,
                     measured as WAPE (error / demand). Plain MAE is reported too, but it
                     shrinks when demand collapses, so on its own it would hide the problem.

Usage:
    python -m src.monitoring.drift --start 2019-12-01           # normal week -> no alert
    python -m src.monitoring.drift --start 2020-03-16           # COVID week  -> alert
    python -m src.monitoring.drift --start 2019-12-01 --data data/processed/hourly_incident.parquet

Exit code 0 = OK, 1 = drift detected (so it can be used in a script / cron / CI).
"""
import argparse
import json
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error

from src.config import CHAMPION, DATA_PATH, FEATURES, MODEL_NAME, PARAMS, REPORTS_DIR, TARGET, setup_mlflow
from src.train import wape

PSI_COLUMNS = ["target", "lag_1", "lag_24"]


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index. < 0.1 stable, 0.1-0.2 moderate, > 0.2 significant drift."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, 1e-6, None), np.clip(cur, 1e-6, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def quality_checks(df: pd.DataFrame) -> list[str]:
    """Return the data problems in the window: missing columns, no data, negative values."""
    problems = []
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        problems.append(f"missing columns: {missing}")
    if df.empty:
        problems.append("no data in window")
    elif not missing and (df[FEATURES + [TARGET]].select_dtypes("number") < 0).any().any():
        problems.append("negative values found")
    return problems


def silent_zones(ref: pd.DataFrame, cur: pd.DataFrame, min_mean: float) -> list[int]:
    """Return busy zones (>= min_mean pickups/h in the reference) with 0 pickups in the window."""
    ref_mean = ref.groupby("PULocationID")["pickups"].mean()
    cur_sum = cur.groupby("PULocationID")["pickups"].sum()
    busy = ref_mean[ref_mean >= min_mean].index
    return sorted(int(z) for z in busy if cur_sum.get(z, 0) == 0)


def champion_model():
    """Load the production model, with its version and its validation MAE."""
    model, version, tags = champion_model_with_tags()
    return model, version, float(tags.get("valid_mae", "nan"))


def champion_model_with_tags():
    """Load the production model, with its version and all its registry tags."""
    client = MlflowClient()
    mv = client.get_model_version_by_alias(MODEL_NAME, CHAMPION)
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION}")
    return model, str(mv.version), dict(mv.tags)


def check(start: str, data_path: Path = DATA_PATH, log: bool = True) -> dict:
    """Run every check on one window, save a JSON report, log it to MLflow, and return it."""
    setup_mlflow("monitoring")
    mon, r = PARAMS["monitoring"], PARAMS["reference"]
    df = pd.read_parquet(data_path)
    ref = df[(df["hour"] >= r["valid_start"]) & (df["hour"] < pd.Timestamp(r["valid_end"]) + pd.Timedelta(days=1))]
    w_start = pd.Timestamp(start)
    cur = df[(df["hour"] >= w_start) & (df["hour"] < w_start + pd.Timedelta(days=mon["window_days"]))]

    report = {"window_start": str(w_start.date()), "window_days": mon["window_days"],
              "data": str(data_path), "alerts": []}

    problems = quality_checks(cur)
    report["quality_problems"] = problems
    report["alerts"] += [f"data quality: {p}" for p in problems]

    if not problems:
        report["psi"] = {c: round(psi(ref[c], cur[c]), 4) for c in PSI_COLUMNS}
        for c, v in report["psi"].items():
            if v > mon["psi_threshold"]:
                report["alerts"].append(f"data drift: PSI({c})={v:.3f} > {mon['psi_threshold']}")

        report["mean_pickups_reference"] = round(float(ref["pickups"].mean()), 2)
        report["mean_pickups_window"] = round(float(cur["pickups"].mean()), 2)

        zones = silent_zones(ref, cur, mon["silent_zone_min_mean"])
        report["silent_zones"] = zones
        if zones:
            report["alerts"].append(f"data drift: {len(zones)} busy zone(s) went silent: {zones[:10]}")

        model, version, tags = champion_model_with_tags()
        valid_mae = float(tags.get("valid_mae", "nan"))
        valid_wape = float(tags.get("valid_wape", "nan"))
        pred = np.clip(model.predict(cur[FEATURES]), 0, None)
        live_mae = mean_absolute_error(cur[TARGET], pred)
        live_wape = wape(cur[TARGET], pred)
        wape_ratio = live_wape / valid_wape if valid_wape == valid_wape and valid_wape else None
        report.update({"model_version": version, "valid_mae": round(valid_mae, 3),
                       "window_mae": round(live_mae, 3),
                       "mae_ratio": round(live_mae / valid_mae, 3) if valid_mae else None,
                       "valid_wape": round(valid_wape, 3), "window_wape": round(live_wape, 3),
                       "wape_ratio": round(wape_ratio, 3) if wape_ratio else None})
        if wape_ratio and wape_ratio > mon["error_ratio_threshold"]:
            report["alerts"].append(
                f"model drift: relative error {live_wape:.0%} is {wape_ratio:.1f}x the validation {valid_wape:.0%}")

    report["drift_detected"] = bool(report["alerts"])

    REPORTS_DIR.mkdir(exist_ok=True)
    suffix = "" if Path(data_path) == DATA_PATH else f"_{Path(data_path).stem}"
    out = REPORTS_DIR / f"drift_{report['window_start']}{suffix}.json"
    out.write_text(json.dumps(report, indent=2))
    if log:
        with mlflow.start_run(run_name=f"drift-check-{report['window_start']}"):
            mlflow.log_params({"window_start": report["window_start"], "data": str(data_path)})
            mlflow.log_metrics({f"psi_{k}": v for k, v in report.get("psi", {}).items()})
            for k in ("window_mae", "mae_ratio", "window_wape", "wape_ratio"):
                if report.get(k) is not None:
                    mlflow.log_metric(k, report[k])
            mlflow.log_metric("n_silent_zones", len(report.get("silent_zones", [])))
            mlflow.set_tag("drift_detected", report["drift_detected"])
            mlflow.log_artifact(str(out))

    status = "DRIFT DETECTED" if report["drift_detected"] else "OK"
    print(f"[{status}] window {report['window_start']} (+{mon['window_days']}d)")
    for a in report["alerts"]:
        print("  ALERT:", a)
    print(f"  report: {out}")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True, help="first day of the window to check, e.g. 2020-03-16")
    p.add_argument("--data", default=str(DATA_PATH))
    a = p.parse_args()
    sys.exit(1 if check(a.start, Path(a.data))["drift_detected"] else 0)
