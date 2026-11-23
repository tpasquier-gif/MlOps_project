"""Retraining trigger: run the drift check, and if drift is detected, retrain and
promote the new model ONLY if it beats the production model on the most recent data.

Usage:
    python -m src.monitoring.retrain_trigger --start 2020-04-06
    python -m src.monitoring.retrain_trigger --start 2020-04-06 --dry-run   # check only
    python -m src.monitoring.retrain_trigger --start 2019-03-11 --data data/processed/hourly_incident.parquet

Decision logic:
    no drift                               -> do nothing
    drift, data quality problem            -> do NOT retrain on broken data; alert a human
    drift, challenger beats champion       -> promote challenger (new production model)
    drift, challenger not better           -> keep champion, alert a human
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from src.config import DATA_PATH, FEATURES, PARAMS, REPORTS_DIR, TARGET
from src.monitoring.drift import champion_model, check
from src.registry import promote
from src.train import load_period, train


def run(start: str, dry_run: bool = False, data_path: Path = DATA_PATH) -> dict:
    """Check drift on one window and decide: do nothing, block, promote a challenger or keep the champion."""
    report = check(start, data_path)
    decision = {"window_start": start, "drift_detected": report["drift_detected"], "alerts": report["alerts"]}

    if not report["drift_detected"]:
        decision["action"] = "none"
    elif report["quality_problems"]:
        decision["action"] = "blocked: data quality problem, fix the pipeline before retraining"
    elif dry_run:
        decision["action"] = "dry-run: would retrain"
    else:
        mon = PARAMS["monitoring"]
        window_end = pd.Timestamp(start) + pd.Timedelta(days=mon["window_days"] - 1)
        holdout_start = window_end - pd.Timedelta(days=mon["retrain_holdout_days"] - 1)
        train_start = window_end - pd.Timedelta(days=mon["retrain_lookback_days"] - 1)
        train_end = holdout_start - pd.Timedelta(days=1)

        champ, champ_version, _ = champion_model()
        holdout = load_period(holdout_start, window_end)
        champ_mae = mean_absolute_error(holdout[TARGET], np.clip(champ.predict(holdout[FEATURES]), 0, None))

        new = train(str(train_start.date()), str(train_end.date()),
                    str(holdout_start.date()), str(window_end.date()),
                    promote=False, reason=f"drift detected on {start}")
        decision.update({"champion_version": champ_version, "champion_holdout_mae": round(champ_mae, 3),
                         "challenger_version": new["version"],
                         "challenger_holdout_mae": round(new["valid_mae"], 3)})

        if new["valid_mae"] < champ_mae:
            promote(new["version"], reason=f"retrained after drift on {start}: "
                                           f"MAE {new['valid_mae']:.2f} < {champ_mae:.2f}")
            decision["action"] = f"promoted v{new['version']} (call POST /reload on the API)"
        else:
            decision["action"] = "kept champion: challenger not better, needs human review"

    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / f"decision_{start}.json").write_text(json.dumps(decision, indent=2))
    print("DECISION:", decision["action"])
    return decision


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--data", default=str(DATA_PATH), help="data file to check (e.g. an injected incident)")
    a = p.parse_args()
    run(a.start, a.dry_run, Path(a.data))
