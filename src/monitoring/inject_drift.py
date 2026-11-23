"""Inject an artificial drift event into a copy of the data (for the incident simulation).

Scenarios:
    silent_zones   - the 5 busiest zones report 0 pickups (e.g. a sensor / feed failure)
    collapse       - demand drops by 80% everywhere (like COVID, but on demand)
    broken_column  - lag_1 becomes negative garbage (an upstream schema / unit bug)

Usage:
    python -m src.monitoring.inject_drift --scenario silent_zones --start 2019-12-01
    python -m src.monitoring.drift --start 2019-12-01 --data data/processed/hourly_incident.parquet

The original data file is never modified.
"""
import argparse

import pandas as pd

from src.config import DATA_PATH, PARAMS

OUT = DATA_PATH.parent / "hourly_incident.parquet"
LAG_COLS = ["lag_1", "lag_2", "lag_3", "lag_24", "lag_168"]


def inject(scenario: str, start: str) -> None:
    """Write a copy of the data where the chosen problem happens during the window."""
    df = pd.read_parquet(DATA_PATH)
    w = pd.Timestamp(start)
    in_window = (df["hour"] >= w) & (df["hour"] < w + pd.Timedelta(days=PARAMS["monitoring"]["window_days"]))

    if scenario == "silent_zones":
        top = df.groupby("PULocationID")["pickups"].mean().nlargest(5).index
        mask = in_window & df["PULocationID"].isin(top)
        df.loc[mask, ["pickups", "target"] + LAG_COLS] = 0
        print(f"Zones {list(top)} set to 0 pickups")
    elif scenario == "collapse":
        cols = ["pickups", "target"] + LAG_COLS
        df.loc[in_window, cols] = (df.loc[in_window, cols] * 0.2).round()
        print("Demand reduced by 80%")
    elif scenario == "broken_column":
        df.loc[in_window, "lag_1"] = -999
        print("lag_1 replaced by -999")
    else:
        raise SystemExit(f"unknown scenario {scenario}")

    df.to_parquet(OUT, index=False)
    print(f"Incident data written to {OUT} (window starting {start})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", choices=["silent_zones", "collapse", "broken_column"], required=True)
    p.add_argument("--start", required=True)
    a = p.parse_args()
    inject(a.scenario, a.start)
