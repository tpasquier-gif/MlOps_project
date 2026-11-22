"""Aggregate raw trips into one row per (pickup zone, hour) and add features.

Usage:
    python -m src.prepare
Output:
    data/processed/hourly.parquet
"""
from pathlib import Path

import pandas as pd

from src.config import DATA_PATH, ROOT

RAW_DIR = ROOT / "data" / "raw"


def load_month(path: Path) -> pd.DataFrame:
    """Read one monthly TLC file and count the pickups per zone and hour."""
    df = pd.read_parquet(path, columns=["tpep_pickup_datetime", "PULocationID"])
    # Keep only trips that belong to the file's month (raw files contain a few bad dates)
    month = pd.Period(path.stem.split("_")[-1], freq="M")
    ts = df["tpep_pickup_datetime"]
    df = df[(ts >= month.start_time) & (ts <= month.end_time)].copy()
    df["hour"] = df["tpep_pickup_datetime"].dt.floor("h")
    return df.groupby(["PULocationID", "hour"]).size().rename("pickups").reset_index()


def build_features(agg: pd.DataFrame) -> pd.DataFrame:
    """agg has columns PULocationID, hour, pickups. Returns the modelling table.

    The months on disk may have gaps (e.g. 2019 then 2020). Hours are filled with 0
    only inside each month that is present, and a lag or target that would reach
    across a gap is left empty, so the row is dropped instead of mixing two periods.
    """
    # Fill missing hours with 0 pickups, month by month, for every zone
    zones = agg["PULocationID"].unique()
    months = agg["hour"].dt.to_period("M").unique()
    hours = pd.DatetimeIndex(sorted(set().union(*[
        pd.date_range(m.start_time, m.end_time.floor("h"), freq="h") for m in months])))
    full = pd.MultiIndex.from_product([zones, hours], names=["PULocationID", "hour"])
    agg = agg.set_index(["PULocationID", "hour"]).reindex(full, fill_value=0).reset_index()
    agg = agg.sort_values(["PULocationID", "hour"]).reset_index(drop=True)

    g = agg.groupby("PULocationID")
    one_hour = pd.Timedelta(hours=1)

    def shifted(steps: int) -> pd.Series:
        """Pickups `steps` rows away, or NaN if that row is not exactly `steps` hours away."""
        values = g["pickups"].shift(steps)
        when = g["hour"].shift(steps)
        return values.where(agg["hour"] - when == steps * one_hour)

    # Lag features (recent hours) + calendar features
    for lag in (1, 2, 3, 24, 168):
        agg[f"lag_{lag}"] = shifted(lag - 1)  # lag_1 = pickups in the current hour
    agg["hour_of_day"] = agg["hour"].dt.hour
    agg["day_of_week"] = agg["hour"].dt.dayofweek
    agg["is_weekend"] = (agg["day_of_week"] >= 5).astype(int)

    # Target: pickups in the NEXT hour
    agg["target"] = shifted(-1)
    return agg.dropna().reset_index(drop=True)


def main() -> None:
    """Aggregate all raw files, build the features and save data/processed/hourly.parquet."""
    files = sorted(RAW_DIR.glob("yellow_tripdata_*.parquet"))
    if not files:
        raise SystemExit("No raw files: run `python scripts/download_data.py` (or `dvc pull`) first")
    agg = pd.concat([load_month(f) for f in files], ignore_index=True)
    # Drop zones 264/265 (TLC "Unknown" / "Outside of NYC")
    agg = agg[agg["PULocationID"] < 264]
    out = build_features(agg)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(DATA_PATH, index=False)
    print(f"Saved {len(out):,} rows ({out['PULocationID'].nunique()} zones) to {DATA_PATH}")


if __name__ == "__main__":
    main()
