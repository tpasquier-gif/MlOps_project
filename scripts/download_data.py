"""Download NYC TLC yellow taxi trip records (one Parquet file per month).

Source: NYC Taxi & Limousine Commission (TLC) Trip Record Data
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

Usage:
    python scripts/download_data.py                      # the months listed in params.yaml
    python scripts/download_data.py --months 2019-01 2019-02
"""
import argparse
from pathlib import Path
from urllib.request import urlretrieve

import yaml

ROOT = Path(__file__).resolve().parent.parent
BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{month}.parquet"
RAW_DIR = ROOT / "data" / "raw"


def main(start: str, end: str) -> None:
    """Download every month between start and end that is not already in data/raw."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for month in pd.period_range(start, end, freq="M"):
        m = month.strftime("%Y-%m")
        out = RAW_DIR / f"yellow_tripdata_{m}.parquet"
        if out.exists():
            print(f"[skip] {out.name} already exists")
            continue
        print(f"[download] {m}")
        tmp = out.with_suffix(".part")
        urlretrieve(BASE_URL.format(month=m), tmp)
        tmp.rename(out)  # only complete files get the final name


if __name__ == "__main__":
    params = yaml.safe_load((ROOT / "params.yaml").read_text())["data"]
    p = argparse.ArgumentParser()
    p.add_argument("--months", nargs="+", default=params["months"])
    args = p.parse_args()
    main(args.months)
