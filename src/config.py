"""Shared configuration: reads params.yaml and .env, sets up MLflow."""
import hashlib
import os
import subprocess
from pathlib import Path

import mlflow
import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text())
DATA_PATH = Path(os.getenv("DATA_PATH", ROOT / "data" / "processed" / "hourly.parquet"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", ROOT / "reports"))
MODEL_NAME = PARAMS["model"]["name"]
CHAMPION = "champion"  # Registry alias of the model served in production

FEATURES = [
    "PULocationID", "lag_1", "lag_2", "lag_3", "lag_24", "lag_168",
    "hour_of_day", "day_of_week", "is_weekend",
]
TARGET = "target"


def setup_mlflow(experiment: str) -> None:
    """Point MLflow to the tracking store (from .env or local SQLite) and pick the experiment."""
    uri = os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)


def git_commit() -> str:
    """Return the current git commit hash, so each run records which code produced it."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def git_is_dirty() -> bool:
    """True if src/ or params.yaml have uncommitted changes (the commit hash alone is not enough then)."""
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src", "params.yaml"],
            cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
        )
        return bool(out.strip())
    except Exception:
        return True


def file_md5(path: Path) -> str:
    """Return the md5 fingerprint of a file, so each run records which data it used."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
