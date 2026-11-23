"""Tests for the data pipeline, the time split, drift detection and the retraining trigger."""
import pandas as pd

from tests.conftest import synthetic_hourly


def test_target_is_next_hour_no_leakage():
    df = synthetic_hourly()
    z = df[df["PULocationID"] == 132].reset_index(drop=True)
    # target of hour t must equal pickups of hour t+1
    assert (z["target"].iloc[:-1].values == z["pickups"].iloc[1:].values).all()
    # lag_1 is the current hour, lag_2 the previous one: never the future
    assert (z["lag_1"] == z["pickups"]).all()
    assert (z["lag_2"].iloc[1:].values == z["pickups"].iloc[:-1].values).all()


def test_gap_between_months_never_mixes_periods():
    """With Jan 2019 and Mar 2019 only, no lag or target may reach across February."""
    import numpy as np
    from src.prepare import build_features
    hours = pd.concat([pd.Series(pd.date_range("2019-01-01", "2019-01-31 23:00", freq="h")),
                       pd.Series(pd.date_range("2019-03-01", "2019-03-31 23:00", freq="h"))])
    agg = pd.DataFrame({"PULocationID": 1, "hour": hours.values, "pickups": np.arange(len(hours))})
    out = build_features(agg)
    assert not ((out["hour"] >= "2019-02-01") & (out["hour"] < "2019-03-01")).any()
    first_march = out[out["hour"] >= "2019-03-01"].iloc[0]
    assert first_march["hour"] == pd.Timestamp("2019-03-07 23:00")  # needs 167 h of March history


def test_split_is_by_time():
    from src.config import PARAMS
    r = PARAMS["reference"]
    assert pd.Timestamp(r["train_end"]) < pd.Timestamp(r["valid_start"])
    assert pd.Timestamp(r["valid_end"]) < pd.Timestamp(PARAMS["drift"]["start"])


def test_model_beats_naive_baseline(trained_model):
    assert trained_model["valid_mae"] < trained_model["valid_baseline_mae"]


def test_run_logs_git_commit_and_data_hash(trained_model):
    import mlflow
    tags = mlflow.get_run(trained_model["run_id"]).data.tags
    assert "git_commit" in tags and len(tags["data_md5"]) == 32


def test_no_drift_on_normal_week(trained_model):
    from src.monitoring.drift import check
    assert not check("2019-12-02", log=False)["drift_detected"]


def test_drift_on_covid_week(trained_model):
    from src.monitoring.drift import check
    report = check("2020-03-23", log=False)
    assert report["drift_detected"]
    assert any("PSI(target)" in a for a in report["alerts"])


def test_injected_silent_zone_is_detected(trained_model, tmp_path, monkeypatch):
    from src.monitoring import inject_drift
    from src.monitoring.drift import check
    monkeypatch.setattr(inject_drift, "OUT", tmp_path / "incident.parquet")
    inject_drift.inject("silent_zones", "2019-12-02")
    report = check("2019-12-02", data_path=tmp_path / "incident.parquet", log=False)
    assert report["silent_zones"]


def test_broken_column_blocks_retraining(trained_model, tmp_path, monkeypatch):
    from src.monitoring import inject_drift
    from src.monitoring.drift import check
    monkeypatch.setattr(inject_drift, "OUT", tmp_path / "incident.parquet")
    inject_drift.inject("broken_column", "2019-12-02")
    report = check("2019-12-02", data_path=tmp_path / "incident.parquet", log=False)
    assert report["quality_problems"]


def test_retrain_trigger_promotes_better_model(trained_model):
    from mlflow.tracking import MlflowClient
    from src.config import CHAMPION, MODEL_NAME
    from src.monitoring.retrain_trigger import run

    decision = run("2020-04-06")
    assert decision["drift_detected"]
    assert decision["action"].startswith("promoted")
    champ = str(MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION).version)
    assert champ == decision["challenger_version"]
