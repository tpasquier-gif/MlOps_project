# NYC Taxi Demand: a production ML system (MLOps layer)

Forecast the number of yellow-taxi pickups **per zone for the next hour**, and run that model
like a real service: **reproducible, monitored, and reversible**.

> Data source: NYC Taxi & Limousine Commission (TLC), Trip Record Data,
> https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
> Raw files are **not** committed: `scripts/download_data.py` + DVC reproduce them.

## Architecture

```mermaid
flowchart LR
    TLC[(NYC TLC<br/>Parquet files)] -->|download_data.py| RAW[data/raw<br/>DVC]
    RAW -->|prepare.py| PROC[hourly.parquet<br/>zone x hour, DVC]
    PROC -->|train.py| MLF[MLflow Tracking<br/>params, metrics,<br/>git commit, data hash]
    MLF --> REG[MLflow Model Registry<br/>alias: champion]
    REG -->|models:/taxi-demand@champion| API[FastAPI<br/>/predict]
    PROC --> DRIFT[drift.py<br/>PSI, silent zones,<br/>error ratio]
    REG --> DRIFT
    DRIFT -->|alert| TRIG[retrain_trigger.py]
    TRIG -->|challenger better| REG
    REG -->|registry.py rollback| REG
```

| Requirement | Where |
|---|---|
| Experiment tracking (params, metrics, git commit, data hash) | `src/train.py` |
| Data versioning | DVC: `dvc.yaml`, `dvc.lock` |
| Model versioning | MLflow Model Registry (`taxi-demand`, alias `champion`) |
| API + integration tests | `api/main.py`, `tests/` |
| Drift monitoring | `src/monitoring/drift.py` |
| Retraining trigger | `src/monitoring/retrain_trigger.py` |
| Rollback procedure | `src/registry.py` + `POST /reload` |
| Incident simulation | `src/monitoring/inject_drift.py`, `docs/INCIDENT_REPORT.md` |

## Quick start (fresh clone)

Requires **Python 3.11+** and **Git**.

```bash
git clone <this repo> && cd <repo>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env

# 1. Get the data + train the first model (download -> prepare -> train)
dvc repro                          # first run downloads 6 months of TLC data (~470 MB)

# 2. Check the tests
pytest -q

# 3. Start the API (docs on http://localhost:8000/docs)
uvicorn api.main:app --reload

# 4. See experiments and the registry (http://localhost:5000)
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

If someone already pushed the data to the shared DVC remote, `dvc pull` replaces the download.

## Day-to-day commands

| What | Command |
|---|---|
| Train a model (not deployed) | `python -m src.train` |
| Train and deploy it | `python -m src.train --promote` |
| List model versions | `python -m src.registry list` |
| Deploy a given version | `python -m src.registry promote 3` |
| **Roll back** to the previous version | `python -m src.registry rollback` then `curl -X POST localhost:8000/reload` |
| Check drift on a week | `python -m src.monitoring.drift --start 2020-03-16` |
| Drift check + retrain if needed | `python -m src.monitoring.retrain_trigger --start 2020-04-06` |
| Inject an incident | `python -m src.monitoring.inject_drift --scenario silent_zones --start 2019-12-02` |

All settings (dates, thresholds, model parameters) are in **`params.yaml`**.

## Example request

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "zone": 161, "hour": "2019-12-02T08:00:00",
  "lag_1": 180, "lag_2": 150, "lag_3": 90, "lag_24": 175, "lag_168": 170}'
```
`lag_1` = pickups in the current hour, `lag_2` = previous hour, `lag_3` = two hours ago,
`lag_24` / `lag_168` = the target hour yesterday / last week.

## Data and modelling choices

- **Task**: trips aggregated to one row per (zone, hour). Target = pickups in the next hour.
  Features: recent hours (lags), calendar (hour, weekday, weekend), zone id.
- **Data**: 6 monthly files, Jan–Mar 2019 (normal demand) and Feb–Apr 2020 (COVID collapse),
  ~470 MB in total. Hours are only filled inside months that exist, and a lag never reaches
  across the gap between 2019 and 2020 (tested).
- **Split by time, never at random**: train 8 Jan – 28 Feb 2019, validate March 2019.
- **Reference period**: March 2019. **Drift period**: March–April 2020.
- **Model**: `HistGradientBoostingRegressor`: fast, robust, no scaling needed. Always compared to a
  naive baseline ("next hour = this hour"); a model that does not beat it is useless.
- **Metrics**: MAE (in pickups, easy to explain), RMSE (penalises big misses), WAPE (error ÷ demand,
  comparable between busy and quiet periods), baseline MAE.

## Results (real data)

| | MAE (pickups / zone / h) | WAPE |
|---|---|---|
| Naive baseline "next hour = this hour" (March 2019) | 9.30 | — |
| **Model v1** (March 2019) | **5.00** | **12.4 %** |
| Model v1 during lockdown (week of 23 March 2020) | 1.86 | 114 % |
| **Model v2** after automatic retrain (holdout, mid-April 2020) | **0.55** | 51 % |

Drift, week by week: [`docs/drift_results.md`](docs/drift_results.md). Incident: [`docs/INCIDENT_REPORT.md`](docs/INCIDENT_REPORT.md).

## Monitoring and drift

| Check | Signal | Threshold (`params.yaml`) |
|---|---|---|
| Data quality | missing columns, negative values, empty window | any → alert, **retraining blocked** |
| Data drift | PSI of demand and lag features vs. reference | PSI > 0.2 |
| Silent zones | busy zone (≥5 pickups/h) reports 0 for the whole window | any |
| Model drift | production-model WAPE on the window / its validation WAPE (MAE is reported too, but shrinks when demand collapses) | > 1.5 |

Each check writes a JSON report in `reports/` and is logged as a run in the MLflow experiment `monitoring`.

**Retraining policy**: on drift, train a *challenger* on the last 8 weeks, compare it with the
*champion* on the last 3 days, and promote it only if it is better. Broken data never triggers a retrain.

**Rollback**: production = the Registry alias `champion`. Rolling back = moving the alias to the
previous version (history in `reports/promotion_history.json`) and calling `POST /reload`.
No redeploy, takes seconds.

## Demo script (presentation)

```bash
uvicorn api.main:app                                         # terminal 1
python -m src.registry list                                  # 1. what is in production
curl -X POST localhost:8000/predict ...                      # 2. a request
python -m src.monitoring.drift --start 2020-03-16            # 3. drift alert (COVID)
python -m src.monitoring.retrain_trigger --start 2020-04-06  # 4. retrain + promote
curl -X POST localhost:8000/reload                           #    API now serves the new model
python -m src.registry rollback                              # 5. rollback
curl -X POST localhost:8000/reload                           #    back to the old version
```

## Team

| Member | Main area |
|---|---|
| Philomène Cholet | Data pipeline + DVC |
| Robin Cacarié | Training + MLflow tracking |
| Thomas Pasquier--Guillard | API + tests |
| Inès Simond-Charbinat | Drift monitoring + retraining |
| Lélia Hervy | Rollback, incident report, docs |
