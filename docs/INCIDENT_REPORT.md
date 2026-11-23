# Incident report: demand collapse, March–April 2020

## Summary
Taxi demand in New York fell by 97 % in two weeks at the start of the COVID-19 lockdown.
Our monitoring flagged the production model one week before the demand distribution moved,
raised data-drift alerts from the week of 16 March, and the retraining trigger replaced the
model on 13 April 2020 after checking that the new one was better. A rollback was rehearsed
and takes under 3 seconds. Two injected incidents (silent zones, broken column) were also
detected, and the broken data correctly blocked retraining.

## Timeline (real TLC data, simulated as if live)
| Week / step | Event |
|---|---|
| — | Production model **v1** (trained Jan–Feb 2019): validation MAE 5.00, WAPE 12.4 % |
| 2020-02-10 | Drift check: OK (PSI 0.015, WAPE ratio 1.1) |
| 2020-03-09 | **First alert, model drift**: relative error 25 % = 2.0× validation. Demand already −44 % |
| 2020-03-16 | **Data drift**: PSI(demand) 0.475 > 0.2, plus model drift (WAPE ratio 9.1) |
| 2020-03-23 → 04-06 | Alerts every week, PSI up to 1.54, mean demand 1.2 pickups / zone / h |
| 2020-04-13 | `retrain_trigger`: challenger **v2** trained on the last 8 weeks, compared on the last 3 days |
| 2020-04-13 | Holdout MAE: champion v1 **0.646**, challenger v2 **0.554** → **v2 promoted** |
| 2020-04-20 | Drift check on v2: WAPE ratio 0.93 → model back to normal error |
| Rehearsal | `registry rollback` v2 → v1 in **2.6 s**, then v2 promoted back |

## Detection
- **Fired:** model drift (WAPE ratio > 1.5) from 9 March; data drift (PSI > 0.2 on demand,
  lag_1, lag_24) from 16 March.
- **Did not fire:** plain MAE. It went *down* (5.2 → 0.66) because demand collapsed. This is why
  model drift is measured relative to demand (WAPE), a change we made after seeing the real data.
- **Did not fire:** silent zones. Busy zones kept a few pickups, so none reached exactly 0.
- Reports: `reports/drift_<week>.json`, MLflow experiment `monitoring`. Full table in
  `docs/drift_results.md`.

## Impact
With v1 still in production, the error was 113 % of actual demand in the weeks of 16 and
23 March: the model kept predicting normal traffic. Every zone was affected.

## Response
```
python -m src.monitoring.retrain_trigger --start 2020-04-13
curl -X POST localhost:8000/reload        # API now serves v2
```
Why a retrain and not a rollback: no earlier version knew the new regime, so rolling back would
not help. The challenger was only promoted because it beat the champion on recent data it had
not seen (0.554 vs 0.646 MAE).

## Injected incidents (week of 11 March 2019)
| Scenario | Command | Result |
|---|---|---|
| 5 busiest zones go silent (feed failure) | `inject_drift --scenario silent_zones` | Alert: zones 161, 162, 186, 236, 237 went silent |
| `lag_1` becomes −999 (upstream bug) | `inject_drift --scenario broken_column` | Alert: negative values. `retrain_trigger` → **blocked**, no retrain on broken data |

## Root cause
Real: COVID-19 stay-at-home orders in New York (from 22 March 2020; demand was already falling
the week before). Injected: simulated feed failure and schema bug.

## What we would improve
- Move the PSI reference period forward after a retrain, so alerts stop once the new model is in place.
- Run the drift check on a schedule (cron / GitHub Actions) instead of by hand.
- Call `/reload` automatically after a promotion, and send alerts to a team channel.
- Per-zone thresholds: small zones are noisy, big zones matter more.
