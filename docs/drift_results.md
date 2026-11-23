# Drift results on real NYC TLC data

Production model v1 was trained on 8 Jan – 28 Feb 2019 and validated on March 2019
(validation MAE 5.00 pickups/h, WAPE 12.4 %, naive baseline MAE 9.30).
Each row is one 7-day window checked with `python -m src.monitoring.drift --start <date>`.

| Week starting | Mean pickups / zone / h | PSI (demand) | MAE | WAPE | WAPE ÷ validation | Alerts |
|---|---|---|---|---|---|---|
| 2019-03-11 (normal) | 41.6 | 0.000 | 5.19 | 12.5 % | 1.0 | none |
| 2020-02-10 (pre-COVID) | 34.9 | 0.015 | 4.66 | 13.3 % | 1.1 | none |
| 2020-03-09 | 22.6 | 0.044 | 5.66 | 25.1 % | **2.0** | model drift |
| 2020-03-16 (lockdown) | 5.2 | **0.475** | 5.88 | 113 % | **9.1** | data + model drift |
| 2020-03-23 | 1.6 | **1.429** | 1.86 | 114 % | **9.2** | data + model drift |
| 2020-04-06 | 1.2 | **1.543** | 0.66 | 57 % | **4.6** | data + model drift |

Reference for PSI: March 2019 (mean 40.2 pickups / zone / h). Thresholds: PSI > 0.2, WAPE ratio > 1.5.

**Reading.** The model's relative error doubled the week of 9 March 2020, one week before the
demand distribution itself moved (PSI crosses 0.2 the week of 16 March). Plain MAE would have
missed the whole incident: it *fell* from 5.2 to 0.7 because there were 35× fewer pickups,
which is why the model-drift check uses WAPE (error ÷ demand).

After the retrain trigger promoted v2 (see `INCIDENT_REPORT.md`), the week of 20 April 2020 has a
WAPE ratio of 0.93 for v2: the model is back to its expected error. PSI still alerts because the
reference is March 2019; after a retrain, the reference period should move with the model
(listed as a next step).

Source: NYC Taxi & Limousine Commission, Yellow Taxi Trip Records,
https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
