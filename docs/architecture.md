# MLOps Architecture Design Document

> **Instructions:** Complete each section below as you implement Milestones 1–4. Replace all `<!-- TODO: ... -->` placeholders with your concrete implementation choices, model comparison results, and Grafana evidence.

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    Raw["Parquet Splits (T0 / T1 / T2)"] --> Spark["PySpark Feature Engineering"]
    Spark --> MinIO[("MinIO: feast-offline")]
    MinIO --> Feast["Feast Feature Store"]
    Feast --> Redis[("Redis Online Store")]
    Feast --> Train["02_train_model.py (Temporal Split)"]
    Train --> MLflow["MLflow Tracking & Registry (@champion)"]
    MLflow --> MinIOArt[("MinIO: mlflow artifacts")]
    MLflow --> Infer["03_batch_inference.py"]
    Raw --> Infer
    Infer --> Preds["Predictions Parquet (T1 / T2)"]
    Preds --> Monitor["04_drift_monitoring.py (Evidently 0.7)"]
    Monitor --> Pushgw["Prometheus Pushgateway"]
    Pushgw --> Prom["Prometheus"]
    Monitor --> PG[("Postgres: mlops_monitoring.drift_runs")]
    Prom --> Grafana["Grafana Dashboard & Alerts"]
    PG --> Grafana
```

---

## 2. Feast Point-in-Time Join & Leakage Prevention (Milestone 1)

1. **Rolling windows (`src/common/features.py`, shared by training and inference).** Windows are `Window.partitionBy("emp_id").orderBy("event_timestamp")` with `rowsBetween(-6, 0)` (7d) and `rowsBetween(-29, 0)` (30d). There is one snapshot per employee per day, so 7 / 30 rows are 7 / 30 calendar days. The upper bound is `currentRow`, so a row only ever aggregates itself and earlier days: no future value can leak into a feature.
2. **Feast definitions (`feature_repo/features.py`).** Entity `emp_id` (join key `emp_id`, string). `FileSource` on MinIO with `timestamp_field="event_timestamp"` and `created_timestamp_column="created_timestamp"` (set to the build time, used to break ties between rows with the same event time). FeatureView `employee_churn_features` with 18 fields, TTL 365 days, `online=True`.
3. **Point-in-time join.** `02_train_model.py` passes an entity dataframe (`emp_id`, `event_timestamp`, label) to `store.get_historical_features()`. For each entity row Feast takes the latest feature row with `event_timestamp <=` the entity timestamp (and within the TTL), so the label row never sees features from its own future. `01_build_features.py` also materialises the latest values to Redis for online lookups.

- **Offline Store URI:** `s3://feast-offline/features/employee_churn_features.parquet`
- **Online Store:** Redis (`redis:6379`)
- **Rolling Features Implemented:** `avg_daily_hours_7d`, `avg_daily_hours_30d`, `overtime_days_7d` (days with `daily_hours > 9`), `weekend_work_days_30d`, `avg_billable_ratio_30d`.

---

## 3. Experiment Comparison & Champion Promotion Policy (Milestone 2)

Both families run in the same scikit-learn pipeline (median imputation, one-hot categoricals) on the Feast training frame, split strictly by time: train < `2026-05-15` <= validation (158,434 / 52,617 rows, 1.42% / 1.93% positives). Each model's decision threshold is tuned for profit on the last weeks of the training window, never on validation. `notebooks/sandbox.ipynb` holds the exploration; `src/02_train_model.py` is the automated version. Business Profit = TP x EUR 13,000 - FP x EUR 2,000.

| Model | Temporal Split Cutoff | Validation ROC-AUC | Validation F1 | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | `0.858` | `0.213` | `478,000` (TP 414, FP 2,452) | No |
| LightGBM (Challenger) | `2026-05-15` | `0.823` | `0.301` | **`2,459,000`** (TP 247, FP 376) | **Yes, version 1** |

- **Promotion Gate Logic:** Business Profit on the validation window decides; on an exact tie the higher ROC-AUC wins, and an equal challenger never replaces the champion (re-running training is idempotent). The current `@champion` is re-scored on the same validation window before comparing. If `MlflowClient().get_model_version_by_alias()` raises because no `@champion` exists yet, the best candidate is promoted directly (`set_registered_model_alias`). LightGBM wins on profit despite the lower ROC-AUC because it is far more precise at the profit-tuned threshold (40% vs 14% precision), and each false alarm costs EUR 2,000.

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

`src/04_drift_monitoring.py` compares each scored batch against **T0 scored by the same `@champion`** (`data/predictions_T0_reference.parquet`, written by `make infer`), so `prediction_proba` has a baseline. It monitors the 16 raw input columns plus `prediction_proba` with one Evidently 0.7 report (`DataDriftPreset(method="psi")`, `ValueDrift(prediction_proba)`, `MissingValueCount(enps_score)`), pushes the gauges to the Pushgateway (`job=corptech_churn_drift`, `batch=<name>`) and writes one row per run to `drift_runs`.

**Alert rule (`mlops_dataset_drift_detected = 1`)** fires when any of these holds:

| Trigger | Threshold | Why |
| :--- | :---: | :--- |
| Share of drifted columns (each PSI ≥ 0.1, Evidently's default) | ≥ 0.30 | broad dataset drift |
| PSI on `prediction_proba` | ≥ 0.20 | prediction drift |
| PSI of any single non-calendar input | ≥ 0.25 | the standard "significant shift" PSI cut-off |

The third trigger is needed: T2's `daily_hours` PSI is 4.4, yet it is only 4 of 17 columns (share 0.235), so a share-only rule never alerts. `tenure_years` and `months_since_promotion` are excluded from that trigger because they grow with the calendar by construction: any batch after the reference window shifts them (T1 already has PSI 0.23 and 0.71). They are still pushed to Grafana and counted in the drifted share.

### Results (run 2026-12-18, champion = `corptech_employee_churn` v1, LightGBM)

| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | `0` (STABLE) | `0.118` (2/17) | `0.087` | `0.000` | `5.283` | `0.0741` |
| `T2_drift` | `1` (DRIFT) | `0.235` (4/17) | `0.131` | `0.150` (3,117 NULLs) | `7.396` | `0.0496` |

| Feature PSI vs T0 | `T1_normal` | `T2_drift` |
| :--- | :---: | :---: |
| `daily_hours` | `0.0043` | **`4.4115`** |
| `months_since_promotion` | `0.7051` | `0.7051` |
| `tenure_years` | `0.2331` | `0.2331` |
| every other input | `< 0.013` | `< 0.013` |

Grafana: for T1 alone both alert rules stay `Normal`; after T2 is pushed, **Dataset Drift Detected** and **Upstream eNPS Missing Values Spike** are both `Firing`. The numbers match `docs/SANITY_CHECKS.md` Checkpoint 6 (`daily_hours` PSI 0.0043 / 4.4115, 3,117 NULLs).

### Diagnosis

1. **Covariate shift in `daily_hours` (+40%, mean 5.28 → 7.40 h).** This is the real drift. It also flows into the rolling features (`avg_daily_hours_7d/30d`, `overtime_days_7d`).
2. **Upstream data-quality bug: 15% of `enps_score` is NULL.** The eNPS PSI itself barely moves (0.011) because PSI is computed on the values that are present, which is exactly why the missing-value metric and its separate alert exist.
3. **Cold-start rolling windows (a pipeline artefact, not drift).** T2 starts on 1 August and no July data precedes it in the history table (T0 ends 30 June, so Milestone 3's 29-day warm-up finds nothing). Every 7d/30d window in early August is built from only a few days, so counts such as `weekend_work_days_30d` collapse (mean 0.17 vs 0.51) and `avg_daily_hours_30d` sees only the inflated August hours. To separate this from the real drift, T2 was re-scored with T1 as warm-up history (`--history data/raw_T1_prod_normal.parquet`, diagnostic only, not pushed):

   | T2 scoring | Mean predicted prob | Prediction PSI | Flagged rows |
   | :--- | :---: | :---: | :---: |
   | Cold windows (pipeline as run) | `0.0496` | `0.131` | `0.38%` |
   | Warm windows (T1 history) | `0.0785` | `0.078` | `0.98%` |

   So most of T2's prediction shift, and the *drop* in predicted churn, comes from the cold start, not from the drift. With warm windows the champion barely reacts to +40% hours: prediction PSI stays under every threshold. That is the main lesson of this milestone: **monitoring predictions alone would have missed T2**; the alert comes from input PSI and the missing-value check.

**Why `03_batch_inference.py` does not fail on T2.** The champion is a scikit-learn pipeline with `SimpleImputer(strategy="median")` in front of the classifier, and the batch matches the registered signature (same columns, float64 dtypes, NULLs as NaN). The 3,117 NULL eNPS rows are silently filled with the T0 median and the shifted hours are valid numbers, so scoring succeeds and returns plausible-looking but shifted probabilities. Nothing in the inference path checks distributions; that is the job of Milestone 4.

**Caveat on the reference.** The T0 reference is scored in-sample (the model was trained on most of T0), so its probabilities are a little sharper than on unseen data (3.2% flagged on T0 vs 0.6% on T1). This inflates prediction PSI slightly for every batch (T1 = 0.087). A cleaner reference would be the validation window only (from 2026-05-15) or out-of-fold scores.

### Remediation

1. **Fix upstream first, do not retrain on broken data.** Add a data-quality gate before scoring that blocks the batch (or marks its predictions untrusted) when `enps_score` NULLs exceed 5%, and raise it with the survey ingestion owners. Retraining on T2 would teach the model that missing eNPS is normal.
2. **Fix the warm-up gap.** Production scoring must read the last 29 days of snapshots from the feature store (or the previous production batch), not just the T0 table, so rolling windows are never cold. The 30d features should also be NULL, not a partial average, until a window is full.
3. **Confirm the `daily_hours` shift is real** (e.g. a new timesheet policy vs a unit or ingestion bug). If real and persistent, collect labels for August, retrain on a window that includes it, and promote only through the Milestone 2 gate.
4. **Keep the alert useful:** keep calendar features out of the trigger, and re-baseline the reference after each retrain.

### Grafana Dashboard Screenshots

Saved under `docs/images/` (steps to reproduce both states are in `docs/runbook.md`, Milestone 4 section):

- **Healthy Batch (`T1_normal`):** only T1 pushed: status STABLE, drifted share 11.8%, prediction PSI 0.087, eNPS missing 0%, both alert rules `Normal`.

  ![Grafana dashboard, T1 only](./images/grafana_T1_normal.png)
  ![Alert rules, T1 only](./images/grafana_alerts_T1_normal.png)

- **Drift & DQ Alert (`T2_drift`):** T1 and T2 pushed: T2 shows DRIFT ALERT, drifted share 23.5%, prediction PSI 0.131, eNPS missing 15.0%; **Dataset Drift Detected** and **Upstream eNPS Missing Values Spike** are `Firing`.

  ![Grafana dashboard, T1 and T2](./images/grafana_T2_drift.png)
  ![Alert rules, T2 firing](./images/grafana_alerts_T2_drift.png)
