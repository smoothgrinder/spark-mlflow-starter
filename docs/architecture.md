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

- **Offline Store URI:** `s3://feast-offline/features/employee_churn_features.parquet`
- **Online Store:** Redis (`redis:6379`)
- **Engineered Features Implemented:** `avg_daily_hours_7d`, `avg_daily_hours_30d`, `overtime_days_7d`, `weekend_work_days_30d`, `avg_billable_ratio_30d`, `hours_trend_7d_vs_30d`, `enps_change_30d`, `enps_vs_dept`, `hours_vs_dept_30d` (plus the helper column `history_days_30d`)

Code: `src/common/features.py` (feature logic, shared with batch inference), `src/01_build_features.py` (pipeline), `feature_repo/features.py` (Feast definitions).

### 2.1 Rolling windows

```python
Window.partitionBy("emp_id")
      .orderBy(F.col("event_timestamp").cast("long"))        # epoch seconds
      .rangeBetween(-(days - 1) * 86_400, 0)                  # days = 7 or 30
```

- The right edge is `0`, so a feature for day *D* only uses rows from day *D* and earlier.
  No value from a later day can leak into it.
- We use `rangeBetween` over calendar days instead of `rowsBetween(-6, 0)`. With `rowsBetween`,
  one missing day would make the "7-day" window reach 8 calendar days back. The T0 panel has
  exactly one row per employee per day, so both give the same numbers today. The range version
  stays correct if a day is ever missing, and `test_window_covers_calendar_days_not_rows`
  covers this case.
- `history_days_30d` counts the rows inside the 30-day window. For the first 29 days of the
  panel the 30-day features use a shorter history. Training keeps only rows with
  `history_days_30d == 30`, and batch inference prepends 29 days of history, so both stages
  see full windows. This column is not a model input.

### 2.2 Feature groups

| Group | Feature | Definition | Why it can separate leavers |
|---|---|---|---|
| Rolling | `avg_daily_hours_7d`, `avg_daily_hours_30d` | mean `daily_hours` over 7 / 30 days | sustained workload |
| Rolling | `overtime_days_7d` | days with `daily_hours > 9.0` in 7 days | acute overload |
| Rolling | `weekend_work_days_30d` | weekend days worked in 30 days | work-life balance |
| Rolling | `avg_billable_ratio_30d` | mean `billable_ratio` over 30 days | engagement on client work |
| Trend | `hours_trend_7d_vs_30d` | `avg_daily_hours_7d − avg_daily_hours_30d` | sudden change of workload (burn-out or disengagement) |
| Trend | `enps_change_30d` | today's `enps_score` − oldest `enps_score` in the 30-day window | satisfaction getting worse |
| Department | `enps_vs_dept` | `enps_score` − same-day mean of the department | unhappier than colleagues |
| Department | `hours_vs_dept_30d` | `avg_daily_hours_30d` − same-day department mean | carries more load than colleagues |

Department features use only the same day, so they use no more information than the
employee's own same-day values. Profile and survey attributes (`compa_ratio`,
`months_since_promotion`, `enps_score`, …) go into the feature view unchanged.

### 2.3 Feature selection experiment

We tested candidate features on T0 before adding them to the feature store:

- **Folds:** two time-based folds. The cutoffs were 2026-04-15 and 2026-05-15, each with 5 weeks
  of validation, a 30-day embargo before the cutoff, and full 30-day windows only.
- **Models:** LogisticRegression (`class_weight="balanced"`) and LightGBM.
- **Metrics:** ROC-AUC, PR-AUC, and the best business profit over thresholds. The profit is
  optimistic because the threshold is picked on validation. Here it only ranks the feature
  sets.

Mean over the two folds:

| Feature set | LogReg ROC-AUC | LogReg PR-AUC | LogReg profit (k EUR) | LightGBM ROC-AUC | LightGBM profit (k EUR) |
|---|---|---|---|---|---|
| Base: rolling + profile/survey | 0.843 | 0.125 | 796 | 0.763 | 371 |
| + `enps_vs_dept`, `hours_vs_dept_30d` | 0.838 | 0.121 | 843 | 0.762 | 314 |
| + the above + `enps_change_30d` | 0.835 | 0.120 | 863 | 0.758 | 398 |
| **+ the above + `hours_trend_7d_vs_30d` (chosen)** | **0.835** | **0.120** | **865** | **0.767** | **449** |
| + department headcount and departures in the last 30 days | 0.833 | 0.117 | 714 | 0.775 | 313 |
| + relative features + department attrition rate (30 days) | 0.788 | 0.095 | 684 | 0.758 | 445 |
| All 11 candidates | 0.801 | 0.102 | 591 | 0.790 | 248 |

Conclusions:

- Each training window has only 40–60 employees who leave, so ROC-AUC differences of ±0.01 are
  noise. We chose the feature set by profit and stability, not by the best single number.
- **Absolute department statistics** (headcount, recent departures, attrition rate) describe
  the time period more than the employee. Their distribution changes between folds: with the
  attrition rate, LogReg falls to 0.715 ROC-AUC on the first fold. We dropped them.
- **Relative and trend features** leave ROC-AUC unchanged and raise the best profit for both
  models: LogReg from 796k to 865k EUR (+9 %), LightGBM from 371k to 449k EUR (+21 %).
  Comparing an employee with colleagues removes differences between departments, and the
  trends capture change rather than level. We kept these four.
- The simple linear model beats LightGBM on every set. Milestone 2 takes this as its starting
  point.

### 2.4 Feast configuration

| Setting | Value | Reason |
|---|---|---|
| Entity | `employee`, join key `emp_id` (string) | one row per employee per day |
| `timestamp_field` | `event_timestamp` | the day the feature values describe |
| `created_timestamp_column` | `created_timestamp` = last `event_timestamp` of the build | tie-breaker for duplicate rows. It comes from the data, so a rerun writes identical rows |
| `ttl` | 7 days | a request with no row in the last week returns NULL instead of an old value |
| `online` | `True` | `materialize()` loads the latest row per employee into Redis |

The label `churned_within_30d` is never written to the feature table. It stays in the training
entity dataframe.

### 2.5 Point-in-time join during training

`get_historical_features(entity_df, features)` takes rows `(emp_id, event_timestamp[, label])`.
For each row it returns the latest feature row of that employee with
`feature.event_timestamp <= entity.event_timestamp` and not older than the TTL. Features for day
*D* use only days up to *D*, so a training row never sees later data.

The file offline store joins every entity row with the whole history of the employee. The full
T0 spine of 211,051 rows ran out of memory in one call, so `src/common/feast_utils.py` requests
it in chunks of 25,000. It then merges the result back by `(emp_id, event_timestamp)`. Feast does
not keep row order, and the merge makes sure each label stays attached to its own row.

### 2.6 Verification (runs at the end of every `01_build_features.py`)

| Check | Result on T0 |
|---|---|
| Full historical retrieval: one row back per row requested, no NULL engineered features | 211,051 requested → 211,051 returned, 0 NULLs |
| Request at 23:59 of a day returns that day's row, never the next day's | 2,000 sampled rows, all resolved to their own day |
| Request 8 days after the last row returns NULL (TTL) | all NULL |
| Redis value for an employee active on the last day equals the last offline row | all 9 features equal, lookup ≈ 60 ms |

Independent check: all 9 engineered features recomputed from scratch with pandas
(`rolling("7D")`, `rolling("30D")`, `groupby(["department", "event_timestamp"])`) on the
full T0 match the offline table (max abs diff < 1e-14).

Unit tests in `tests/test_features.py` cover hand-computed values, missing days, the history
counter, the rule that changing future days never changes past features, separation between
employees and between departments, and that the Spark and Feast feature lists match.

**Known limitations**

- The offline Parquet file is overwritten in place. A reader during the rewrite could fail.
  This is acceptable for a nightly batch job.
- The Redis store ignores rows that are not newer than the stored ones. Because each run
  rebuilds the whole table with the same last day, `sync_feast` clears the view in Redis
  before `materialize()`; otherwise changed features would never reach the online store.
- Feast does not apply the TTL to online reads, so Redis keeps serving the last materialized
  row. Online freshness should be checked separately, for example by comparing the served
  `event_timestamp` with the current date.

---

## 3. Experiment Comparison & Champion Promotion Policy (Milestone 2)

> Parts of the Milestone 2 code were written with an AI assistant (Claude) and reviewed by the team.

Code: `src/common/training.py` (pipelines, evaluation, MLflow logging), `src/common/churn_model.py`
(pyfunc wrapper), `src/common/model_eval.py` (profit, split, promotion gate),
`src/02_train_model.py` (pipeline), `notebooks/sandbox.ipynb` (the same comparison, interactive).

### 3.1 Training data and split

1. The labelled spine `(emp_id, event_timestamp, churned_within_30d)` from T0 is joined with Feast
   features (`get_historical_features`, 25k-row chunks, see 2.5).
2. Only rows with `history_days_30d == 30` are kept, so every 30-day feature covers a full window.
   This drops the first 29 days of the panel.
3. Strict temporal split with cutoff `2026-05-15` and a **30-day embargo**:
   validation = rows from the cutoff to `2026-06-19` (`--val-end-date`), training = rows before
   `cutoff − 30 days`. A label on day *t* depends on departures up to *t + 30*, so training rows
   closer to the cutoff would see the validation period. In production those labels would not
   exist yet either.
4. The last 11 days of T0 (2026-06-20 .. 2026-06-30) are left out of validation. They have the
   least time for a departure to be recorded, so their labels are the least complete.

Because of steps 2–4 the sets are smaller than in `docs/SANITY_CHECKS.md` (158,434 rows for a
plain `< 2026-05-15` split).

| Set | Rows | Positive rows | Churned employees | Date range |
| :--- | ---: | ---: | ---: | :--- |
| Train | 89,143 | 1,500 (1.68 %) | 62 | `2026-01-30` – `2026-04-14` |
| Validation | 40,440 | 796 (1.97 %) | 50 | `2026-05-15` – `2026-06-19` |

### 3.2 Candidates

Both are scikit-learn `Pipeline`s with the same inputs: 9 engineered features, 10 profile and
survey features, and one-hot `department`, `seniority_level`, `work_mode`. Missing numeric values
are imputed with the training median, so T2 (15% NULL `enps_score`) does not crash inference.

| Candidate | Preprocessing | Model |
| :--- | :--- | :--- |
| Logistic Regression (baseline) | median impute, standard scale, one-hot | `C=0.1`, `class_weight="balanced"` |
| LightGBM (challenger) | median impute, one-hot | 300 trees, `learning_rate=0.03`, `num_leaves=15`, `min_child_samples=200`, row/column subsampling 0.8, `class_weight="balanced"` |

`min_child_samples=200` is deliberately large: an employee's daily rows are nearly identical, and
small leaves would memorise individual leavers.

### 3.3 Metrics and threshold

Each candidate is one MLflow run in experiment `corptech-employee-churn` with: split and model
parameters, `roc_auc`, `pr_auc`, `f1`, `precision`, `recall`, `business_profit_eur`
(`TP × 13,000 − FP × 2,000`), `threshold`, `tp`/`fp`/`fn`, `feature_importance.png` (+ CSV),
`features.json`, and the model with its input/output signature.

The decision threshold is the one that maximises business profit on the validation rows. This
makes the profit optimistic. Both candidates and the re-scored champion get the same treatment,
so the comparison is fair, but the absolute profit should not be read as a forecast.

### 3.4 Results

| Model | Temporal Split Cutoff | Validation ROC-AUC | Validation F1 | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | **0.856** | **0.267** | **1,596,000** | **Yes** (version 1) |
| LightGBM (Challenger) | `2026-05-15` | 0.781 | 0.000 | 0 | No |

More detail (validation, threshold chosen on validation):

| Model | PR-AUC | Precision | Recall | Threshold | Flagged rows | TP | FP | FN |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.164 | 0.292 | 0.246 | 0.920 | 1.66 % | 196 | 476 | 600 |
| LightGBM | 0.060 | 0 | 0 | 1.000 (nobody) | 0 % | 0 | 0 | 796 |

- **Why logistic regression wins.** Flagging pays off only above 13.3 % precision (EUR 2,000
  cost / EUR 15,000 saved). LightGBM ranks leavers reasonably (ROC-AUC 0.78), but its highest
  scores are not precise enough at any threshold, so its best choice is to flag nobody. With only
  62 leavers in training, a flexible tree model has little to learn from; the linear model
  generalises better.
- **Top features of the champion** (|coefficient| on standardised inputs): `enps_vs_dept` 1.47,
  `enps_score` 1.27, `months_since_promotion` 1.10, `compa_ratio` 0.85, `department=Consulting`
  0.74, `tenure_years` 0.63, `work_mode=Remote` 0.63, `manager_support` 0.58. The
  department-relative eNPS from Milestone 1 is the strongest single input.
- **How optimistic is the profit?** With the threshold chosen on the first half of validation
  (2026-05-15 .. 06-01, threshold 0.943) and measured on the second half (06-02 .. 06-19), the
  champion earns EUR 810,000. The best possible threshold on that half gives EUR 1,426,000.
  The ranking of the models does not change, but the EUR figure is not a forecast.
- **Per employee:** profit is counted per employee-day, as in the assignment formula. Per
  employee, 31 of 1,137 validation employees are flagged at least once and 13 of them leave
  within 30 days; 50 employees leave in total.
- **Gate check in MLflow:** the first `make train` registered version 1 as `@champion`. A second
  run on the same data re-scored version 1, found a tie (EUR 1,596,000 vs 1,596,000) and kept the
  champion (`promotion_decision = rejected` on the run).

### 3.5 Registered model and promotion gate

- **What is registered:** a pyfunc wrapper (`ChurnModel`) around the fitted pipeline and its
  threshold. `predict(df)` returns `prediction` (0/1) and `prediction_proba`, so Milestone 3 needs
  neither the threshold nor the model family. The `src/` code is shipped with the model
  (`code_paths`), so it loads without this repository on the path.
- **Challenger:** the candidate with the highest `business_profit_eur` (ROC-AUC breaks ties).
- **Promotion Gate Logic:** `decide_promotion` in `src/common/model_eval.py`:
  1. Absolute floors, even without a champion: `roc_auc >= 0.60` and `business_profit_eur >= 0`.
     A missing metric fails the gate.
  2. If `models:/corptech_employee_churn@champion` exists, the current champion is loaded and
     **re-scored on the same validation rows** (its threshold re-chosen the same way), so a model
     trained with another cutoff is still compared fairly. If it cannot be loaded, its logged
     metrics are used.
  3. The challenger is registered and gets `@champion` only if its profit is strictly higher.
     A tie keeps the current champion.
- **No champion yet:** `MlflowClient.get_model_version_by_alias` raises, which is treated as "no
  champion"; the first model that passes the floors is registered as version 1 with `@champion`.
- The decision and its reason are tagged on the run (`promotion_decision`, `promotion_reason`) and
  on the registered version.

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

<!-- TODO: Document your findings when comparing T0 vs T1_normal and T0 vs T2_drift:
1. Observed PSI values, drifted feature share, and missing-value ratios for T1 vs T2.
2. Why `03_batch_inference.py` still succeeds without throwing an exception on T2, yet produces shifted predictions.
3. Recommended remediation steps (upstream DQ gate, retraining vs fixing upstream pipeline).
-->

| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |
| `T2_drift` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |

### Grafana Dashboard Screenshots

<!-- TODO: Save compressed PNG screenshots under `docs/images/` and link them below. -->
- **Healthy Batch (`T1_normal`):** `<!-- TODO: add screenshot link -->`
- **Drift & DQ Alert (`T2_drift`):** `<!-- TODO: add screenshot link -->`
