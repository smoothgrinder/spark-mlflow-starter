# Operations Runbook

> **Instructions:** Keep this runbook updated with verified commands, troubleshooting notes, and port/credential references for operating the local MLOps stack.

---

## 1. Prerequisites & First Boot

- **Required:** Docker Desktop (with Docker Compose v2)
- **Optional (local linting / tests without Docker):** [`uv`](https://docs.astral.sh/uv/)

1. Create `.env` from the example template:
   ```bash
   cp .env.example .env
   ```
2. Build and start all services:
   ```bash
   make up
   # Windows PowerShell:
   .\scripts\run.ps1 -Task up
   ```
3. Verify all containers are running / healthy (`minio-init` should exit `0`):
   ```bash
   docker compose ps
   ```

---

## 2. Downloading & Seeding Datasets (`T0`, `T1`, `T2`)

### Primary: Cloudflare R2 Landing Dataset (same bucket as `spark-lakehouse-starter`)
1. Populate `R2_ACCOUNT_ID`, `R2_BUCKET_NAME`, `R2_PREFIX=course-2026`, `R2_STUDENT_ACCESS_KEY_ID`, and `R2_STUDENT_SECRET_ACCESS_KEY` in `.env` (or pass `--url` / set `DATASET_DOWNLOAD_URL`).
2. Download & verify checksums into `./data/landing`:
   ```bash
   ./scripts/download_data.sh
   # Windows PowerShell: .\scripts\download_data.ps1
   # Verify existing files only: ./scripts/download_data.sh --verify-only
   ```
3. Build `data/raw_T0_train.parquet`, `data/raw_T1_prod_normal.parquet`, and `data/raw_T2_prod_drift.parquet` (auto-downloads from R2 if `./data/landing` is empty and `.env` is configured):
   ```bash
   make seed-data
   # PowerShell: .\scripts\run.ps1 -Task seed-data
   ```

### Optional Fallbacks: Custom Landing Path or Offline Synthetic Demo
```bash
# Convert an already-downloaded landing directory from another path:
uv run python scripts/seed_data.py --from-landing ../spark-lakehouse-starter/data/landing

# Offline synthetic dataset when Cloudflare R2 credentials are not set:
make seed-data-synthetic
# PowerShell: .\scripts\run.ps1 -Task seed-data-synthetic
```

---

## 3. Running Milestones 1–4

```bash
# Milestone 1: Compute PySpark features & materialize Feast (MinIO + Redis)
make build-features

# Milestone 2: Train & register @champion model in MLflow
make train

# Milestone 3: Score T1_normal and T2_drift via models:/corptech_employee_churn@champion
make infer

# Milestone 4: Run Evidently AI drift checks -> Prometheus Pushgateway & Postgres
make monitor
```

*(On Windows without GNU `make`, substitute `.\scripts\run.ps1 -Task <task>`.)*

### Milestone 4: viewing and re-running drift monitoring

- `make infer` also writes `data/predictions_T0_reference.parquet` (T0 scored by the same `@champion`), which `make monitor` uses as the reference so prediction drift can be measured. Re-run `make infer` after every new champion.
- HTML reports: `reports/drift_T1_normal.html`, `reports/drift_T2_drift.html` (open in a browser).
- Grafana: `http://localhost:3000` → Dashboards → *MLOps Monitoring* → **CorpTech Churn MLOps — Drift & Data Quality Monitor**. Alert state: Alerting → Alert rules.
- Dry run without touching Pushgateway or Postgres: add `--no-publish` to `src/04_drift_monitoring.py`.
- The alert rules use `max()` over all pushed batches, so once `T2_drift` is pushed they stay firing. To capture the healthy `T1_normal` screenshot, remove the T2 group and wait ~10 s for the next evaluation:

```bash
curl -X DELETE http://localhost:9091/metrics/job/corptech_churn_drift/batch/T2_drift
# re-push T2 afterwards with the second command of `make monitor`
```

```bash
# Latest values per batch and the audit table
curl -fsS http://localhost:9091/metrics | grep '^mlops_'
docker compose exec -T postgres psql -U mlops -d mlops_monitoring -c \
  "SELECT batch_name, dataset_drift_detected, round(max_feature_psi::numeric, 3) AS max_psi, round(enps_missing_ratio::numeric, 3) AS enps_null, evaluated_at FROM drift_runs ORDER BY id;"
```

---

## 4. Service Endpoints & Default Credentials

| Service | URL | Default Credentials |
| :--- | :--- | :--- |
| JupyterLab | `http://localhost:8888` | Token disabled (local dev) |
| Spark UI *(active job)* | `http://localhost:4040` | — |
| MLflow UI | `http://localhost:5000` | — |
| MinIO Console | `http://localhost:9001` | `minioadmin` / `minioadmin` |
| Prometheus | `http://localhost:9090` | — |
| Pushgateway | `http://localhost:9091` | — |
| Grafana | `http://localhost:3000` | `admin` / `admin` |

---

## 5. Verification & Troubleshooting

See [**`docs/SANITY_CHECKS.md`**](./SANITY_CHECKS.md) for expected row counts, class balance numbers, Feast/MLflow verification steps, and Grafana drift benchmarks across `T0`, `T1`, and `T2`.

```bash
# Run unit tests
make test

# Run Ruff lint & format checks
make lint

# Inspect Grafana or MLflow logs
docker compose logs -f grafana mlflow
```

### Notes from running the stack (Windows 11, Docker Desktop)

- **No host Python or Java needed.** Every task runs inside `spark-jupyter`; use `.\scripts\run.ps1 -Task <task>` without GNU `make`.
- **Git Bash rewrites paths.** In Git Bash, `docker compose exec ... /tmp/x` or `-w /opt/...` becomes a Windows path; prefix the command with `MSYS_NO_PATHCONV=1` (PowerShell is not affected).
- **Spark 3.5 cannot read nanosecond Parquet timestamps.** Write test Parquets with `coerce_timestamps="us"` (the seeder already does).
- **Training takes ~4 minutes**, most of it the Feast point-in-time join. Re-running it is safe: an equal challenger never moves `@champion`.
- **Grafana alerts** are evaluated every 10 s with `max()` over every pushed batch, so a batch stays "firing" until its Pushgateway group is deleted (see the Milestone 4 section). Provisioned rules and the dashboard reload on `docker compose restart grafana`.
- **Grafana password.** `GRAFANA_ADMIN_PASSWORD` only applies when the `grafana-data` volume is first created. If the password was changed in the UI, the new one persists across restarts; reset it with `docker compose exec grafana grafana cli admin reset-admin-password <new>`.
