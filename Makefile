.PHONY: help up down ps logs download-data seed-data seed-data-synthetic feast-apply build-features train infer monitor test lint clean

COMPOSE := docker compose
EXEC := $(COMPOSE) exec -T spark-jupyter

help:
	@echo "CorpTech Employee Churn MLOps Stack"
	@echo ""
	@echo "  make up                   Build & start Docker stack (Jupyter, MinIO, MLflow, Redis, Postgres, Prometheus, Grafana)"
	@echo "  make down                 Stop Docker stack"
	@echo "  make ps                   Show running container status"
	@echo "  make logs                 Follow container logs"
	@echo "  make download-data        Download & verify CorpTech dataset from Cloudflare R2 into ./data/landing"
	@echo "  make seed-data            Build T0/T1/T2 Parquets from ./data/landing (auto-downloads from R2 if configured)"
	@echo "  make seed-data-synthetic  Build offline synthetic T0/T1/T2 Parquets without R2 credentials"
	@echo "  make feast-apply          Apply Feast definitions in feature_repo/"
	@echo "  make build-features       Milestone 1: run src/01_build_features.py"
	@echo "  make train                Milestone 2: run src/02_train_model.py"
	@echo "  make infer                Milestone 3: run src/03_batch_inference.py on T1, T2 and the T0 reference"
	@echo "  make monitor              Milestone 4: run src/04_drift_monitoring.py on T1 and T2"
	@echo "  make test                 Run pytest suite inside spark-jupyter container"
	@echo "  make lint                 Run ruff check & format check"
	@echo "  make clean                Remove generated Parquet files and HTML reports"

up:
	$(COMPOSE) up -d --build

down:
	$(COMPOSE) down

ps:
	$(COMPOSE) ps

logs:
	$(COMPOSE) logs -f

download-data:
	$(EXEC) python scripts/download_data.py

seed-data:
	$(EXEC) python scripts/seed_data.py

seed-data-synthetic:
	$(EXEC) python scripts/seed_data.py --synthetic

feast-apply:
	$(EXEC) feast -c feature_repo apply

build-features:
	$(EXEC) python src/01_build_features.py

train:
	$(EXEC) python src/02_train_model.py

infer:
	$(EXEC) python src/03_batch_inference.py --input data/raw_T1_prod_normal.parquet --output data/predictions_T1_normal.parquet --batch-name T1_normal
	$(EXEC) python src/03_batch_inference.py --input data/raw_T2_prod_drift.parquet --output data/predictions_T2_drift.parquet --batch-name T2_drift
	$(EXEC) python src/03_batch_inference.py --input data/raw_T0_train.parquet --output data/predictions_T0_reference.parquet --batch-name T0_reference --no-history

monitor:
	$(EXEC) python src/04_drift_monitoring.py --reference data/predictions_T0_reference.parquet --current data/predictions_T1_normal.parquet --batch-name T1_normal --html-report reports/drift_T1_normal.html
	$(EXEC) python src/04_drift_monitoring.py --reference data/predictions_T0_reference.parquet --current data/predictions_T2_drift.parquet --batch-name T2_drift --html-report reports/drift_T2_drift.html

test:
	$(EXEC) pytest -v

lint:
	$(EXEC) ruff check .
	$(EXEC) ruff format --check .

clean:
	rm -f data/*.parquet data/seed_manifest.json reports/*.html
