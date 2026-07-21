# Makefile — one-command reproducible pipeline for rural-hospital-distress.
#
# Usage:
#   make data       Download + cache raw datasets into /data/raw/
#   make features   Build the leakage-safe hospital-year panel
#   make quality    Build the CAH quality panel (outcome: Hybrid_HWR; pivot)
#   make quality-model  Train regression models for CAH quality (Hybrid_HWR)
#   make quality-explain SHAP + interpretability for CAH quality models
#   make train      Train models under temporal CV (Phase 4 development)
#   make evaluate   Evaluate on the temporal hold-out (Phase 5)
#   make explain    SHAP + interpretability (Phase 6)
#   make sensitivity  Pre-COVID + K=1 sensitivity experiments
#   make all        Full pipeline: data → features → train → evaluate → explain → dashboard → sensitivity
#   make test       Run the test suite
#   make clean      Remove intermediate/processed data and caches
#   make install    Install pinned dependencies and project (editable mode)

.PHONY: help install data features quality quality-model quality-explain train evaluate explain score dashboard sensitivity all test clean lint

PYTHON := python
PIP := pip

# Export so subprocesses inherit the project root.
export PYTHONPATH := $(CURDIR)

help:  ## Show this help.
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install:  ## Install pinned dependencies (lockfile) and project in editable mode.
	$(PYTHON) -m pip install -r requirements-lock.txt && $(PYTHON) -m pip install -e .

data:  ## Download + cache raw datasets (HCRIS + Sheps closures).
	$(PYTHON) -m src.pipelines.data_pipeline

features:  ## Build the leakage-safe hospital-year feature panel.
	$(PYTHON) -m src.pipelines.feature_pipeline

quality: features  ## Build the CAH quality analysis panel (outcome: Hybrid_HWR).
	$(PYTHON) -m src.pipelines.quality_pipeline

quality-model: quality  ## Train regression models for CAH quality (Hybrid_HWR).
	$(PYTHON) scripts/run_quality_modeling.py

quality-explain: quality-model  ## SHAP + interpretability for CAH quality models.
	$(PYTHON) scripts/run_quality_interpretability.py

train:  ## Train models under temporal CV (Phase 4 development).
	$(PYTHON) scripts/run_modeling.py

evaluate:  ## Evaluate models on the temporal hold-out set (Phase 5).
	$(PYTHON) scripts/run_phase5_evaluation.py

explain:  ## Generate SHAP and interpretability reports (Phase 6).
	$(PYTHON) scripts/run_phase6_interpretability.py

score:  ## Score a sample hospital (smoke test).
	$(PYTHON) -m src.scoring.score --ccn 10007 --year 2021

dashboard:  ## Generate the static HTML scoring dashboard.
	$(PYTHON) -m src.scoring.dashboard

sensitivity:  ## Run sensitivity experiments (pre-COVID holdout + K=1 horizon).
	$(PYTHON) scripts/run_sensitivity.py

all: data features quality quality-model quality-explain train evaluate explain dashboard sensitivity  ## Run the full pipeline.

test:  ## Run the test suite.
	$(PYTHON) -m pytest

lint:  ## Lint and format-check.
	$(PYTHON) -m ruff check src tests || echo "ruff not installed; skipping"

clean:  ## Remove intermediate/processed data, model artifacts, caches (keeps reports/).
	$(PYTHON) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['data/interim','data/processed','models','.pytest_cache']]"
