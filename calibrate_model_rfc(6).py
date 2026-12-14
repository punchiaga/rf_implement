# Databricks notebook source
# MAGIC %md
# MAGIC # Right Fit Cover | Stage 2 probability calibration
# MAGIC Keep this notebook beside the Python file rfc_calibration_functions.py in src/train.
# MAGIC The default **verify** action reads the registered pair and checks a Validation sample.
# MAGIC It creates no MLflow runs, versions or aliases. Use a fresh job run per action.
# MAGIC
# MAGIC | calibration_action | Required input | Result |
# MAGIC |---|---|---|
# MAGIC | verify | calibration_version defaults to 1 | Existing version parity |
# MAGIC | compare | Stage 1 defaults or overrides | Grouped and temporal evidence |
# MAGIC | fit | Reviewed isotonic decision and confirmed coverage dates | New comparison and frozen fit |
# MAGIC | test | calibration_fit_run_id | Independent Test evidence |
# MAGIC | package | calibration_test_run_id | Verified candidate URI |
# MAGIC | register | calibration_candidate_uri | New calibrated version via BupaML |
# MAGIC
# MAGIC Model settings come from extra_args.calibrate or calibration_ widgets.
# MAGIC Before fitting another round update source, counts, Stage 1 references and dates.
# MAGIC Round 4 covers outcomes through 31 March 2026 with feed availability on 3 April.
# MAGIC The provisional classification thresholds belong to scoring. No thresholds are fit on Test.

# COMMAND ----------
# DBTITLE 1,Install the RFC dev2 environment
# MAGIC %pip install \
# MAGIC   bupaml==2.1.6.dev2 \
# MAGIC   numpy==1.24.4 \
# MAGIC   xgboost==2.1.4 \
# MAGIC   scikit-learn==1.3.0 \
# MAGIC   category_encoders==2.6.0 \
# MAGIC   optuna==4.5.0 \
# MAGIC   shap==0.49.1 \
# MAGIC   mlflow-skinny==3.18.0 \
# MAGIC   pydantic==2.14.4 \
# MAGIC   fairlearn==0.13.0 \
# MAGIC   cloudpickle==3.0.0

# COMMAND ----------
# DBTITLE 1,Activate the notebook environment
"""Start a clean Python process for model loading.

Inputs:
    Installed RFC packages.
Outputs:
    Fresh notebook interpreter.
Checks:
    Complete installation before running the import cell.
"""
# Restart once before loading the local module.
dbutils.library.restartPython()

# COMMAND ----------
# DBTITLE 1,Load calibration dependencies
"""Resolve the sibling module in the deployed repository.

Inputs:
    Databricks notebook context and src/train Python module.
Outputs:
    Calibration helpers and the Unity Catalog registry connection.
Checks:
    Confirm the module is deployed in the same directory as the notebook.
"""
import os
import sys

import mlflow

# Resolve the current repository without a user-specific path.
notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
if not notebook_path.startswith("/Workspace/"):
    notebook_path = "/Workspace/" + notebook_path.lstrip("/")
training_directory = os.path.dirname(notebook_path)
if training_directory not in sys.path:
    sys.path.insert(0, training_directory)

# Import only the orchestration functions used by this notebook.
from rfc_calibration_functions import (
    assess_test,
    assess_validation,
    build_candidate,
    load_calibration_config,
    load_frozen_model,
    load_job,
    verify_or_register,
)

mlflow.set_registry_uri("databricks-uc")

# COMMAND ----------
# DBTITLE 1,1. Resolve the requested operation and Stage 1 lineage
"""Identify the frozen model and policy assignments before scoring.

Inputs:
    Job widgets, BupaML metadata and Stage 1 run artifacts.
Outputs:
    Operation, verified model, ordered feature schema and split manifest.
Checks:
    Reject mismatched source run, negative sampling rate or feature order.
"""
# Resolve the action once so later cells cannot silently change the operation.
job = load_job(dbutils.widgets)
config = load_calibration_config(dbutils.widgets)
print("Calibration action", job.action)
print(config.model_dump_json(indent=2))

# Use the registered version explicitly to prevent alias drift.
stage1, feature_schema, manifest_table = load_frozen_model(config)
print("Verified Stage 1", config.stage1_uri)

# COMMAND ----------
# DBTITLE 1,2. Compare calibration methods or freeze an approved fit
"""Assess the monthly Validation population before accessing Test outcomes.

Inputs:
    Frozen Stage 1 model, Validation assignments and outcome coverage.
Outputs:
    Aggregate comparison evidence and an optional frozen mapping run ID.
Checks:
    Keep policies disjoint across folds and respect the 90 + 3 day buffer.
"""
# Fit mode records fresh evidence from the exact rows used for the mapping.
if job.action in ("compare", "fit"):
    result_id = assess_validation(
        spark, config, stage1, feature_schema, manifest_table, fit=job.action == "fit"
    )
    print(job.action, "run ID", result_id)

# COMMAND ----------
# DBTITLE 1,3. Assess the frozen mapping on independent Test policies
"""Measure calibration accuracy and targeting without changing the estimator.

Inputs:
    Explicitly selected fit run and original Test assignments.
Outputs:
    Test run ID, aggregate metrics, CSV tables and presentation charts.
Checks:
    Reconcile Test policy membership, monthly observations and label maturity.
"""
# Recover the fit from MLflow without rerunning Validation or fitting on Test.
if job.action == "test":
    test_run_id = assess_test(spark, config, stage1, feature_schema, manifest_table, job.fit_run_id)
    print("Test run ID", test_run_id)

# COMMAND ----------
# DBTITLE 1,4. Package and test the calibrated model
"""Prepare the independent PyFunc used by RFC batch scoring.

Inputs:
    Reviewed Test run and the frozen components referenced by its lineage.
Outputs:
    Logged model URI with probability columns ordered as p0 and p1.
Checks:
    Require local reload and Spark predictions to agree within 1e-12.
"""
# Only a reviewed Test run can supply the mapping for the candidate.
if job.action == "package":
    candidate_uri = build_candidate(spark, config, stage1, feature_schema, manifest_table, job.test_run_id)
    print("Verified calibrated candidate", candidate_uri)

# COMMAND ----------
# DBTITLE 1,5. Verify an existing version or register the selected candidate
"""Confirm the deployed scoring contract and model identity.

Inputs:
    Calibrated version for verification or approved candidate URI for registration.
Outputs:
    Verified version URI and maximum prediction error.
Checks:
    Only register creates a version. If metadata updates fail after creation,
    inspect Unity Catalog before retrying. Promotion remains separate.
"""
# Compare registered predictions against independently composed probabilities.
if job.action in ("verify", "register"):
    registered_uri = verify_or_register(spark, config, stage1, feature_schema, manifest_table, job)
    print("Verified calibrated version", registered_uri)
