# Databricks notebook source
# MAGIC %md
# MAGIC # Right Fit Cover | Stage 1 training
# MAGIC Keep rfc_functions.py as a Python file alongside this notebook in src/train.
# MAGIC Use extra_args.train in config/models/hi_right_fit_cover.json or job widgets.
# MAGIC
# MAGIC * **preflight** checks the environment, manifest, three populations and 140 features.
# MAGIC * **train** also samples Train, runs baseline and HPO, freezes the selected model,
# MAGIC   evaluates Test, packages the PyFunc and creates an uncalibrated UC version.
# MAGIC
# MAGIC The training_action widget defaults to preflight. Each train execution starts a new run.
# MAGIC Confirm the batch, experiment and destination first. No model aliases are assigned.
# MAGIC Spark handles data preparation. XGBoost fits on the driver after batched collection.
# MAGIC Stage 2 uses the corrected Stage 1 probability for monthly calibration.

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
"""Start a clean Python process for training.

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
# DBTITLE 1,Load Stage 1 training dependencies
"""Resolve the sibling module in the deployed repository.

Inputs:
    Databricks notebook context and src/train Python module.
Outputs:
    Training helpers and JSON reporting utilities.
Checks:
    Confirm the module is deployed in the same directory as the notebook.
"""
import os
import sys

import json
from BupaML.loganalytics import framework_logger

# Resolve the current repository without a user-specific path.
notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
if not notebook_path.startswith("/Workspace/"):
    notebook_path = "/Workspace/" + notebook_path.lstrip("/")
training_directory = os.path.dirname(notebook_path)
if training_directory not in sys.path:
    sys.path.insert(0, training_directory)

# Load the training module without executing another Databricks notebook.
from rfc_functions import (
    EXPECTED_PACKAGE_VERSIONS,
    load_populations,
    load_rfc_model,
    load_training_config,
    resolve_features,
    run_training,
    validate_package_versions,
    validate_populations,
)

# COMMAND ----------
# DBTITLE 1,1. Resolve the training configuration
"""Verify the execution environment and the requested training destination.

Inputs:
    Job parameters, repository metadata and approved package versions.
Outputs:
    Immutable configuration, base BupaML identity and package inventory.
Checks:
    Review the action, table settings, experiment and uncalibrated model name.
"""
# Check the runtime before reading the modelling populations.
package_versions = validate_package_versions(EXPECTED_PACKAGE_VERSIONS)
model = load_rfc_model(dbutils.widgets)
# Show the resolved BupaML identity before submitting a training job.
model.print_model_summary()
# Resolve all overrides once so the audited settings also govern fitting.
config = load_training_config(dbutils.widgets, model)
print(config.model_dump_json(indent=2))
# Keep framework events separate from T_ operational metrics and MLflow artifacts.
logger = framework_logger(name="rfc.training", log_level="INFO")
logger.info(
    f"RFC Stage 1 {config.training_action} | batch={config.batch_process_id} | "
    f"destination={config.registered_model_name}"
)

# COMMAND ----------
# DBTITLE 1,2. Reconcile modelling populations and resolve feature groups
"""Verify the chosen policy snapshot and assignment in each persisted split.

Inputs:
    Batch-specific Train, Validation, Test and manifest tables.
Outputs:
    Authoritative populations, integrity evidence and ordered encoding groups.
Checks:
    Reject overlapping policies, incorrect labels and missing selected inputs.
"""
# Reconcile each split against the same unique-policy manifest.
data = load_populations(spark, config)
print(json.dumps(data.tables, indent=2))
audit = validate_populations(data)
# Only Train determines which string features are numeric indicators.
features = resolve_features(data.train, config)
print(json.dumps(audit["split_audit"], indent=2))

# COMMAND ----------
# DBTITLE 1,3. Train, freeze, evaluate and register Stage 1
"""Create one traceable model version when training is requested.

Inputs:
    Audited splits, approved runtime and fixed training configuration.
Outputs:
    Model URI, registered version, evaluation evidence and SHAP artifacts.
Checks:
    Freeze before Test inference and verify all three probability fields.
    If registration is interrupted, inspect the printed run before retrying.
"""
# Preflight ends without creating an MLflow run or a new registry version.
if config.training_action == "train":
    final_summary = run_training(model, config, data, audit, features, package_versions)
    print(json.dumps(final_summary, indent=2))
    logger.info(
        f"RFC Stage 1 registered | batch={config.batch_process_id} | "
        f"version={final_summary['registered_model_version']}"
    )
else:
    logger.info(f"RFC Stage 1 preflight passed | batch={config.batch_process_id}")
    print("Preflight passed. No model was trained or registered.")
