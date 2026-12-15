# Databricks notebook source
# MAGIC %md
# MAGIC # Right Fit Cover | Stage 1 fairness
# MAGIC Run after registration from src/train with rfc_fairness_functions.py alongside this notebook.
# MAGIC The assessment reads unique Test policies. It never retrains, registers or writes scores.
# MAGIC The selection scenarios describe capacity-based targeting, independent of production thresholds.
# MAGIC The 0.10 odds gap and 200-policy support rule come from RFC study 9.6.
# MAGIC A disparity warrants review. This report does not grant approval.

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
# MAGIC   cloudpickle==3.0.0 statsmodels==0.14.4 plotly==5.24.1

# COMMAND ----------
# DBTITLE 1,Activate the notebook environment
"""Start a clean Python process for the fairness study.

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
# DBTITLE 1,1. Resolve the registered model and enriched Test table
"""Use the same RFC identity as the training job.

Inputs:
    BupaML project configuration and optional Databricks job widgets.
Outputs:
    Versioned Stage 1 reference and gender-enriched table location.
Checks:
    Review the model summary and table before collecting any policy data.
"""
import os
import sys
from BupaML import BupaModel

# Load the sibling Python file from the deployed workspace path.
path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
directory = os.path.dirname(path if path.startswith("/Workspace/") else "/Workspace/" + path.lstrip("/"))
if directory not in sys.path:
    sys.path.insert(0, directory)

from rfc_fairness_functions import prepare_study, score_test, evaluate_fairness, publish_fairness

# Keep all deployment settings configurable without changing the existing training JSON.
defaults = {
    "config_location": "../../config",
    "ml_catalog": "bdp4_prod_ml_build",
    "fairness_schema": "hi_customer_right_fit_cover_data",
    "fairness_table": "rfc_fairness_test_v2",
    "gender_column": "contributor_gender",
    "stage1_version": "1",
    "scoring_batches": "10",
}
for key, default in defaults.items():
    if key not in dbutils.widgets.getAll():
        dbutils.widgets.text(key, default)
settings = {key: dbutils.widgets.get(key).strip() for key in defaults}
model = BupaModel(config_location=settings["config_location"], model_name="hi_right_fit_cover",
                  catalog=settings["ml_catalog"])
model.print_model_summary()
table = ".".join(settings[k] for k in ("ml_catalog", "fairness_schema", "fairness_table"))
print("Fairness source", table)

# COMMAND ----------
# DBTITLE 1,2. Confirm Test membership and model lineage
"""Check the enriched population without changing the source.

Inputs:
    Registered version and enriched table.
Outputs:
    Frozen predictor, projected Test rows and source run metadata.
Checks:
    Match original policy IDs, dates and labels. Exclude gender from the signature.
"""
# Resolve Test membership from the original training run rather than a hardcoded count.
frozen, population, context = prepare_study(
    spark, model, table, settings["stage1_version"], settings["gender_column"]
)
print(context)

# COMMAND ----------
# DBTITLE 1,3. Score the held-out policies once
"""Produce Stage 1 probabilities in bounded driver batches.

Inputs:
    Validated Test rows and registered model.
Outputs:
    In-memory predictions for the fairness assessment only.
Checks:
    Require one finite score per Test policy and review gender coverage.
"""
# Keep the contributor labels for reporting only.
predictions = score_test(frozen, population, context["rows"], int(settings["scoring_batches"]))
print("Policies scored", len(predictions))
print(predictions["contributor_gender"].value_counts(dropna=False))

# COMMAND ----------
# DBTITLE 1,4. Assess selection, error rates and statistical evidence
"""Retain the RFC V3 fairness scenarios and sensitivity analysis.

Inputs:
    Stage 1 probabilities, group fields and outcomes.
Outputs:
    Group comparisons, confidence intervals and adjusted significance tests.
Checks:
    Review supported disparities and missing groups before interpretation.
"""
# Use identical decisions for the RFC calculations and the native framework.
artifacts, selected = evaluate_fairness(predictions)
display(artifacts["governance_overview"])
display(artifacts["governance_findings"])
display(artifacts["group_fairness_metrics"].query("attribute == 'contributor_gender'"))

# COMMAND ----------
# DBTITLE 1,5. Generate BupaML reports and publish the evaluation
"""Save a separate evaluation run in the source experiment.

Inputs:
    Aggregated RFC results and in-memory scenario flags.
Outputs:
    MLflow evaluation ID, CSV and JSON tables and three standalone HTML reports.
Checks:
    Require zero dropped records for each BupaML report.
"""
# Only this cell publishes evidence. Rerunning it creates another evaluation run.
evaluation_run_id = publish_fairness(artifacts, selected, context)
print("Fairness evaluation run", evaluation_run_id)
