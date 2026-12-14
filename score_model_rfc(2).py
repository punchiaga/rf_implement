# Databricks notebook source
# MAGIC %md
# MAGIC # Right Fit Cover | Monthly policy scoring
# MAGIC Keep this notebook and the Python module rfc_scoring_functions.py together in src/score.
# MAGIC Job parameters override extra_args.score in config/models/hi_right_fit_cover.json.
# MAGIC With no input table, a sampled preview uses the latest Test snapshot from Stage 1 lineage.
# MAGIC Preview bands describe only the selected policies. No tables are written by default.
# MAGIC For production set ml_catalog, ml_schema, scoring_table_name, batch_process_id and
# MAGIC batch_process_dttm. Use historical_test=false, write_test_scores=false, sample_rows=0
# MAGIC and publish_scores=true to publish. Restart from the top when settings change.
# MAGIC Keep provisional thresholds in metadata. Resolve versions explicitly or via model_alias.

# COMMAND ----------
# DBTITLE 1,Install the verified RFC environment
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
# DBTITLE 1,Activate notebook dependencies
"""Restart Python before loading BupaML and the registered model dependencies.

Inputs:
    Completed package installation.
Outputs:
    A fresh interpreter for scoring.
Checks:
    Run before initializing any scoring variables.
"""
dbutils.library.restartPython()

# COMMAND ----------
# DBTITLE 1,Import RFC scoring dependencies
"""Load the scoring module from the notebook directory.

Inputs:
    Databricks notebook path and the adjacent Python module.
Outputs:
    Spark expressions and the six scoring helpers.
Checks:
    Verify the module exists in the deployed score directory.
"""
import os
import sys

from pyspark.sql import functions as F

# Resolve the current Databricks working directory.
notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
if not notebook_path.startswith("/Workspace/"):
    notebook_path = "/Workspace/" + notebook_path.lstrip("/")
scoring_directory = os.path.dirname(notebook_path)
if not os.path.isfile(os.path.join(scoring_directory, "rfc_scoring_functions.py")):
    raise FileNotFoundError(f"Missing rfc_scoring_functions.py in {scoring_directory}")

# Make the local scoring module available to Python.
if scoring_directory not in sys.path:
    sys.path.insert(0, scoring_directory)

# Import reusable RFC scoring functions.
from rfc_scoring_functions import (
    scoring_config,
    resolve_models,
    prepare_batch,
    score_pair,
    rank_scores,
    publish_batch,
)

# COMMAND ----------
# DBTITLE 1,1. Verify the registered model pair and scoring destinations
"""Resolve both model versions before reading the scoring batch.

Inputs:
    BupaML metadata and optional job overrides.
Outputs:
    Two versioned model URIs, output contracts and destination names.
Checks:
    Confirm the Stage 1 reference in the calibrated model's lineage.
"""
# Resolve settings once so the batch uses fixed versions throughout.
SCORE_CONFIG, rfc_meta = scoring_config(dbutils.widgets)
# Validate BupaML naming and both input signatures without customer data.
score_models, feature_specs = resolve_models(SCORE_CONFIG, rfc_meta)
print("Resolved scoring settings", SCORE_CONFIG)

# COMMAND ----------
# DBTITLE 1,2. Prepare one monthly batch for inference
"""Restrict inference to the requested policy snapshot.

Inputs:
    Prepared batch or historical preview source and ordered model features.
Outputs:
    Typed Spark frame, row count and batch timestamp.
Checks:
    Enforce one row per policy, a single snapshot and valid casts.
"""
# Start with a deterministic 10,000-row sample unless overridden.
score_input, score_count, score_stamp = prepare_batch(spark, SCORE_CONFIG, rfc_meta, feature_specs)
print("Scoring rows", score_count, "Batch time", score_stamp)

# COMMAND ----------
# DBTITLE 1,3. Generate and reconcile both model probabilities
"""Verify the two inference interfaces before applying decision thresholds.

Inputs:
    Prepared Spark features and verified registered versions.
Outputs:
    Joined probabilities and aggregate diagnostics.
Checks:
    Require complete keys, valid probabilities and complementary classes.
"""
# Keep policy IDs and timestamps for traceability without displaying records.
paired_scores = score_pair(score_input, score_models, SCORE_CONFIG, score_stamp, score_count)
# Release the wide input once the narrow scores have materialised.
_ = score_input.unpersist()

# COMMAND ----------
# DBTITLE 1,4. Apply RFC thresholds and rank the policy population
"""Prepare two governed outputs and a consolidated session view.

Inputs:
    Reconciled probabilities and configured RFC thresholds.
Outputs:
    Score frames and the temporary SQL view rfc_scores_combined.
Checks:
    Review class volumes and confirm band 20 contains the highest scores.
"""
# Keep the seven business fields together for downstream comparison.
combined_scores, score_outputs = rank_scores(paired_scores, SCORE_CONFIG, score_stamp)
combined_scores.createOrReplaceTempView("rfc_scores_combined")
# Display aggregate evidence only. No persistent table changes occur here.
for role, scores in score_outputs.items():
    print(role)
    scores.groupBy("decile_20").agg(F.count("*").alias("rows"), F.avg("p1").alias("mean_p1"),
                                    F.sum("prediction").alias("predicted_positive_count")).orderBy("decile_20").show()

# COMMAND ----------
# DBTITLE 1,5. Publish validated scoring results through BupaML
"""Persist approved score outputs and verify each written batch.

Inputs:
    Ranked outputs and an explicit test or production write setting.
Outputs:
    Two Feature Store tables with aggregate metrics for production runs only.
Checks:
    Writes are sequential. If a write or metric fails, inspect both tables
    before recovery. The dev2 writer rejects duplicate batches and keys.
"""
# Leave all persistent writes disabled during local notebook review.
if SCORE_CONFIG["publish_scores"] == "true" or SCORE_CONFIG["write_test_scores"] == "true":
    written_tables = publish_batch(spark, SCORE_CONFIG, score_models, score_outputs, score_stamp)
    print("Verified score tables", written_tables)
else:
    print("Preview only. No scores or metrics published.")

# COMMAND ----------
# DBTITLE 1,6. Release Spark resources after review
"""Finish the scoring session after consuming the temporary view.

Inputs:
    Cached paired and ranked score frames.
Outputs:
    Released memory and removal of the session-only view.
Checks:
    Run after analysis or successful publication.
"""
# Remove only temporary scoring objects created by this notebook.
spark.catalog.dropTempView("rfc_scores_combined")
_ = combined_scores.unpersist()
_ = paired_scores.unpersist()
