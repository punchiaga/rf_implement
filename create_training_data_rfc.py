# Databricks notebook source
# MAGIC %md
# MAGIC # Right Fit Cover | Monthly training data
# MAGIC Place this notebook and the Python file rfc_training_data_functions.py in src/prep.
# MAGIC Run all cells with preflight_only=true to check sources and destinations without writes.
# MAGIC For a build, set preflight_only=false and rerun Sections 1 and 2.
# MAGIC Keep allow_output_overwrite=false for new batches. An explicit rebuild replaces the selected
# MAGIC batch's work tables and final monthly table. Use a unique batch ID for concurrent jobs.
# MAGIC
# MAGIC The default calendar covers January through December 2025 with June 29 substituted for June 30.
# MAGIC For a new period, confirm outcomes_available_through against all five event feeds.
# MAGIC The output contains every eligible monthly policy observation. No split or sampling runs here.

# COMMAND ----------
# DBTITLE 1,Install the approved RFC preparation environment
# MAGIC %pip install bupaml==2.1.6.dev2 cloudpickle==3.0.0

# COMMAND ----------
# DBTITLE 1,Activate the installed packages
"""Start a clean interpreter for the preparation job.

Inputs:
    Installed BupaML dev2 and cloudpickle packages.
Outputs:
    Fresh Python environment with the installed libraries available.
Checks:
    Resolve any package installation failure before continuing.
"""
# Restart once before importing the framework and local Python module.
dbutils.library.restartPython()

# COMMAND ----------
# DBTITLE 1,1. Resolve RFC metadata and the monthly batch
"""Identify the source environment, observation period and output table.

Inputs:
    BupaML metadata, optional extra_args.prep defaults and job widgets.
Outputs:
    Resolved batch settings, framework logger and preparation job.
Checks:
    Confirm the batch ID, calendar, rebuild flag and destination.
"""
import os
import sys
from BupaML.loganalytics import framework_logger

# Resolve the deployed notebook directory without assuming a personal workspace path.
path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
directory = os.path.dirname(path if path.startswith("/Workspace/") else "/Workspace/" + path.lstrip("/"))
if directory not in sys.path:
    sys.path.insert(0, directory)

from rfc_training_data_functions import RFCTrainingPreparation, resolve_config

# Retain job parameters supplied by the bundle. Blank IDs use the BupaML batch timestamp.
logger = framework_logger(name="rfc.prep.training", log_level="INFO")
model, config = resolve_config(dbutils.widgets)
model.print_model_summary(include_bus_meta=True)
job = RFCTrainingPreparation(spark, model, config, logger)
batch_process_id = config.values["batch_process_id"]
print("Batch", batch_process_id, config.stamp)
print("Snapshot dates", config.dates)
print("Destination", config.output)
print("Preflight only", config.values["preflight_only"])
print("Allow batch overwrite", config.values["allow_output_overwrite"])

# COMMAND ----------
# DBTITLE 1,2. Check sources and optionally publish the monthly Delta table
"""Run the selected preparation mode with consistent UTC snapshot boundaries.

Inputs:
    Resolved batch, policy history, feature tables and cover review events.
Outputs:
    Preflight status or the published monthly table name and PT_ metrics.
Checks:
    Validate one policy per snapshot, date coverage, labels and row conservation.
"""
# Keep UTC date calculations local to this execution and restore the original setting.
previous_timezone = spark.conf.get("spark.sql.session.timeZone")
rfc_training_table = None
try:
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    logger.info(f"RFC monthly preparation started | batch={batch_process_id}")
    rfc_training_table = job.run()
finally:
    spark.conf.set("spark.sql.session.timeZone", previous_timezone)

# Expose the batch and table to a downstream task without starting another job.
if rfc_training_table is None:
    print("Preflight passed. No tables or metrics were written.")
else:
    dbutils.jobs.taskValues.set(key="batch_process_id", value=batch_process_id)
    dbutils.jobs.taskValues.set(key="rfc_training_table", value=rfc_training_table)
    print("Monthly training table", rfc_training_table)
