# Databricks notebook source
# MAGIC %md
# MAGIC # RFC Stage 2 | Validation scoring
# MAGIC Place both source notebooks in src/train. Use the active Round 4 environment.
# MAGIC No Python restart, fitting, Test scoring, registration or table writes occur here.
# MAGIC Results are kept in the notebook session. Confirm outcome maturity before fitting.

# COMMAND ----------
# MAGIC %run "./rfc_calibration_functions"

# COMMAND ----------
# DBTITLE 1,1. Resolve BupaML settings and verify the frozen Stage 1 version
mlflow.set_registry_uri("databricks-uc")
CAL_CONFIG = load_calibration_config(dbutils.widgets)
stage1, feature_schema, manifest_table = load_frozen_model(CAL_CONFIG)
print(CAL_CONFIG.model_dump_json(indent=2))
print("Verified Stage 1", CAL_CONFIG.stage1_uri)
print("Manifest", manifest_table)

# COMMAND ----------
# DBTITLE 1,2. Verify the Validation population before collecting features
validation = load_validation_snapshots(
    CAL_CONFIG, spark, manifest_table, CAL_CONFIG.source_table, feature_schema.input_names()
)
monthly_source = validate_snapshot_population(CAL_CONFIG, validation).toPandas()
if monthly_source["positives"].sum() != CAL_CONFIG.expected_positives:
    raise ValueError("Validation positives differ from the preflight baseline.")
print(monthly_source.to_string(index=False))

# COMMAND ----------
# DBTITLE 1,3. Score monthly Validation snapshots and reconcile outcomes
calibration_scores = score_validation_batches(
    CAL_CONFIG, validation, stage1, feature_schema
)

# COMMAND ----------
# DBTITLE 1,4. Review Stage 1 probability alignment before calibration
monthly_report = reconcile_validation_scores(CAL_CONFIG, calibration_scores, monthly_source)
print(monthly_report.to_string(index=False))
print(f"Validation rows: {len(calibration_scores):,}")
print(f"Observed rate: {calibration_scores['target'].mean():.6%}")
print(f"Mean Stage 1 probability: {calibration_scores['stage1_probability'].mean():.6%}")
print("PASS | Validation scores reconciled. No calibrator fitted.")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 5. Compare selected and monthly Validation populations
# MAGIC Resume here with existing scores after reloading the helper notebook.
# MAGIC Confirm complete outcome coverage before fitting any candidate.

# COMMAND ----------
# DBTITLE 1,5. Reconcile the Stage 1 observation dates and targets
population_basis = compare_snapshot_basis(calibration_scores, spark.table(manifest_table))
print(population_basis.to_string(index=False))

# COMMAND ----------
# DBTITLE 1,6. Compare Stage 1, Platt and isotonic on held-out policies
oof_predictions, candidate_metrics, fold_metrics = compare_calibrators(calibration_scores)
print(candidate_metrics.to_string(index=False))
print(fold_metrics.to_string(index=False))

# COMMAND ----------
# DBTITLE 1,7. Save aggregate Validation results and the executive monthly plot
comparison_run_id = log_validation_comparison(
    CAL_CONFIG, calibration_scores, oof_predictions, candidate_metrics,
    fold_metrics, population_basis
)
print("Validation comparison run", comparison_run_id)
