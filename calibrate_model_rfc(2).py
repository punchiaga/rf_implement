# Databricks notebook source
# MAGIC %md
# MAGIC # Right Fit Cover | Stage 2 calibration assessment
# MAGIC Estimate how closely the model predicts 90-day cover reviews across monthly policy snapshots.
# MAGIC One policy can contribute several observations. Each snapshot has equal weight.
# MAGIC
# MAGIC **Setup** — Keep both notebooks together in src/train and use the Round 4 environment.
# MAGIC Section 6 fits temporary calibrators on Validation folds. Section 7 creates an MLflow run.
# MAGIC No section scores Test policies, registers a model or changes an alias.
# MAGIC
# MAGIC **Resuming** — Keep the session active. If Sections 1–6 completed with the same data
# MAGIC and model, run only Section 7. A repeat of Section 7 creates another comparison run.

# COMMAND ----------
# DBTITLE 1,Load the configuration, scoring and reporting helpers
# MAGIC %run "./rfc_calibration_functions"

# COMMAND ----------
# DBTITLE 1,1. Resolve BupaML settings and verify the frozen Stage 1 version
"""Confirm which frozen model produced the probabilities being assessed.

Inputs:
    BupaML metadata, job widgets and the Stage 1 MLflow run.
Outputs:
    CAL_CONFIG, the registered PyFunc, its ordered signature and the manifest path.
Checks:
    Stop if the run, version, sampling rate or feature order differs from the
    approved reference. Review the printed catalog and source before scoring.
"""

# Resolve the fixed version through Unity Catalog to prevent alias drift.
mlflow.set_registry_uri("databricks-uc")
# Read job overrides before resolving the model and source locations.
CAL_CONFIG = load_calibration_config(dbutils.widgets)
# Recover the original policy assignments from the verified training run.
stage1, feature_schema, manifest_table = load_frozen_model(CAL_CONFIG)
# Expose the resolved settings for review before any population reads.
print(CAL_CONFIG.model_dump_json(indent=2))
print("Verified Stage 1", CAL_CONFIG.stage1_uri)
print("Manifest", manifest_table)

# COMMAND ----------
# DBTITLE 1,2. Verify the Validation population before collecting features
"""Establish the monthly population used to assess cover review propensity.

Inputs:
    Stage 1 split assignments, the historical snapshot source and model signature.
Outputs:
    validation stays in Spark. monthly_source holds aggregate counts on the driver.
Checks:
    Reconcile distinct policies, policy-month keys and positive outcomes with
    preflight. Valid binary labels alone cannot establish 90-day outcome maturity.
"""

# Restrict the source to Validation policies before collecting any features.
validation = load_validation_snapshots(
    CAL_CONFIG, spark, manifest_table, CAL_CONFIG.source_table, feature_schema.input_names()
)
# Retain a small reference table for independent reconciliation after scoring.
monthly_source = validate_snapshot_population(CAL_CONFIG, validation).toPandas()
# Detect label changes even when the total snapshot count remains constant.
if monthly_source["positives"].sum() != CAL_CONFIG.expected_positives:
    raise ValueError("Validation positives differ from the preflight baseline.")
print(monthly_source.to_string(index=False))

# COMMAND ----------
# DBTITLE 1,3. Score the monthly Validation population in policy batches
"""Generate the probabilities that each calibration method will receive.

Inputs:
    Validation snapshots, frozen Stage 1 model and ordered feature schema.
Outputs:
    calibration_scores holds policy ID, observation time, observed target and
    stage1_probability in memory. Keep this session active for later sections.
Checks:
    Verify each batch has one valid prediction per row and that the sampling
    correction was applied once. Section 4 checks the complete population.
"""

# Score the full monthly population without repeating training downsampling.
calibration_scores = score_validation_batches(
    CAL_CONFIG, validation, stage1, feature_schema
)

# COMMAND ----------
# DBTITLE 1,4. Review Stage 1 probability alignment before calibration
"""Measure overprediction or underprediction before calibration.

Inputs:
    Scored policy-months and the independent Spark totals from Section 2.
Outputs:
    monthly_report contains the event rate, mean prediction and signed gap.
Checks:
    Match row and event counts by month. A gap of +0.01 means predicted risk
    exceeds the observed rate by one percentage point.
"""

# Check policy-month uniqueness and totals before interpreting probability gaps.
monthly_report = reconcile_validation_scores(CAL_CONFIG, calibration_scores, monthly_source)
print(monthly_report.to_string(index=False))
# Use the full population so larger months receive proportionate weight.
print(f"Validation rows: {len(calibration_scores):,}")
print(f"Observed rate: {calibration_scores['target'].mean():.6%}")
print(f"Mean Stage 1 probability: {calibration_scores['stage1_probability'].mean():.6%}")
print("PASS | Validation scores reconciled. No calibrator fitted.")

# COMMAND ----------
# DBTITLE 1,5. Reconcile the Stage 1 observation dates and targets
"""Quantify how the choice of observation affects the measured event rate.

Inputs:
    All monthly scores and the manifest timestamps selected for Stage 1.
Outputs:
    population_basis compares one observation per policy with all policy-months.
Checks:
    Each selected timestamp must match one snapshot with the same target.
    A difference in prevalence alone does not establish its cause.
"""

# Match exact dates to avoid comparing different outcomes for the same policy.
population_basis = compare_snapshot_basis(calibration_scores, spark.table(manifest_table))
print(population_basis.to_string(index=False))

# COMMAND ----------
# DBTITLE 1,6. Compare Stage 1, Platt and isotonic on held-out policies
"""Assess whether calibration improves probability estimates for held-out policies.

Inputs:
    Reconciled monthly scores with complete 90-day outcomes. Confirm outcome
    availability from source history before fitting either candidate.
Outputs:
    oof_predictions retains row order. candidate_metrics ranks pooled results.
    fold_metrics shows each method on each assessment fold.
Checks:
    Expect three methods across five folds. Lower Brier score wins, with log
    loss breaking ties. Review consistency and later-month performance before
    choosing a final method. This cell does not fit a production calibrator.
"""

# Keep every snapshot for a policy together to avoid leakage between folds.
oof_predictions, candidate_metrics, fold_metrics = compare_calibrators(calibration_scores)
# Review the pooled ranking alongside the individual folds for instability.
print(candidate_metrics.to_string(index=False))
print(fold_metrics.to_string(index=False))

# COMMAND ----------
# DBTITLE 1,7. Save aggregate Validation results and the executive monthly plot
"""Preserve the Validation comparison for governance and executive review.

Inputs:
    Frozen run configuration, monthly scores, row-aligned out-of-fold estimates,
    pooled and fold metrics, and the selected versus monthly population summary.
Outputs:
    comparison_run_id identifies a new MLflow run in the Stage 1 experiment.
    The run contains aggregate CSVs, configuration, lineage and PNG/PDF charts.
Checks:
    Confirm the run ID and inspect the monthly chart before sharing. Label these
    as Validation results. A repeated run produces a separate evidence record.
"""

# Log aggregate evidence only. The policy-level scores remain in memory.
comparison_run_id = log_validation_comparison(
    CAL_CONFIG, calibration_scores, oof_predictions, candidate_metrics,
    fold_metrics, population_basis
)
# Retain this ID to link later temporal checks to the exact comparison.
print("Validation comparison run", comparison_run_id)
