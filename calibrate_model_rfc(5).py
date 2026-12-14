# Databricks notebook source
# MAGIC %md
# MAGIC # Right Fit Cover | Stage 2 calibration assessment
# MAGIC Estimate how closely the model predicts 90-day cover reviews across monthly policy snapshots.
# MAGIC One policy can contribute several observations. Each snapshot has equal weight.
# MAGIC
# MAGIC **Setup** — Keep both notebooks together in src/train and use the Round 4 environment.
# MAGIC Section 6 fits temporary calibrators on Validation folds. Section 7 creates an MLflow run.
# MAGIC Sections 11–13 evaluate Test, package the model and optionally register a candidate.
# MAGIC No alias is changed. For an existing fit, run the helper and resume at 11A.
# MAGIC
# MAGIC **Resuming** — Keep the session active. If Sections 1–6 completed with the same data
# MAGIC and model, reuse the existing Section 7 run ID. Section 10 logs a separate mapping.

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

# COMMAND ----------
# MAGIC %md
# MAGIC ## 8. Check probability accuracy and customer prioritisation
# MAGIC Resume with the Section 6 objects and Section 7 run ID in the same session.
# MAGIC These are pooled Validation results. A different mapping was fitted in each fold.
# MAGIC Recheck ranking on the frozen model during independent evaluation.

# COMMAND ----------
# DBTITLE 1,8A. Compare risk groups, ranking and targeting capacity
"""Assess whether calibration changes which policy-months receive priority.

Inputs:
    Reconciled Validation scores and aligned out-of-fold candidate predictions.
Outputs:
    validation_reports contains ranking, reliability, targeting and common bands.
Checks:
    Inspect the highest-risk bands and top 1%, 5%, 10% and 20% lift. A split
    tie means only some equally scored observations fit the available capacity.
    Fractional events are expected counts under random tie-breaking.
"""

# Compare the three methods on identical outcomes without fitting another model.
validation_reports = validation_diagnostics(calibration_scores, oof_predictions, CAL_CONFIG)

# Review discrimination and the share of observations receiving repeated scores.
print(validation_reports["ranking"].to_string(index=False))
# Compare targeting lift and the size of each group crossing a decision threshold.
print(validation_reports["targeting"].to_string(index=False))
# Keep customer groups fixed when comparing signed gaps in percentage points.
print(validation_reports["common_bands"].to_string(index=False))
# Inspect the calibration of the highest-risk decile under each method's own ranking.
reliability = validation_reports["reliability"]
print(reliability[reliability.decile == 1].to_string(index=False))

# COMMAND ----------
# DBTITLE 1,8B. Append aggregate diagnostics to the existing comparison run
"""Save reviewed Validation evidence alongside the Section 7 metrics.

Inputs:
    Section 7 comparison_run_id and the reviewed Section 8A tables.
Outputs:
    Four aggregate CSVs and three charts in PNG and PDF in the same run.
Checks:
    Verify the existing run lineage before logging. Inspect the chart scales
    when comparing calibration gaps. Repeating this cell targets the same paths.
"""

# Reuse the original evidence record and leave the model registry unchanged.
log_validation_diagnostics(CAL_CONFIG, comparison_run_id, validation_reports)
print("Validation diagnostics logged to", comparison_run_id)

# COMMAND ----------
# MAGIC %md
# MAGIC ## 9. Assess calibration stability across later months
# MAGIC Reuse the existing Validation scores. This backtest varies the calibrator only.
# MAGIC The same policy can recur over time. Section 6 separately tests policy isolation.

# COMMAND ----------
# DBTITLE 1,9A. Review monthly errors and high-risk customer groups
"""Check whether earlier outcomes support reliable predictions in later months.

Inputs:
    Section 3 Validation scores, the verified configuration and Section 7 run ID.
Outputs:
    temporal_review contains month-level results and snapshot-weighted losses.
Checks:
    Verify six assessment months and three methods each. Review December and
    the top risk group separately. Positive gaps mean risk is overstated.
"""

# Reconcile the recovered run and the recomputed candidate metrics before fitting.
verify_comparison_run(CAL_CONFIG, comparison_run_id, candidate_metrics)

# Retain the historical 93-day maturity buffer and July–December assessment period.
temporal_review = assess_temporal_calibration(
    CAL_CONFIG, calibration_scores, start_month="2025-07", maturity_days=OUTCOME_WINDOW_DAYS + DATA_AVAILABILITY_LAG_DAYS
)
# Examine monthly drift before interpreting the pooled ranking.
print(temporal_review["monthly"].to_string(index=False))
print(temporal_review["pooled"].to_string(index=False))

# COMMAND ----------
# DBTITLE 1,9B. Save the temporal assessment alongside the grouped comparison
"""Preserve aggregate evidence for model governance and executive reporting.

Inputs:
    Reviewed temporal results and the verified comparison run ID.
Outputs:
    Two CSVs, assessment settings and a monthly gap chart in PNG and PDF.
Checks:
    Repeating this cell targets the same paths. Review existing evidence first.
"""

# Attach the new evidence without reopening the completed comparison run.
log_temporal_review(CAL_CONFIG, comparison_run_id, candidate_metrics, temporal_review)
print("Temporal evidence logged", comparison_run_id)

# COMMAND ----------
# DBTITLE 1,10. Freeze only after reviewing temporal results and outcome completeness
"""Fit the reviewed calibration mapping on all eligible Validation snapshots.

Inputs:
    Set reviewed_method and outcomes_complete_through using the decision and
    verified source coverage. Use YYYY-MM-DD for the inclusive outcome date.
Outputs:
    A new MLflow fit run, mapping URI and pre-Test contract. No UC registration.
Checks:
    Empty settings skip fitting. Verify the mapping URI and reload error.
    Each execution with populated settings creates a separate fit run.
"""

# Leave blank until both the temporal review and source coverage are confirmed.
reviewed_method = ""
outcomes_complete_through = ""
# Enter the separate date when the outcome feed became available.
data_available_on = ""

# Protect the Test population and avoid fitting on incomplete outcome windows.
if reviewed_method and outcomes_complete_through and data_available_on:
    frozen_mapping = freeze_validation_mapping(
        CAL_CONFIG, calibration_scores, comparison_run_id, candidate_metrics,
        temporal_review, reviewed_method, outcomes_complete_through, data_available_on,
    )
    print(json.dumps(frozen_mapping, indent=2))
else:
    print("Fit skipped pending method review and outcome coverage confirmation.")

# COMMAND ----------
# DBTITLE 1,11A. Resume the completed fit and reconcile monthly Test history
"""Confirm that the Test population is separate from calibration fitting.

Inputs:
    Approved Section 10 fit ID, training manifest and current job settings.
Outputs:
    Frozen models, Test snapshots and monthly control totals.
Checks:
    Confirm outcome coverage through March and feed availability in April.
    Review monthly counts before starting batch inference.
"""

# Restore the approved fit directly so a restart never triggers retraining.
fit_id = "7d3fc3b3061744c294f0addd2b15ed57"
mlflow.set_registry_uri("databricks-uc")
CAL_CONFIG = load_calibration_config(dbutils.widgets)
stage1, feature_schema, manifest_table = load_frozen_model(CAL_CONFIG)
frozen, mapping = restore_rfc_fit(CAL_CONFIG, fit_id)
print(json.dumps(frozen, indent=2))

# Recover monthly outcomes for the original Test policies only.
test_history, test_controls = load_test_history(
    spark, CAL_CONFIG, manifest_table, feature_schema.input_names(), frozen
)
print(test_controls.to_string(index=False))

# COMMAND ----------
# DBTITLE 1,11B. Evaluate the locked models on monthly Test snapshots
"""Measure the effect of calibration on probability accuracy and targeting.

Inputs:
    Reconciled Test snapshots, frozen Stage 1 and fitted isotonic mapping.
Outputs:
    Aggregate performance, monthly rates, risk deciles and targeting results.
Checks:
    Review monthly gaps and top-decile performance. Keep the mapping fixed.
"""

# Limit driver memory by collecting one feature batch at a time.
test_scores = score_validation_batches(
    CAL_CONFIG, test_history, stage1, feature_schema, population="Test"
)
# Validate scored counts against Spark before interpreting performance.
test_reports = evaluate_frozen_test(test_scores, test_controls, mapping)
for table, report in test_reports.items():
    print(table, report.to_string(index=False), sep="\n")

# COMMAND ----------
# DBTITLE 1,11C. Archive aggregate Test evidence
"""Retain a traceable evaluation for model review.

Inputs:
    Reviewed Test tables and frozen fit contract.
Outputs:
    A new Test run with CSV tables and PNG and PDF calibration charts.
Checks:
    Execute once and retain the Test run ID. No policy data is logged.
"""

# Keep independent results separate from model selection evidence.
test_run_id = log_test_evidence(frozen, test_reports)
print("Test run", test_run_id)

# COMMAND ----------
# DBTITLE 1,12. Package the calibrated PyFunc after Test review
"""Verify that the deployable model reproduces both class probabilities.

Inputs:
    Reviewed Test run, approved mapping and prepared Validation features.
Outputs:
    Logged model URI after local reload and Spark scoring checks.
Checks:
    Both scoring paths must match the reference within 1e-12.
    Each execution creates a new logged model. No UC version is created here.
"""

# Use Validation features for parity checks without saving any customer examples.
validation_probe = load_validation_snapshots(
    CAL_CONFIG, spark, manifest_table, CAL_CONFIG.source_table, feature_schema.input_names()
)
sample = prepare_model_input(validation_probe.limit(128).toPandas(), feature_schema)
# Calculate the reference independently of the packaged model.
base_probability = stage1.predict(sample)["stage1_probability"].to_numpy(dtype=float)
positive = mapping.predict(base_probability)
expected_pairs = np.column_stack((1.0 - positive, positive))

# Package only the two frozen model components and check distributed inference.
candidate_uri = package_candidate(
    spark, frozen, test_run_id, feature_schema, sample, expected_pairs
)
print("Verified calibrated candidate", candidate_uri)

# COMMAND ----------
# DBTITLE 1,13. Register a reviewed calibrated candidate without changing aliases
"""Create a separate Unity Catalog version only after explicit review.

Inputs:
    Verified candidate URI and registration switch.
Outputs:
    Calibrated version URI and a successful registered-model parity check.
Checks:
    Keep registration disabled until approval. Each enabled run creates a version.
"""

# Keep the existing uncalibrated version available for ranking and scoring.
register_candidate = False
if register_candidate:
    candidate_name = CAL_CONFIG.registered_name.removesuffix("_uncalibrated") + "_calibrated"
    if not CAL_CONFIG.registered_name.endswith("_uncalibrated"):
        raise ValueError("Unexpected Stage 1 registered name.")
    # Verify the package belongs to the reviewed assessment before creating a version.
    package_run = mlflow.get_run(mlflow.models.get_model_info(candidate_uri).run_id)
    if (package_run.info.status != "FINISHED"
            or package_run.data.tags.get("test_run_id") != test_run_id
            or package_run.data.tags.get("fit_run_id") != fit_id
            or not 0 <= package_run.data.metrics.get("spark_max_error", np.inf) <= 1e-12):
        raise ValueError("Candidate lineage or Spark verification failed.")
    version = mlflow.register_model(candidate_uri, candidate_name)
    registered_uri = f"models:/{candidate_name}/{version.version}"
    print("Created version", registered_uri)
    # Verify the exact version before handing it to the scoring pipeline.
    registered_pairs = mlflow.pyfunc.load_model(registered_uri).predict(sample)
    np.testing.assert_allclose(registered_pairs, expected_pairs, rtol=0, atol=1e-12, equal_nan=False)
    print("Verified registered version", registered_uri)
else:
    print("Registration disabled. No version or alias changes.")
