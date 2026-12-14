# Databricks notebook source
# MAGIC %md
# MAGIC # Right Fit Cover | Monthly policy scoring
# MAGIC Use the verified Stage 2 dev2 environment. Keep both notebooks in src/score.
# MAGIC Configure via job widgets or config/models/hi_right_fit_cover.json under extra_args.score.
# MAGIC Section 1 requires only registered models. Section 2 needs scoring_table_name and
# MAGIC batch_process_id. Set ml_catalog and ml_schema separately. Supply batch_process_dttm
# MAGIC as for Switcher. Use a prepared single-snapshot batch with the trained features.
# MAGIC Defaults use versions 1 and 1. Set model_alias to resolve the pair by alias instead.
# MAGIC Set threshold_calibrated and threshold_uncalibrated before Section 4.
# MAGIC Run from the top after any change. Sample bands are diagnostic only.
# MAGIC Publication requires sample_rows=0 and publish_scores=true before Section 1.

# COMMAND ----------
# DBTITLE 1,Load RFC scoring helpers
# MAGIC %run "./rfc_scoring_functions"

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
print(SCORE_CONFIG)
# Validate BupaML naming and both input signatures without customer data.
score_models, feature_specs = resolve_models(SCORE_CONFIG, rfc_meta)

# COMMAND ----------
# DBTITLE 1,2. Prepare one monthly batch for inference
"""Restrict inference to the requested policy snapshot.

Inputs:
    Prepared scoring table, batch ID and ordered model features.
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
score_input.unpersist()

# COMMAND ----------
# DBTITLE 1,4. Apply RFC thresholds and rank the policy population
"""Prepare two governed outputs and a consolidated session view.

Inputs:
    Reconciled probabilities and approved RFC thresholds.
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
                                    F.sum("prediction").alias("predicted_events")).orderBy("decile_20").show()

# COMMAND ----------
# DBTITLE 1,5. Publish full-batch results through BupaML
"""Persist approved score outputs and verify each written batch.

Inputs:
    Complete ranked outputs with explicit publication enabled.
Outputs:
    Two Feature Store tables and aggregate execution metrics.
Checks:
    Writes are sequential. If a write or metric fails, inspect both tables
    before recovery. The dev2 writer rejects duplicate batches and keys.
"""
# Leave all persistent writes disabled during local notebook review.
if SCORE_CONFIG["publish_scores"].lower() == "true":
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
combined_scores.unpersist()
paired_scores.unpersist()
