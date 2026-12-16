# Databricks notebook source
# MAGIC %md
# MAGIC # Start Process
# MAGIC Select one snapshot per RFC policy and publish disjoint training, validation and test tables.
# MAGIC Reproduce a split with the same source data, Spark settings and seeds.

# COMMAND ----------

# MAGIC %pip install bupaml==2.1.6.dev2 cloudpickle==3.0.0

# COMMAND ----------

dbutils.widgets.removeAll()

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

spark.conf.set("spark.sql.adaptive.enabled", "true")

# COMMAND ----------

# Use the same batch ID and prefix as the monthly source table.
dbutils.widgets.text("batch_process_dttm", "")
dbutils.widgets.text("batch_process_id", "20261119034822")
dbutils.widgets.text("user_prefix", "NS")
dbutils.widgets.text("lakehouse_catalog", "bdp4_prod_lh")
dbutils.widgets.text("fs_schema", "ml_hi_feature_store")
dbutils.widgets.text("ml_catalog", "bdp4_prod_ml_build")
dbutils.widgets.text("ml_schema", "hi_customer_right_fit_cover_data")
dbutils.widgets.text("train_start_date", "2025-01-01")
dbutils.widgets.text("num_of_months", "12")
dbutils.widgets.text("model_name", "rfc")

# COMMAND ----------

batch_process_id = dbutils.widgets.get("batch_process_id")
user_prefix = dbutils.widgets.get("user_prefix")
lakehouse_catalog = dbutils.widgets.get("lakehouse_catalog")
ml_catalog = dbutils.widgets.get("ml_catalog")
ml_schema = dbutils.widgets.get("ml_schema")
fs_schema = dbutils.widgets.get("fs_schema")
train_start_date = dbutils.widgets.get("train_start_date")
num_of_months = dbutils.widgets.get("num_of_months")
model_name = dbutils.widgets.get("model_name")

# COMMAND ----------

from BupaML.ml.utils import generate_batch_process_dttm

# COMMAND ----------

batch_process_dttm = generate_batch_process_dttm(
    dbutils.widgets.get("batch_process_dttm"), return_tz="datetime"
)

if dbutils.widgets.get("batch_process_id"):
    batch_process_id = dbutils.widgets.get("batch_process_id")
else:
    batch_process_id = batch_process_dttm.strftime("%Y%m%d%H%M%S")


print(f"batch_process_id: {batch_process_id}")
print(f"batch_process_dttm: {batch_process_dttm}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Configuration and new table paths

# COMMAND ----------

"""Define the batch, output tables and reproducible split settings."""

RFC_DATA_CONFIG = {
    "catalog": ml_catalog,
    "schema": ml_schema,
    "batch_process_id": batch_process_id,
    "user_prefix": user_prefix,
    # Dataset split configuration
    "train_pct": 81,
    "validation_pct": 9,
    "test_pct": 10,
    # Deterministic allocation and split configuration
    "allocation_seed": 42,
    "split_seed": 43,
    "monthly_share_tolerance_pct_point": 1.0,
}

assert (
    RFC_DATA_CONFIG["train_pct"] + RFC_DATA_CONFIG["validation_pct"] + RFC_DATA_CONFIG["test_pct"]
) == 100, "Train/validation/test percentages must total 100"

assert (
    RFC_DATA_CONFIG["allocation_seed"] != RFC_DATA_CONFIG["split_seed"]
), "Allocation and split seeds must be different"

RFC_SCHEMA_PATH = f"{RFC_DATA_CONFIG['catalog']}." f"{RFC_DATA_CONFIG['schema']}"
# Preserve the source suffix used by the original RFC batch.
RFC_SOURCE_TABLE = f"{RFC_SCHEMA_PATH}." f"rfc_training_{batch_process_id}_test_3_{user_prefix}"
RFC_UNIQUE_POLICY_MANIFEST_TABLE = (
    f"{RFC_SCHEMA_PATH}." f"rfc_training_{batch_process_id}_unique_policy_manifest"
)
RFC_TRAIN_UNIQUE_POLICY_TABLE = (
    f"{RFC_SCHEMA_PATH}." f"rfc_training_{batch_process_id}_train_unique_policy"
)
RFC_VALIDATION_UNIQUE_POLICY_TABLE = (
    f"{RFC_SCHEMA_PATH}." f"rfc_training_{batch_process_id}_validation_unique_policy"
)
RFC_TEST_UNIQUE_POLICY_TABLE = (
    f"{RFC_SCHEMA_PATH}." f"rfc_training_{batch_process_id}_test_unique_policy"
)

print("Source:", RFC_SOURCE_TABLE)
print("Manifest:", RFC_UNIQUE_POLICY_MANIFEST_TABLE)
print("Train:", RFC_TRAIN_UNIQUE_POLICY_TABLE)
print("Validation:", RFC_VALIDATION_UNIQUE_POLICY_TABLE)
print("Test:", RFC_TEST_UNIQUE_POLICY_TABLE)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Load source and validate baseline

# COMMAND ----------

"""Establish the valid policy population before allocating snapshots."""

# Cache only the keys and label until selection is complete.
source_keys_df = (
    spark.table(RFC_SOURCE_TABLE)
    .select("policy_id", "effective_dttm", "target")
    .where(
        F.col("policy_id").isNotNull()
        & F.col("effective_dttm").isNotNull()
        & F.col("target").isin(0, 1)
    )
    .persist(StorageLevel.DISK_ONLY)
)

# Measure snapshot volume separately from the number of policies.
source_summary = source_keys_df.agg(
    F.count("*").alias("row_count"),
    F.countDistinct("policy_id").alias("policy_count"),
    F.sum("target").alias("positive_row_count"),
).first()

# Reject ambiguous policy and snapshot keys before ranking.
source_duplicate_keys = (
    source_keys_df.groupBy("policy_id", "effective_dttm")
    .count()
    .filter(F.col("count") > 1)
    .limit(1)
    .count()
)

print(f"Source rows: {source_summary['row_count']:,}")
print(f"Source policies: {source_summary['policy_count']:,}")
print(f"Source positive rows: {source_summary['positive_row_count']:,}")
print(f"Duplicate policy-snapshot keys: {source_duplicate_keys:,}")

# Historical totals vary by batch. Reconcile every subsequent stage to this source.
expected_policies = source_summary["policy_count"]
assert expected_policies > 0, "No valid policy snapshots in the source batch"
assert source_duplicate_keys == 0, "Source contains duplicate policy-snapshot keys"

# A single positive snapshot makes the policy ever-positive.
policy_labels_df = (
    source_keys_df.groupBy("policy_id")
    .agg(F.max("target").alias("policy_target"))
    .persist(StorageLevel.DISK_ONLY)
)

# Report the class balance at policy level.
policy_label_summary = policy_labels_df.groupBy("policy_target").count().orderBy("policy_target")

display(policy_label_summary)

policy_counts = {row["policy_target"]: row["count"] for row in policy_label_summary.collect()}

# Count each policy once, even when several snapshots are positive.
expected_positive = policy_counts.get(1, 0)
expected_negative = policy_counts.get(0, 0)
assert expected_positive + expected_negative == expected_policies, "Policy labels do not reconcile"

print("Source baseline and policy classification checks passed.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Build the eligible candidate population

# COMMAND ----------

"""Keep positive snapshots for ever-positive policies and all valid snapshots for other policies."""

# Restrict the candidate pool before calculating allocation weights.
candidate_df = source_keys_df.join(policy_labels_df, on="policy_id", how="inner").filter(
    ((F.col("policy_target") == 1) & (F.col("target") == 1)) | (F.col("policy_target") == 0)
)

# Counts how many eligible snapshots each policy has available for representative-record selection.
eligible_snapshot_counts_df = candidate_df.groupBy("policy_id").agg(
    F.count("*").alias("eligible_snapshot_count")
)

# Retain the candidate count for the manifest.
candidate_df = candidate_df.join(eligible_snapshot_counts_df, on="policy_id", how="inner").persist(
    StorageLevel.DISK_ONLY
)

# Validates that the candidate population still contains the complete set of unique policies
candidate_policy_summary = candidate_df.agg(
    F.countDistinct("policy_id").alias("candidate_policy_count"),
    F.countDistinct(F.when(F.col("policy_target") == 1, F.col("policy_id"))).alias(
        "positive_policy_count"
    ),
    F.countDistinct(F.when(F.col("policy_target") == 0, F.col("policy_id"))).alias(
        "negative_policy_count"
    ),
).first()  # flatted to keep the single summary row

print(f"Candidate policies: " f"{candidate_policy_summary['candidate_policy_count']:,}")
print(f"Positive candidate policies: " f"{candidate_policy_summary['positive_policy_count']:,}")
print(f"Negative candidate policies: " f"{candidate_policy_summary['negative_policy_count']:,}")

# Check that eligibility preserved both policy classes.
assert candidate_policy_summary["candidate_policy_count"] == expected_policies
assert candidate_policy_summary["positive_policy_count"] == expected_positive
assert candidate_policy_summary["negative_policy_count"] == expected_negative

print("Eligible candidate population created successfully.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Deterministic weighted snapshot allocation

# COMMAND ----------

"""Weight eligible snapshots by month within each target class."""

# Calculates each month’s share of source snapshots within each target class,
# providing the temporal weights used during representative-record selection
source_monthly_distribution_df = (
    source_keys_df.groupBy("effective_dttm", "target")
    .agg(F.count("*").alias("source_class_month_count"))
    .withColumn(
        "source_class_total", F.sum("source_class_month_count").over(Window.partitionBy("target"))
    )
    .withColumn(
        "source_month_share", F.col("source_class_month_count") / F.col("source_class_total")
    )
    .select(
        "effective_dttm",
        F.col("target").alias("policy_target"),
        "source_class_month_count",
        "source_month_share",
    )
)


allocation_seed = RFC_DATA_CONFIG["allocation_seed"]
hash_modulus = 2147483647

# assigns each eligible snapshot a deterministic hash, converts it to a uniform value,
# and calculates a weighted allocation score using its target-class monthly share.
allocation_candidates_df = (
    candidate_df.join(
        source_monthly_distribution_df, on=["effective_dttm", "policy_target"], how="inner"
    )
    .withColumn(
        "allocation_hash",
        F.pmod(
            F.xxhash64(F.col("policy_id"), F.col("effective_dttm"), F.lit(allocation_seed)),
            F.lit(hash_modulus),
        ),
    )
    .withColumn(
        "allocation_uniform", (F.col("allocation_hash") + F.lit(1.0)) / F.lit(hash_modulus + 1.0)
    )
    .withColumn(
        "allocation_score", -F.log(F.col("allocation_uniform")) / F.col("source_month_share")
    )
)

# defines the deterministic ranking order of eligible snapshots within each policy,
# prioritising the lowest allocation score with hash and date as tie-breakers
allocation_window = Window.partitionBy("policy_id").orderBy(
    F.col("allocation_score"), F.col("allocation_hash"), F.col("effective_dttm")
)

# Ranks the eligible snapshots within each policy and retains only the top-ranked record
selected_keys_df = (
    allocation_candidates_df.withColumn("allocation_rank", F.row_number().over(allocation_window))
    .filter(F.col("allocation_rank") == 1)
    .select(
        "policy_id",
        F.col("effective_dttm").alias("selected_effective_dttm"),
        "policy_target",
        "eligible_snapshot_count",
        "allocation_hash",
    )
    .persist(StorageLevel.DISK_ONLY)
)

print("Deterministic policy-snapshot allocation completed.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Validate main allocation

# COMMAND ----------

"""Check that each policy has one eligible source record."""

# Reconcile the selected population to the source.
master_summary = selected_keys_df.agg(
    F.count("*").alias("row_count"),
    F.countDistinct("policy_id").alias("policy_count"),
    F.sum("policy_target").alias("positive_policy_count"),
).first()

# Checks that no policy_id appears more than once, validating the one-record-per-policy requirement.
master_duplicate_policies = (
    selected_keys_df.groupBy("policy_id").count().filter(F.col("count") > 1).limit(1).count()
)

# Verify the selected snapshot against its original label.
selected_source_validation_df = selected_keys_df.alias("selected").join(
    source_keys_df.alias("source"),
    (F.col("selected.policy_id") == F.col("source.policy_id"))
    & (F.col("selected.selected_effective_dttm") == F.col("source.effective_dttm")),
    how="left",
)

# Counts any selected records that cannot be matched to the source
# and any positive policies represented by a non-positive source snapshot.
selected_source_validation = selected_source_validation_df.agg(
    F.sum(F.when(F.col("source.policy_id").isNull(), 1).otherwise(0)).alias(
        "unmatched_selected_rows"
    ),
    F.sum(
        F.when((F.col("selected.policy_target") == 1) & (F.col("source.target") != 1), 1).otherwise(
            0
        )
    ).alias("invalid_positive_rows"),
).first()

print(f"Master rows: {master_summary['row_count']:,}")
print(f"Master policies: {master_summary['policy_count']:,}")
print(f"Master positive policies: " f"{master_summary['positive_policy_count']:,}")
print(f"Duplicate policies: {master_duplicate_policies:,}")
print(f"Unmatched selected rows: " f"{selected_source_validation['unmatched_selected_rows']:,}")
print(f"Invalid positive rows: " f"{selected_source_validation['invalid_positive_rows']:,}")

# Enforce the expected population, policy uniqueness, source traceability,
#  and positive-record integrity before proceeding.
assert master_summary["row_count"] == expected_policies
assert master_summary["policy_count"] == expected_policies
assert master_summary["positive_policy_count"] == expected_positive
assert master_duplicate_policies == 0
assert selected_source_validation["unmatched_selected_rows"] == 0
assert selected_source_validation["invalid_positive_rows"] == 0

# Calculates the monthly distribution of selected policies separately within each policy target class.
master_monthly_distribution_df = (
    selected_keys_df.groupBy(
        F.col("selected_effective_dttm").alias("effective_dttm"), "policy_target"
    )
    .agg(F.count("*").alias("selected_class_month_count"))
    .withColumn(
        "selected_class_total",
        F.sum("selected_class_month_count").over(Window.partitionBy("policy_target")),
    )
    .withColumn(
        "selected_month_share", F.col("selected_class_month_count") / F.col("selected_class_total")
    )
)

# Compares selected versus source monthly class shares and
# calculates the absolute difference in percentage points for each month and target class.
monthly_distribution_validation_df = (
    master_monthly_distribution_df.join(
        source_monthly_distribution_df, on=["effective_dttm", "policy_target"], how="inner"
    )
    .withColumn("source_share_pct", F.round(F.col("source_month_share") * 100, 4))
    .withColumn("selected_share_pct", F.round(F.col("selected_month_share") * 100, 4))
    .withColumn(
        "absolute_difference_pct_point",
        F.round(F.abs(F.col("selected_month_share") - F.col("source_month_share")) * 100, 4),
    )
    .orderBy("policy_target", "effective_dttm")
)

display(monthly_distribution_validation_df)

monthly_tolerance = RFC_DATA_CONFIG["monthly_share_tolerance_pct_point"]

# Counts the month-and-target combinations where the selected distribution
# differs from the source by more than the configured tolerance.

failed_monthly_distributions = monthly_distribution_validation_df.filter(
    F.col("absolute_difference_pct_point") > F.lit(monthly_tolerance)
).count()


if failed_monthly_distributions == 0:
    print("PASS: Monthly class distribution is within the agreed tolerance.")
else:
    print(
        f"WARNING: {failed_monthly_distributions} monthly class distributions "
        f"exceeded the agreed {monthly_tolerance:.1f} pp tolerance."
    )
    print("Review the displayed allocation results.")

print("Master allocation validation completed.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Create the stratified Train/Validation/Test split

# COMMAND ----------

"""Rank policies within each class and snapshot. Test receives the remainder after rounding down."""

split_seed = RFC_DATA_CONFIG["split_seed"]

split_window = Window.partitionBy("policy_target", "selected_effective_dttm").orderBy(
    F.pmod(F.xxhash64(F.col("policy_id"), F.lit(split_seed)), F.lit(hash_modulus)),
    F.col(
        "policy_id"
    ),  # the secondary ordering field, resolving any hash collision deterministically
)

stratum_window = Window.partitionBy("policy_target", "selected_effective_dttm")

split_manifest_df = (
    selected_keys_df.withColumn("stratum_row_number", F.row_number().over(split_window))
    .withColumn("stratum_count", F.count("*").over(stratum_window))
    .withColumn(
        "train_count",
        F.floor(F.col("stratum_count") * F.lit(RFC_DATA_CONFIG["train_pct"]) / F.lit(100)),
    )
    .withColumn(
        "validation_count",
        F.floor(F.col("stratum_count") * F.lit(RFC_DATA_CONFIG["validation_pct"]) / F.lit(100)),
    )
    .withColumn(
        "dataset",
        F.when(F.col("stratum_row_number") <= F.col("train_count"), "train")
        .when(
            F.col("stratum_row_number") <= F.col("train_count") + F.col("validation_count"),
            "validation",
        )
        .otherwise("test"),
    )
    .select(
        "policy_id",
        "selected_effective_dttm",
        "policy_target",
        "dataset",
        "eligible_snapshot_count",
        "allocation_hash",
    )
    .persist(StorageLevel.DISK_ONLY)
)

split_summary_df = (
    split_manifest_df.groupBy("dataset")
    .agg(F.count("*").alias("policy_count"), F.sum("policy_target").alias("positive_policy_count"))
    .withColumn(
        "percentage",
        F.round(F.col("policy_count") * 100 / F.sum("policy_count").over(Window.partitionBy()), 2),
    )
    .withColumn(
        "target_rate", F.round(F.col("positive_policy_count") * 100 / F.col("policy_count"), 2)
    )
    .orderBy("dataset")
)

display(split_summary_df)

train_policies = split_manifest_df.filter(F.col("dataset") == "train").select("policy_id")

validation_policies = split_manifest_df.filter(F.col("dataset") == "validation").select("policy_id")

test_policies = split_manifest_df.filter(F.col("dataset") == "test").select("policy_id")

overlaps = {
    "Train vs Validation": train_policies.join(validation_policies, "policy_id", "inner")
    .limit(1)
    .count(),
    "Train vs Test": train_policies.join(test_policies, "policy_id", "inner").limit(1).count(),
    "Validation vs Test": validation_policies.join(test_policies, "policy_id", "inner")
    .limit(1)
    .count(),
}

for name, count in overlaps.items():
    print(f"{name} overlap: {count:,}")
    assert count == 0, f"Policy leakage detected: {name}"

split_reconciliation = split_manifest_df.agg(
    F.count("*").alias("row_count"),
    F.countDistinct("policy_id").alias("policy_count"),
    F.sum("policy_target").alias("positive_policy_count"),
    F.countDistinct("dataset").alias("dataset_count"),
).first()

assert split_reconciliation["row_count"] == expected_policies
assert split_reconciliation["policy_count"] == expected_policies
assert split_reconciliation["positive_policy_count"] == expected_positive
assert split_reconciliation["dataset_count"] == 3

print("Split reconciliation and policy isolation checks passed.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Persist the narrow manifest
# MAGIC Store keys and allocation details separately from features.

# COMMAND ----------

"""Save the selected keys and split assignments for traceability."""

assert not spark.catalog.tableExists(
    RFC_UNIQUE_POLICY_MANIFEST_TABLE
), f"Table already exists: {RFC_UNIQUE_POLICY_MANIFEST_TABLE}"

print(f"Writing manifest: {RFC_UNIQUE_POLICY_MANIFEST_TABLE}")

(split_manifest_df.write.format("delta").saveAsTable(RFC_UNIQUE_POLICY_MANIFEST_TABLE))

print("Unique-policy manifest created successfully.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Join features back and validate row preservation

# COMMAND ----------

"""Recover features using the selected policy and snapshot keys."""

source_df = spark.table(RFC_SOURCE_TABLE)

selected_wide_df = (
    split_manifest_df.select("policy_id", "selected_effective_dttm", "policy_target", "dataset")
    .join(
        source_df,
        (split_manifest_df["policy_id"] == source_df["policy_id"])
        & (split_manifest_df["selected_effective_dttm"] == source_df["effective_dttm"]),
        how="inner",
    )
    .drop(source_df["policy_id"])
    .drop(source_df["effective_dttm"])
    .withColumnRenamed("selected_effective_dttm", "effective_dttm")
)

wide_join_summary = selected_wide_df.agg(
    F.count("*").alias("row_count"),
    F.countDistinct("policy_id").alias("policy_count"),
    F.sum("target").alias("positive_row_count"),
).first()

print(f"Wide joined rows: {wide_join_summary['row_count']:,}")
print(f"Wide joined policies: {wide_join_summary['policy_count']:,}")
print(f"Wide joined positive rows: " f"{wide_join_summary['positive_row_count']:,}")

assert (
    wide_join_summary["row_count"] == expected_policies
), "Feature join changed the expected row count"
assert (
    wide_join_summary["policy_count"] == expected_policies
), "Feature join created duplicate policies"
assert (
    wide_join_summary["positive_row_count"] == expected_positive
), "Feature join changed the positive-policy count"

target_mismatches = (
    selected_wide_df.filter(F.col("target") != F.col("policy_target")).limit(1).count()
)

assert target_mismatches == 0, "Source target does not match the manifest policy target"

train_df = selected_wide_df.filter(F.col("dataset") == "train").drop("dataset", "policy_target")

validation_df = selected_wide_df.filter(F.col("dataset") == "validation").drop(
    "dataset", "policy_target"
)

test_df = selected_wide_df.filter(F.col("dataset") == "test").drop("dataset", "policy_target")

print("Wide Train, Validation and Test DataFrames created successfully.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Persist new datasets without overwriting existing tables

# COMMAND ----------

RFC_OUTPUT_DATASETS = {
    "train_unique_policy": (train_df, RFC_TRAIN_UNIQUE_POLICY_TABLE),
    "validation_unique_policy": (validation_df, RFC_VALIDATION_UNIQUE_POLICY_TABLE),
    "test_unique_policy": (test_df, RFC_TEST_UNIQUE_POLICY_TABLE),
}

for dataset_name, (_, table_name) in RFC_OUTPUT_DATASETS.items():
    assert not spark.catalog.tableExists(table_name), f"Table already exists: {table_name}"

for dataset_name, (df, table_name) in RFC_OUTPUT_DATASETS.items():
    print(f"Writing {dataset_name}: {table_name}")

    (df.write.format("delta").saveAsTable(table_name))

    print(f"Completed: {dataset_name}")

print("\nAll three unique-policy RFC Delta tables created successfully.")

for dataset_name, (_, table_name) in RFC_OUTPUT_DATASETS.items():
    print(f" {dataset_name}: {table_name}")

# COMMAND ----------

# DBTITLE 1,Verify persisted splits against the manifest


# Reload persisted tables

persisted_datasets = {
    "train": spark.table(RFC_TRAIN_UNIQUE_POLICY_TABLE),
    "validation": spark.table(RFC_VALIDATION_UNIQUE_POLICY_TABLE),
    "test": spark.table(RFC_TEST_UNIQUE_POLICY_TABLE),
}

manifest_df = spark.table(RFC_UNIQUE_POLICY_MANIFEST_TABLE)

# 1. Row counts, policy counts and target distributions

dataset_summaries = []

for name, df in persisted_datasets.items():
    summary = (
        df.agg(
            F.count("*").alias("row_count"),
            F.countDistinct("policy_id").alias("policy_count"),
            F.sum("target").alias("positive_count"),
        )
        .withColumn("dataset", F.lit(name))
        .withColumn("negative_count", F.col("row_count") - F.col("positive_count"))
        .withColumn(
            "target_rate_pct", F.round(F.col("positive_count") * 100 / F.col("row_count"), 4)
        )
        .select(
            "dataset",
            "row_count",
            "policy_count",
            "positive_count",
            "negative_count",
            "target_rate_pct",
        )
    )

    dataset_summaries.append(summary)

persisted_summary_df = dataset_summaries[0]

for df in dataset_summaries[1:]:
    persisted_summary_df = persisted_summary_df.unionByName(df)

display(persisted_summary_df)

combined_summary = persisted_summary_df.agg(
    F.sum("row_count").alias("row_count"),
    F.sum("policy_count").alias("policy_count"),
    F.sum("positive_count").alias("positive_count"),
    F.sum("negative_count").alias("negative_count"),
).first()

print(f"Combined rows: {combined_summary['row_count']:,}")
print(f"Combined policies: {combined_summary['policy_count']:,}")
print(f"Combined positives: {combined_summary['positive_count']:,}")
print(f"Combined negatives: {combined_summary['negative_count']:,}")

assert combined_summary["row_count"] == expected_policies
assert combined_summary["policy_count"] == expected_policies
assert combined_summary["positive_count"] == expected_positive
assert combined_summary["negative_count"] == expected_negative

for name, df in persisted_datasets.items():
    duplicate_policies = df.groupBy("policy_id").count().filter(F.col("count") > 1).limit(1).count()

    print(f"{name} duplicate policies: {duplicate_policies:,}")

    assert duplicate_policies == 0, f"{name} contains duplicate policy_id observations"

print("\nPersisted row, policy and target counts passed.")

# 2. Policy overlap across persisted datasets

train_policies = persisted_datasets["train"].select("policy_id")

validation_policies = persisted_datasets["validation"].select("policy_id")

test_policies = persisted_datasets["test"].select("policy_id")

overlaps = {
    "Train vs Validation": train_policies.join(validation_policies, "policy_id", "inner")
    .limit(1)
    .count(),
    "Train vs Test": train_policies.join(test_policies, "policy_id", "inner").limit(1).count(),
    "Validation vs Test": validation_policies.join(test_policies, "policy_id", "inner")
    .limit(1)
    .count(),
}

for name, count in overlaps.items():
    print(f"{name} overlap: {count:,}")
    assert count == 0, f"Policy leakage detected: {name}"

print("\nPersisted policy isolation checks passed.")

# 3. Validate persisted tables against manifest

manifest_keys_df = manifest_df.select(
    "policy_id", "selected_effective_dttm", "policy_target", "dataset"
)

persisted_keys_df = (
    persisted_datasets["train"]
    .select(
        "policy_id",
        F.col("effective_dttm").alias("selected_effective_dttm"),
        F.col("target").alias("policy_target"),
    )
    .withColumn("dataset", F.lit("train"))
    .unionByName(
        persisted_datasets["validation"]
        .select(
            "policy_id",
            F.col("effective_dttm").alias("selected_effective_dttm"),
            F.col("target").alias("policy_target"),
        )
        .withColumn("dataset", F.lit("validation"))
    )
    .unionByName(
        persisted_datasets["test"]
        .select(
            "policy_id",
            F.col("effective_dttm").alias("selected_effective_dttm"),
            F.col("target").alias("policy_target"),
        )
        .withColumn("dataset", F.lit("test"))
    )
)

missing_from_persisted = manifest_keys_df.join(
    persisted_keys_df,
    ["policy_id", "selected_effective_dttm", "policy_target", "dataset"],
    "left_anti",
).count()

missing_from_manifest = persisted_keys_df.join(
    manifest_keys_df,
    ["policy_id", "selected_effective_dttm", "policy_target", "dataset"],
    "left_anti",
).count()

print(f"Manifest rows missing from persisted tables: {missing_from_persisted:,}")
print(f"Persisted rows missing from manifest: {missing_from_manifest:,}")

assert missing_from_persisted == 0, "Manifest contains observations missing from persisted datasets"

assert missing_from_manifest == 0, "Persisted datasets contain observations missing from manifest"

print("\nPersisted datasets exactly reconcile to the manifest.")

# 4. Target distribution by dataset and snapshot

snapshot_target_distribution_df = (
    persisted_keys_df.groupBy("dataset", "selected_effective_dttm", "policy_target")
    .agg(F.count("*").alias("policy_count"))
    .withColumn(
        "snapshot_total",
        F.sum("policy_count").over(Window.partitionBy("dataset", "selected_effective_dttm")),
    )
    .withColumn(
        "target_share_pct", F.round(F.col("policy_count") * 100 / F.col("snapshot_total"), 4)
    )
    .orderBy("dataset", "selected_effective_dttm", "policy_target")
)

display(snapshot_target_distribution_df)

# 5. Dataset split proportions

split_distribution_df = (
    persisted_keys_df.groupBy("dataset")
    .agg(F.count("*").alias("policy_count"))
    .withColumn(
        "split_pct",
        F.round(F.col("policy_count") * 100 / F.sum("policy_count").over(Window.partitionBy()), 4),
    )
    .orderBy("dataset")
)

display(split_distribution_df)

print("\nPost-write validation completed successfully.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Persisted snapshot distribution validation

# COMMAND ----------

persisted_datasets = {
    "train": spark.table(RFC_TRAIN_UNIQUE_POLICY_TABLE),
    "validation": spark.table(RFC_VALIDATION_UNIQUE_POLICY_TABLE),
    "test": spark.table(RFC_TEST_UNIQUE_POLICY_TABLE),
}

manifest_df = spark.table(RFC_UNIQUE_POLICY_MANIFEST_TABLE)

print("Persisted datasets and manifest reloaded successfully.")

# COMMAND ----------

# Original source monthly class distribution

source_monthly_df = (
    spark.table(RFC_SOURCE_TABLE)
    .select("effective_dttm", "target")
    .groupBy("effective_dttm", "target")
    .agg(F.count("*").alias("source_count"))
    .withColumn("source_class_total", F.sum("source_count").over(Window.partitionBy("target")))
    .withColumn("source_share_pct", F.col("source_count") * 100 / F.col("source_class_total"))
)

# Combine persisted Train / Validation / Test keys

persisted_monthly_df = (
    persisted_datasets["train"]
    .select("effective_dttm", "target")
    .unionByName(persisted_datasets["validation"].select("effective_dttm", "target"))
    .unionByName(persisted_datasets["test"].select("effective_dttm", "target"))
)

# Persisted monthly class distribution

persisted_monthly_df = (
    persisted_monthly_df.groupBy("effective_dttm", "target")
    .agg(F.count("*").alias("persisted_count"))
    .withColumn(
        "persisted_class_total", F.sum("persisted_count").over(Window.partitionBy("target"))
    )
    .withColumn(
        "persisted_share_pct", F.col("persisted_count") * 100 / F.col("persisted_class_total")
    )
)

# Compare persisted distribution with original source

snapshot_validation_df = (
    source_monthly_df.join(persisted_monthly_df, on=["effective_dttm", "target"], how="left")
    .withColumn("difference_pct_point", F.col("persisted_share_pct") - F.col("source_share_pct"))
    .withColumn("absolute_difference_pct_point", F.abs(F.col("difference_pct_point")))
    .select(
        "effective_dttm",
        "target",
        "source_count",
        "persisted_count",
        F.round("source_share_pct", 4).alias("source_share_pct"),
        F.round("persisted_share_pct", 4).alias("persisted_share_pct"),
        F.round("difference_pct_point", 4).alias("difference_pct_point"),
        F.round("absolute_difference_pct_point", 4).alias("absolute_difference_pct_point"),
    )
    .orderBy("target", "effective_dttm")
)

display(snapshot_validation_df)

# Acceptance threshold

monthly_tolerance = RFC_DATA_CONFIG["monthly_share_tolerance_pct_point"]

failed_snapshot_checks = snapshot_validation_df.filter(
    F.col("absolute_difference_pct_point") > F.lit(monthly_tolerance)
).count()

max_difference = snapshot_validation_df.agg(
    F.max("absolute_difference_pct_point").alias("max_difference")
).first()["max_difference"]

print(f"Maximum monthly class-share difference: " f"{max_difference:.4f} percentage points")

print(
    f"Snapshot/class strata exceeding "
    f"{monthly_tolerance:.1f} pp tolerance: "
    f"{failed_snapshot_checks}"
)

assert failed_snapshot_checks == 0, "Persisted monthly distribution exceeds " "the agreed tolerance"

print("\nPersisted snapshot distribution validation passed.")

# COMMAND ----------

display(
    snapshot_validation_df.select(
        "effective_dttm",
        "target",
        "source_count",
        "persisted_count",
        "source_share_pct",
        "persisted_share_pct",
        "difference_pct_point",
        "absolute_difference_pct_point",
    ).orderBy("target", "effective_dttm")
)
