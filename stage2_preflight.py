# Databricks notebook source
# MAGIC %md
# MAGIC # RFC Stage 2 | Calibration preflight
# MAGIC Run the cells in order using the Round 4 Stage 1 environment.
# MAGIC This notebook reads the frozen model and checks monthly Validation snapshots.
# MAGIC It never fits a model, scores Test policies, writes tables or registers a version.
# MAGIC
# MAGIC A pass confirms technical compatibility. Confirm the source history and
# MAGIC the availability of complete 90-day outcomes before fitting a calibrator.

# COMMAND ----------
# DBTITLE 1,1. Pin the Round 4 reference and candidate snapshot source
import json
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow.pyfunc import PyFuncModel
from mlflow.types.schema import DataType, Schema
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

mlflow.set_registry_uri("databricks-uc")

# Pin the registered version so an alias change cannot silently change the input model.
RUN_ID = "ee3243e5d1ef42fe8e985945c85bc831"
MODEL_NAME = (
    "bdp4_prod_ml_build.hi_customer_right_fit_cover_data."
    "hi_right_fit_cover_uncalibrated"
)
MODEL_VERSION = "1"
MODEL_URI = f"models:/{MODEL_NAME}/{MODEL_VERSION}"
LOGGED_MODEL_URI = "models:/m-514e078f73ab4b67af9970bd863c8aa6"

# The historical source contains multiple populations. The manifest determines eligibility.
SOURCE_TABLE = (
    "bdp4_prod_ml_build.hi_customer_right_fit_cover_data."
    "rfc_training_20261119034822_test_3_NS_v2"
)
EXPECTED_POLICIES = 182_888
EXPECTED_FEATURES = 140
NEGATIVE_SAMPLING_RATE = 0.40
SAMPLE_SIZE = 1_000

# COMMAND ----------
# MAGIC %md
# MAGIC ## 2. Verify the frozen Stage 1 model
# MAGIC Check the training summary, pre-Test contract and Unity Catalog lineage before
# MAGIC loading snapshots. The ordered feature names must match the registered signature.

# COMMAND ----------
def load_run_artifact(relative_path: str) -> dict[str, Any]:
    """Read a JSON artifact from the pinned Stage 1 run.

    Args:
        relative_path: Path to the JSON file within the run's artifact directory.

    Returns:
        Parsed artifact containing the original training evidence.
    """
    return mlflow.artifacts.load_dict(f"runs:/{RUN_ID}/{relative_path}")


def load_frozen_model() -> tuple[PyFuncModel, Schema, str]:
    """Verify Round 4 lineage and recover the original policy manifest location.

    Returns:
        Registered PyFunc, ordered input schema and manifest table name.

    Raises:
        KeyError: If a required training artifact field is missing.
        ValueError: If registration, probability settings or feature order differ.
    """
    summary = load_run_artifact("summary/final_training_summary.json")
    contract = load_run_artifact("model_contract/pre_test_freeze.json")
    tables = load_run_artifact("lineage/source_tables.json")
    features = load_run_artifact("feature_contract/selected_features.json")
    columns = features["selected_features"]

    if (
        summary["main_run_id"] != RUN_ID
        or summary["registered_model_name"] != MODEL_NAME
        or str(summary["registered_model_version"]) != MODEL_VERSION
        or summary["final_model_uri"] != LOGGED_MODEL_URI
    ):
        raise ValueError("Training summary does not match the pinned Round 4 model.")

    if (
        contract["selected_probability_method"] != "stage1"
        or contract["negative_sampling_rate"] != NEGATIVE_SAMPLING_RATE
    ):
        raise ValueError("Unexpected Stage 1 probability method or sampling rate.")

    if not (
        len(columns) == len(set(columns)) == contract["raw_feature_count"] == EXPECTED_FEATURES
    ):
        raise ValueError(f"Expected {EXPECTED_FEATURES} distinct training features.")

    client = mlflow.tracking.MlflowClient()
    version = client.get_model_version(MODEL_NAME, MODEL_VERSION)
    if version.run_id != RUN_ID:
        raise ValueError(f"Expected source run {RUN_ID}, found {version.run_id}.")

    frozen_model = mlflow.pyfunc.load_model(MODEL_URI)
    schema = frozen_model.metadata.get_input_schema()
    if schema is None or schema.input_names() != columns:
        raise ValueError("Registered input signature differs from the training feature order.")

    return frozen_model, schema, tables["manifest"]


stage1, feature_schema, manifest_table = load_frozen_model()
print("PASS | Frozen Stage 1 model", MODEL_URI)
print("Training run", RUN_ID)
print("Manifest", manifest_table)
print("Monthly source", SOURCE_TABLE)

# COMMAND ----------
# MAGIC %md
# MAGIC ## 3. Recover monthly Validation snapshots
# MAGIC Each policy must have exactly one manifest assignment. A policy may appear in
# MAGIC multiple months, with at most one record in any given month.

# COMMAND ----------
def load_validation_snapshots(
    session: SparkSession,
    manifest_name: str,
    source_name: str,
    columns: list[str],
) -> DataFrame:
    """Restrict historical observations to policies assigned to Validation.

    Args:
        session: Active Databricks Spark session.
        manifest_name: Policy assignment table recorded by Stage 1.
        source_name: Historical monthly snapshot table.
        columns: Ordered input names from the frozen model signature.

    Returns:
        Spark DataFrame containing snapshot keys, labels and model inputs.

    Raises:
        ValueError: If assignments, policy counts or source fields are invalid.
    """
    manifest = session.table(manifest_name).select("policy_id", "dataset")
    invalid = (
        F.col("policy_id").isNull()
        | F.col("dataset").isNull()
        | ~F.col("dataset").isin("train", "validation", "test")
    )
    if manifest.filter(invalid).take(1):
        raise ValueError("Manifest contains missing keys or invalid split assignments.")

    # Reject repeated assignments before filtering to detect cross-split leakage.
    if manifest.groupBy("policy_id").count().filter("count > 1").take(1):
        raise ValueError("A policy has multiple manifest assignments.")

    policies = manifest.filter("dataset = 'validation'").select("policy_id")
    count = policies.count()
    if count != EXPECTED_POLICIES:
        raise ValueError(f"Expected {EXPECTED_POLICIES:,} Validation policies, found {count:,}.")

    source = session.table(source_name)
    fields = ["policy_id", "effective_dttm", "target", *columns]
    missing = sorted(set(fields) - set(source.columns))
    if missing:
        raise ValueError(f"Missing monthly source fields: {missing}")

    # Keep the snapshot-level outcome rather than substituting the policy-level target.
    return source.join(policies, "policy_id", "left_semi").select(*fields)


def validate_snapshot_population(snapshots: DataFrame) -> DataFrame:
    """Check policy coverage, monthly uniqueness and observed binary outcomes.

    Args:
        snapshots: Historical rows restricted to Validation policies.

    Returns:
        Monthly counts and positive rates ordered by snapshot month.

    Raises:
        ValueError: If coverage is incomplete, keys repeat or labels are invalid.
    """
    month = F.date_format("effective_dttm", "yyyy-MM")
    invalid = F.col("target").isNull() | ~F.col("target").isin(0, 1) | month.isNull()
    stats = snapshots.agg(
        F.count("*").alias("rows"),
        F.countDistinct("policy_id").alias("policies"),
        F.countDistinct("policy_id", month).alias("policy_months"),
        F.sum(invalid.cast("long")).alias("invalid"),
        F.avg("target").alias("rate"),
        F.min("effective_dttm").alias("first"),
        F.max("effective_dttm").alias("last"),
    ).first().asDict()
    print(json.dumps(stats, default=str, indent=2))

    if stats["policies"] != EXPECTED_POLICIES:
        raise ValueError(f"Expected {EXPECTED_POLICIES:,} policies, found {stats['policies']:,}.")
    if stats["invalid"]:
        raise ValueError(f"Found {stats['invalid']:,} invalid labels or snapshot dates.")
    if stats["rows"] != stats["policy_months"]:
        raise ValueError("Duplicate policy-month observations would overweight some policies.")
    if not 0 < stats["rate"] < 1:
        raise ValueError("Calibration requires both positive and negative outcomes.")

    return (
        snapshots.groupBy(month.alias("month"))
        .agg(
            F.count("*").alias("rows"),
            F.sum("target").alias("positives"),
            F.avg("target").alias("observed_rate"),
        )
        .orderBy("month")
    )


validation = load_validation_snapshots(
    spark, manifest_table, SOURCE_TABLE, feature_schema.input_names()
)
monthly = validate_snapshot_population(validation)
monthly.show(100, truncate=False)
print("PASS | Validation coverage and policy-month integrity")

# COMMAND ----------
# MAGIC %md
# MAGIC ## 4. Check the prediction interface
# MAGIC Only the sample features are collected to the driver. This checks input conversion
# MAGIC and the Stage 1 correction. It does not estimate calibration performance.

# COMMAND ----------
def prepare_model_input(feature_df: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    """Align historical snapshot features with the frozen PyFunc signature.

    Args:
        feature_df: Raw historical features for the sampled Validation rows.
        schema: Ordered MLflow input schema from the registered model.

    Returns:
        A copy in model input order with double fields converted to float64.

    Raises:
        ValueError: If a required field is absent or a numeric value cannot be parsed.
    """
    columns = schema.input_names()
    missing = sorted(set(columns) - set(feature_df.columns))
    if missing:
        raise ValueError(f"Missing prediction inputs: {missing}")

    model_input = feature_df.loc[:, columns].copy()
    for spec in schema.inputs:
        if spec.type != DataType.double:
            continue

        values = model_input[spec.name]
        # Only translate Y/N in numeric fields. Preserve categorical labels as trained.
        if pd.api.types.is_object_dtype(values) or pd.api.types.is_string_dtype(values):
            values = values.replace(
                {r"^\s*[Yy]\s*$": "1", r"^\s*[Nn]\s*$": "0"}, regex=True
            )

        try:
            model_input[spec.name] = pd.to_numeric(values, errors="raise").astype("float64")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric input for feature {spec.name!r}.") from exc

    return model_input


def validate_predictions(predictions: pd.DataFrame, expected_rows: int) -> None:
    """Verify the Stage 1 output contract and independently check prior correction.

    Args:
        predictions: Output returned by the frozen Stage 1 PyFunc.
        expected_rows: Number of sampled inputs submitted for inference.

    Raises:
        ValueError: If output shape, bounds or probability relationships are invalid.
    """
    fields = ["raw_probability", "stage1_probability", "probability"]
    if not isinstance(predictions, pd.DataFrame) or not set(fields).issubset(predictions):
        raise ValueError(f"Expected a prediction DataFrame containing {fields}.")
    if expected_rows <= 0 or len(predictions) != expected_rows:
        raise ValueError(f"Expected {expected_rows} nonempty predictions, got {len(predictions)}.")

    values = predictions[fields].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Predictions must be finite probabilities in [0, 1].")

    # Recompute for verification only. The calibrator consumes the corrected output directly.
    raw, corrected, final = values.T
    rate = NEGATIVE_SAMPLING_RATE
    expected = rate * raw / (1.0 - raw + rate * raw)
    if not np.allclose(corrected, expected, rtol=1e-6, atol=1e-8):
        raise ValueError("Stage 1 probabilities disagree with the sampling correction.")
    if not np.allclose(final, corrected, rtol=1e-6, atol=1e-8):
        raise ValueError("The frozen model's final output differs from Stage 1.")


sample = validation.select(*feature_schema.input_names()).limit(SAMPLE_SIZE).toPandas()
model_input = prepare_model_input(sample, feature_schema)
predictions = stage1.predict(model_input)
validate_predictions(predictions, len(model_input))
print(f"PASS | {len(predictions):,} Validation predictions verified")
print("Stage 2 input column: stage1_probability")
