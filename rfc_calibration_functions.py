# Databricks notebook source
"""RFC Stage 2 utilities for scoring Validation snapshots with frozen Stage 1."""

import json
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow.pyfunc import PyFuncModel
from mlflow.types.schema import DataType, Schema
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field
from pyspark.sql.types import DecimalType


class CalibrationConfig(BaseModel):
    """Immutable Round 4 lineage, source and preflight reconciliation controls."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True,
                              validate_default=True, allow_inf_nan=False)
    stage1_run_id: str = Field(default="ee3243e5d1ef42fe8e985945c85bc831", min_length=1)
    stage1_version: int = Field(default=1, gt=0)
    logged_model_uri: str = "models:/m-514e078f73ab4b67af9970bd863c8aa6"
    registered_name: str = Field(pattern=r"^[\w-]+\.[\w-]+\.hi_right_fit_cover_uncalibrated$")
    source_table: str = Field(pattern=r"^[\w-]+\.[\w-]+\.[\w-]+$")
    expected_features: int = Field(default=140, gt=0)
    expected_policies: int = Field(default=182888, gt=0)
    expected_rows: int = Field(default=1993534, gt=0)
    expected_positives: int = Field(default=63070, gt=0)
    negative_sampling_rate: float = Field(default=0.4, gt=0, le=1)
    batch_count: int = Field(default=20, gt=0)
    random_seed: int = 42

    @property
    def stage1_uri(self) -> str:
        """Return a version-specific UC URI independent of mutable model aliases."""
        return f"models:/{self.registered_name}/{self.stage1_version}"


def load_calibration_config(widgets: Any) -> CalibrationConfig:
    """Resolve RFC configuration using the existing BupaML repository layout.

    Args:
        widgets: Databricks widget interface containing optional job overrides.

    Returns:
        Validated settings with separate source and registry schemas.

    Raises:
        ValueError: If BupaML resolves a different identity or a setting is invalid.
    """
    from BupaML import BupaModel

    params = widgets.getAll()
    catalog = params.get("ml_catalog", "bdp4_prod_ml_build").strip()
    model = BupaModel(
        config_location=params.get("config_location", "../../config"),
        model_name="hi_right_fit_cover",
        catalog=catalog,
    )
    if model.model_name != "hi_right_fit_cover" or model.catalog != catalog:
        raise ValueError("BupaML model identity or catalog differs from the requested RFC model.")

    schema = params.get("ml_schema", "").strip() or model.data_schema
    default_source = f"{catalog}.{schema}.rfc_training_20261119034822_test_3_NS_v2"
    defaults = model.model_extra_args.get("calibrate", {})
    # Namespace Stage 2 overrides to avoid inheriting stale training widgets.
    values = {}
    for name, field in CalibrationConfig.model_fields.items():
        if name == "registered_name":
            continue
        default = default_source if name == "source_table" else field.default
        key = f"calibration_{name}"
        if key not in params:
            widgets.text(key, str(defaults.get(name, default)))
        values[name] = widgets.get(key).strip()
    return CalibrationConfig(registered_name=model.model_location + "_uncalibrated", **values)


def load_run_artifact(config: CalibrationConfig, relative_path: str) -> dict[str, Any]:
    """Read a JSON artifact from the pinned Stage 1 run.

    Args:
        config: Frozen run identity.
        relative_path: Path to the JSON file within the run's artifact directory.

    Returns:
        Parsed artifact containing the original training evidence.
    """
    return mlflow.artifacts.load_dict(f"runs:/{config.stage1_run_id}/{relative_path}")


def load_frozen_model(config: CalibrationConfig) -> tuple[PyFuncModel, Schema, str]:
    """Verify Round 4 lineage and recover the original policy manifest location.

    Args:
        config: Expected Stage 1 lineage and feature contract.

    Returns:
        Registered PyFunc, ordered input schema and manifest table name.

    Raises:
        KeyError: If a required training artifact field is missing.
        ValueError: If registration, probability settings or feature order differ.
    """
    summary = load_run_artifact(config, "summary/final_training_summary.json")
    contract = load_run_artifact(config, "model_contract/pre_test_freeze.json")
    tables = load_run_artifact(config, "lineage/source_tables.json")
    features = load_run_artifact(config, "feature_contract/selected_features.json")
    columns = features["selected_features"]

    if (
        summary["main_run_id"] != config.stage1_run_id
        or summary["registered_model_name"] != config.registered_name
        or str(summary["registered_model_version"]) != str(config.stage1_version)
        or summary["final_model_uri"] != config.logged_model_uri
    ):
        raise ValueError("Training summary does not match the pinned Round 4 model.")

    if (
        contract["selected_probability_method"] != "stage1"
        or contract["negative_sampling_rate"] != config.negative_sampling_rate
    ):
        raise ValueError("Unexpected Stage 1 probability method or sampling rate.")

    if not (
        len(columns) == len(set(columns)) == contract["raw_feature_count"] == config.expected_features
    ):
        raise ValueError(f"Expected {config.expected_features} distinct training features.")

    client = mlflow.tracking.MlflowClient()
    version = client.get_model_version(config.registered_name, str(config.stage1_version))
    if version.run_id != config.stage1_run_id:
        raise ValueError(f"Expected source run {config.stage1_run_id}, found {version.run_id}.")

    frozen_model = mlflow.pyfunc.load_model(config.stage1_uri)
    schema = frozen_model.metadata.get_input_schema()
    if schema is None or schema.input_names() != columns:
        raise ValueError("Registered input signature differs from the training feature order.")

    return frozen_model, schema, tables["manifest"]


def load_validation_snapshots(
    config: CalibrationConfig,
    session: SparkSession,
    manifest_name: str,
    source_name: str,
    columns: list[str],
) -> DataFrame:
    """Restrict historical observations to policies assigned to Validation.

    Args:
        config: Expected Validation policy count.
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
    if count != config.expected_policies:
        raise ValueError(f"Expected {config.expected_policies:,} Validation policies, found {count:,}.")

    source = session.table(source_name)
    fields = ["policy_id", "effective_dttm", "target", *columns]
    missing = sorted(set(fields) - set(source.columns))
    if missing:
        raise ValueError(f"Missing monthly source fields: {missing}")

    # Keep the snapshot-level outcome rather than substituting the policy-level target.
    return source.join(policies, "policy_id", "left_semi").select(*fields)


def validate_snapshot_population(config: CalibrationConfig, snapshots: DataFrame) -> DataFrame:
    """Check policy coverage, monthly uniqueness and observed binary outcomes.

    Args:
        config: Preflight population totals.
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

    if stats["policies"] != config.expected_policies:
        raise ValueError(f"Expected {config.expected_policies:,} policies, found {stats['policies']:,}.")
    if stats["rows"] != config.expected_rows:
        raise ValueError("Snapshot count differs from preflight. Check source history.")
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


def validate_predictions(config: CalibrationConfig, predictions: pd.DataFrame, expected_rows: int) -> None:
    """Verify the Stage 1 output contract and independently check prior correction.

    Args:
        config: Frozen negative retention rate.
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
    rate = config.negative_sampling_rate
    expected = rate * raw / (1.0 - raw + rate * raw)
    if not np.allclose(corrected, expected, rtol=1e-6, atol=1e-8):
        raise ValueError("Stage 1 probabilities disagree with the sampling correction.")
    if not np.allclose(final, corrected, rtol=1e-6, atol=1e-8):
        raise ValueError("The frozen model's final output differs from Stage 1.")


def score_validation_batches(
    config: CalibrationConfig,
    snapshots: DataFrame,
    frozen_model: PyFuncModel,
    schema: Schema,
) -> pd.DataFrame:
    """Score Validation in deterministic policy batches with bounded feature collection.

    Args:
        config: Batch count, sampling rate and seed.
        snapshots: Validated Spark population from load_validation_snapshots.
        frozen_model: Registered Stage 1 PyFunc verified against the training run.
        schema: Ordered signature of the frozen model.

    Returns:
        Policy keys, snapshot timestamps, observed targets and corrected probabilities.

    Raises:
        ValueError: If no rows are scored or a batch violates the model contract.
    """
    keys = ["policy_id", "effective_dttm", "target"]
    decimals = {
        field.name for field in snapshots.schema.fields
        if isinstance(field.dataType, DecimalType)
    }
    # Match the frozen signature without converting policy identifiers or labels.
    inputs = [
        F.col(spec.name).cast("double").alias(spec.name)
        if spec.name in decimals and spec.type == DataType.double
        else F.col(spec.name)
        for spec in schema.inputs
    ]
    # A policy's monthly history remains together regardless of Spark partition order.
    bucket = F.pmod(
        F.xxhash64("policy_id", F.lit(config.random_seed)), F.lit(config.batch_count)
    )
    projected = snapshots.select(*keys, *inputs, bucket.alias("_batch"))
    parts = []
    started = perf_counter()
    for number in range(config.batch_count):
        batch = projected.filter(F.col("_batch") == number).drop("_batch").toPandas()
        if batch.empty:
            continue
        model_input = prepare_model_input(batch, schema)
        predictions = frozen_model.predict(model_input)
        validate_predictions(config, predictions, len(batch))

        # Attach predictions by position. MLflow may return a new pandas index.
        result = batch[keys].copy()
        result["stage1_probability"] = predictions["stage1_probability"].to_numpy(
            dtype=np.float64, copy=True
        )
        parts.append(result)
        print(f"Validation {number + 1}/{config.batch_count} | {len(batch):,} rows")
        del batch, model_input, predictions

    if not parts:
        raise ValueError("No Validation snapshots were scored.")
    print(f"Scoring time: {(perf_counter() - started) / 60:.2f} minutes")
    return pd.concat(parts, ignore_index=True)


def reconcile_validation_scores(
    config: CalibrationConfig, scores: pd.DataFrame, monthly: pd.DataFrame
) -> pd.DataFrame:
    """Reconcile scored outcomes with Spark counts before choosing a calibrator.

    Args:
        config: Expected totals from the verified preflight run.
        scores: Four-column output of score_validation_batches.
        monthly: Spark monthly summary collected before scoring.

    Returns:
        Monthly counts, rates, mean Stage 1 probabilities and signed calibration gaps.

    Raises:
        ValueError: If keys, counts, probabilities or outcomes fail reconciliation.
    """
    if scores.isna().any().any() or not scores["target"].isin([0, 1]).all():
        raise ValueError("Missing score fields or non-binary labels.")
    if not scores["stage1_probability"].between(0, 1).all():
        raise ValueError("Invalid Stage 1 probabilities.")
    if (
        len(scores) != config.expected_rows
        or scores["policy_id"].nunique() != config.expected_policies
        or scores["target"].sum() != config.expected_positives
    ):
        raise ValueError("Scored Validation totals differ from preflight.")

    # Keep the Spark session's local calendar month for month-end timestamps.
    months = pd.to_datetime(scores["effective_dttm"]).dt.to_period("M")
    if pd.MultiIndex.from_arrays([scores["policy_id"], months]).has_duplicates:
        raise ValueError("Duplicate policy-month in collected predictions.")
    report = scores.groupby(months).agg(
        rows=("target", "size"),
        positives=("target", "sum"),
        observed_rate=("target", "mean"),
        mean_probability=("stage1_probability", "mean"),
    )
    report.index = report.index.astype(str)
    report.index.name = "month"
    expected = monthly.set_index("month").sort_index()
    if not report.index.equals(expected.index) or not np.array_equal(
        report[["rows", "positives"]].to_numpy(), expected[["rows", "positives"]].to_numpy()
    ):
        raise ValueError("Monthly totals differ from the Spark source.")
    report["calibration_gap"] = report["mean_probability"] - report["observed_rate"]
    return report.reset_index()
