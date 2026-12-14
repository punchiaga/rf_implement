# Databricks notebook source
"""Support monthly RFC Validation scoring and calibration assessment.

Sections 1–5 verify Stage 1 lineage and population integrity. Section 6
fits temporary calibration models on policy-disjoint folds. Section 7
persists aggregate comparisons. Loading this notebook defines helpers
without starting an MLflow run or reading policy data.
"""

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
    """Keep the scoring population and frozen model consistent across all cells.

    Attributes:
        stage1_run_id: Training run containing split and feature evidence.
        stage1_version: Fixed Unity Catalog version used for inference.
        logged_model_uri: Training artifact expected in the run summary.
        registered_name: Qualified name of the uncalibrated RFC model.
        source_table: Monthly snapshot table before manifest filtering.
        expected_features: Number of ordered inputs in the frozen signature.
        expected_policies: Distinct policies assigned to Validation.
        expected_rows: Number of eligible policy-month observations.
        expected_positives: Snapshot outcomes observed during preflight.
        negative_sampling_rate: Fraction of negatives retained during training.
        batch_count: Number of policy groups collected separately on the driver.
        random_seed: Seed for repeatable policy-to-batch assignment.
    """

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
        """Identify the exact Stage 1 version for scoring and audit.

        Returns:
            Unity Catalog model URI pinned to the configured version.
        """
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

    # Resolve the catalog first because it determines the UC model location.
    params = widgets.getAll()
    catalog = params.get("ml_catalog", "bdp4_prod_ml_build").strip()
    model = BupaModel(
        config_location=params.get("config_location", "../../config"),
        model_name="hi_right_fit_cover",
        catalog=catalog,
    )
    if model.model_name != "hi_right_fit_cover" or model.catalog != catalog:
        raise ValueError("BupaML model identity or catalog differs from the requested RFC model.")

    # Input tables may live outside the model registration schema.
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
    # Use the same run for selection evidence, split membership and feature order.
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

    # A second sampling correction would bias the resulting monthly estimates.
    if (
        contract["selected_probability_method"] != "stage1"
        or contract["negative_sampling_rate"] != config.negative_sampling_rate
    ):
        raise ValueError("Unexpected Stage 1 probability method or sampling rate.")

    if not (
        len(columns) == len(set(columns)) == contract["raw_feature_count"] == config.expected_features
    ):
        raise ValueError(f"Expected {config.expected_features} distinct training features.")

    # Cross-check registry lineage independently of the saved run summary.
    client = mlflow.tracking.MlflowClient()
    version = client.get_model_version(config.registered_name, str(config.stage1_version))
    if version.run_id != config.stage1_run_id:
        raise ValueError(f"Expected source run {config.stage1_run_id}, found {version.run_id}.")

    # Require exact column order because scoring uses the training signature.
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

    # Count policies before joining to detect unexpected changes in eligibility.
    policies = manifest.filter("dataset = 'validation'").select("policy_id")
    count = policies.count()
    if count != config.expected_policies:
        raise ValueError(f"Expected {config.expected_policies:,} Validation policies, found {count:,}.")

    source = session.table(source_name)
    # Preserve the observation key and target separately from model inputs.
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
    # Two observations in the same policy-month would overweight that policy.
    month = F.date_format("effective_dttm", "yyyy-MM")
    invalid = F.col("target").isNull() | ~F.col("target").isin(0, 1) | month.isNull()
    # Collect aggregate evidence without moving all feature rows to the driver.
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

    # Reorder a copy so preparation cannot change the source used for checks.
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

    # Reject missing values and out-of-range probabilities before comparison.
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
    # Keep only the four assessment columns after each feature batch is scored.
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
    # Compute the observed denominator independently for each calendar month.
    report = scores.groupby(months).agg(
        rows=("target", "size"),
        positives=("target", "sum"),
        observed_rate=("target", "mean"),
        mean_probability=("stage1_probability", "mean"),
    )
    report.index = report.index.astype(str)
    report.index.name = "month"
    # Match both event and row counts to catch lost or duplicated batches.
    expected = monthly.set_index("month").sort_index()
    if not report.index.equals(expected.index) or not np.array_equal(
        report[["rows", "positives"]].to_numpy(), expected[["rows", "positives"]].to_numpy()
    ):
        raise ValueError("Monthly totals differ from the Spark source.")
    report["calibration_gap"] = report["mean_probability"] - report["observed_rate"]
    return report.reset_index()


def compare_snapshot_basis(
    scores: pd.DataFrame, manifest: DataFrame
) -> pd.DataFrame:
    """Compare the original selected Validation rows with the monthly population.

    Args:
        scores: Reconciled monthly Validation scores.
        manifest: Stage 1 assignment table with selected timestamps and targets.

    Returns:
        Aggregate rates for both populations, without policy identifiers.

    Raises:
        ValueError: If selected timestamps or targets differ from Stage 1.
    """
    # Use the training manifest to reconstruct the one-row-per-policy benchmark.
    chosen = (
        manifest.filter("dataset = 'validation'")
        .select("policy_id", "selected_effective_dttm", "policy_target")
        .toPandas()
        .rename(columns={"selected_effective_dttm": "effective_dttm"})
    )
    if chosen["policy_id"].duplicated().any() or len(chosen) != scores.policy_id.nunique():
        raise ValueError("Validation policy assignments changed since scoring.")
    # A left join keeps unmatched manifest rows visible to the integrity check.
    selected = chosen.merge(
        scores, on=["policy_id", "effective_dttm"], how="left", validate="one_to_one"
    )
    if selected.target.isna().any() or not selected.target.eq(selected.policy_target).all():
        raise ValueError("Check selected snapshot dates and labels before calibration.")

    # Contrast equal policy weighting with equal policy-month weighting.
    records = []
    for name, frame in [("Stage 1 selected", selected), ("All monthly", scores)]:
        records.append(dict(population=name, rows=len(frame), observed=frame.target.mean(),
                            predicted=frame.stage1_probability.mean()))
    return pd.DataFrame(records)


def compare_calibrators(
    scores: pd.DataFrame, folds: int = 5
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assess candidate mappings on held-out Validation policies.

    Args:
        scores: Monthly Validation outcomes and sampling-corrected probabilities.
        folds: Number of policy-disjoint partitions.

    Returns:
        Row-aligned predictions, pooled metric ranking and per-fold evidence.

    Raises:
        ValueError: If labels, probability bounds or fold coverage are invalid.
    """
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss
    from sklearn.model_selection import GroupKFold

    if not scores.target.isin([0, 1]).all() or scores.policy_id.isna().any():
        raise ValueError("Missing policy identifiers or invalid outcomes.")
    y = scores.target.to_numpy(dtype=np.int8)
    p = scores.stage1_probability.to_numpy(dtype=float)
    groups = scores.policy_id.to_numpy()
    if not scores.stage1_probability.between(0, 1).all() or not np.isfinite(p).all():
        raise ValueError("Invalid Stage 1 probabilities.")
    # Missing sentinels expose any snapshot skipped during assessment.
    output = {"stage1": p, "platt": np.full(len(p), np.nan),
              "isotonic": np.full(len(p), np.nan)}
    fold_id = np.zeros(len(y), dtype=int)
    # Split on policy ID to keep related monthly outcomes in one fold.
    partitions = GroupKFold(n_splits=folds).split(p, y, groups)
    for number, (fit, assess) in enumerate(partitions, 1):
        if fold_id[assess].any() or np.unique(y[fit]).size != 2:
            raise ValueError(f"Invalid assessment coverage or training classes in fold {number}.")
        # Preserve z1.1's logistic mapping on corrected probabilities.
        logistic = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42)
        logistic.fit(p[fit, None], y[fit])
        output["platt"][assess] = logistic.predict_proba(p[assess, None])[:, 1]
        # Clip scores beyond the fitting range to the nearest fitted probability.
        isotonic = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        isotonic.fit(p[fit], y[fit])
        output["isotonic"][assess] = isotonic.predict(p[assess])
        fold_id[assess] = number
        print(f"Fold {number}/{folds} | {len(assess):,} held-out snapshots")

    # Check coverage and isolation independently of the splitting algorithm.
    if (fold_id == 0).any() or pd.Series(fold_id).groupby(groups).nunique().max() != 1:
        raise ValueError("Incomplete coverage or policy overlap between assessment folds.")
    records = []
    for method, values in output.items():
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"Invalid predictions for {method}.")
        for number in range(folds + 1):
            # Fold zero represents pooled predictions, weighted by snapshot count.
            mask = fold_id > 0 if number == 0 else fold_id == number
            actual, prob = y[mask], values[mask]
            records.append(dict(
                method=method, fold=number, rows=len(actual),
                brier=brier_score_loss(actual, prob),
                log_loss=log_loss(actual, np.clip(prob, 1e-15, 1-1e-15), labels=[0, 1]),
                observed_rate=actual.mean(), mean_probability=prob.mean(),
                calibration_gap=prob.mean() - actual.mean(),
            ))
    metrics = pd.DataFrame(records)
    # Order candidates by probability error first and log loss second.
    ranking = metrics[metrics.fold == 0].drop(columns="fold").sort_values(["brier", "log_loss"])
    return pd.DataFrame(output, index=scores.index), ranking, metrics[metrics.fold > 0]


def log_validation_comparison(
    config: CalibrationConfig, scores: pd.DataFrame, predictions: pd.DataFrame,
    ranking: pd.DataFrame, fold_metrics: pd.DataFrame, basis: pd.DataFrame
) -> str:
    """Log aggregate Validation evidence in the frozen model's experiment.

    Args:
        config: Verified Round 4 configuration.
        scores: Monthly Validation data retained in memory.
        predictions: Row-aligned grouped out-of-fold results.
        ranking: Pooled metrics for all candidates.
        fold_metrics: Method-level evidence for each held-out fold.
        basis: Selected versus monthly snapshot event rates.

    Returns:
        Stage 2 comparison run ID for subsequent lineage.

    Raises:
        RuntimeError: If another run is active.
        ValueError: If prediction indices do not match the Validation frame.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from pathlib import Path
    from tempfile import TemporaryDirectory

    if mlflow.active_run() is not None:
        raise RuntimeError("An MLflow run is active. Inspect it before logging this comparison.")
    if not predictions.index.equals(scores.index):
        raise ValueError("Validation and prediction indices differ.")
    # Compute monthly rates on a common set of held-out observations.
    dates = pd.to_datetime(scores.effective_dttm).dt.to_period("M").astype(str)
    monthly = predictions.assign(observed=scores.target).groupby(dates).mean()
    monthly.index.name = "month"
    # Link this comparison to the original experiment without modifying Stage 1.
    experiment_id = mlflow.get_run(config.stage1_run_id).info.experiment_id
    with mlflow.start_run(experiment_id=experiment_id, run_name="rfc_stage2_validation_oof") as run:
        mlflow.set_tags({"stage1_run_id": config.stage1_run_id,
                         "stage1_uri": config.stage1_uri, "population": "validation"})
        mlflow.log_dict(config.model_dump(), "configuration/calibration.json")
        mlflow.log_dict({"run_id": config.stage1_run_id, "model": config.stage1_uri},
                        "lineage/stage1.json")
        # Use distinct metric names so MLflow can compare methods side by side.
        for row in ranking.itertuples():
            mlflow.log_metrics({f"{row.method}_{k}": float(getattr(row, k))
                                for k in ("brier", "log_loss", "calibration_gap")})
        # Only aggregates leave the notebook session.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, frame in [("candidate_metrics", ranking), ("fold_metrics", fold_metrics),
                                ("population_comparison", basis), ("monthly", monthly.reset_index())]:
                path = root / f"{name}.csv"
                frame.to_csv(path, index=False)
                mlflow.log_artifact(str(path), artifact_path="calibration")
            # Plot monthly observed and estimated review rates on the same percentage axis.
            fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
            try:
                for field, label, color, marker in [
                    ("stage1", "Stage 1", "#B45309", "s"),
                    ("platt", "Platt", "#2563EB", "^"),
                    ("isotonic", "Isotonic", "#008575", "x"),
                    ("observed", "Observed", "#172337", "o"),
                ]:
                    ax.plot(monthly.index, monthly[field], label=label, color=color, marker=marker)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
                ax.set_ylim(bottom=0)
                ax.set_title("Cover review probability by month | Validation, held-out policies")
                ax.tick_params(axis="x", rotation=35)
                ax.grid(axis="y", alpha=0.2)
                ax.legend(ncol=4)
                # Keep a high-resolution slide image and a scalable PDF for publication.
                for ext in ("png", "pdf"):
                    path = root / f"monthly_validation.{ext}"
                    fig.savefig(path, dpi=300)
                    mlflow.log_artifact(str(path), artifact_path="executive_summary")
            finally:
                plt.close(fig)
        return run.info.run_id


# COMMAND ----------
# DBTITLE 1,8. Validation reliability and targeting diagnostics
"""Measure calibration and ranking on existing held-out Validation predictions.

Inputs:
    Section 6 predictions and the corresponding policy-month outcomes.
Outputs:
    Aggregate reliability, common risk bands, ranking, lift and tie diagnostics.
Checks:
    Preserve tied scores and verify the source run before adding any artifacts.
"""


def _ranked_totals(
    y: np.ndarray, probability: np.ndarray, fraction: np.ndarray
) -> pd.DataFrame:
    """Estimate outcomes captured at fixed targeting capacities without ordering ties.

    Args:
        y: Observed binary outcomes.
        probability: Finite scores aligned with the outcomes.
        fraction: Fractions of the population targeted, between zero and one.

    Returns:
        Cumulative expected events and probability mass, plus cutoff tie sizes.
        Fractional events represent random selection within the boundary tie.
    """
    # Sorting by score alone avoids using the outcome as a secondary ordering key.
    order = np.argsort(-probability, kind="stable")
    p = probability[order]
    cumulative = np.r_[0, np.cumsum(y[order], dtype=np.int64)]
    capacity = np.rint(fraction * len(y)).astype(int)
    threshold = p[np.maximum(capacity - 1, 0)]
    descending = -p
    left = np.searchsorted(descending, -threshold, side="left")
    right = np.searchsorted(descending, -threshold, side="right")

    # Allocate the available slots proportionally across equally scored snapshots.
    slots = capacity - left
    events = cumulative[left] + slots / (right - left) * (cumulative[right] - cumulative[left])
    return pd.DataFrame({
        "rows": capacity,
        "events": events,
        "mass": np.r_[0.0, np.cumsum(p, dtype=np.float64)][capacity],
        "threshold": threshold,
        "cutoff_group": right - left,
        "slots_in_group": slots,
        "split_tie": slots < right - left,
    })


def validation_diagnostics(
    scores: pd.DataFrame, predictions: pd.DataFrame, config: CalibrationConfig
) -> dict[str, pd.DataFrame]:
    """Compare probability accuracy and targeting on pooled Validation snapshots.

    Args:
        scores: Reconciled monthly scores in their original Section 6 order.
        predictions: Stage 1 and policy-grouped out-of-fold candidate predictions.
        config: Expected Validation population and outcome totals.

    Returns:
        Four aggregate tables. Decile 1 represents the highest predicted risk.
        Reliability uses each method's own ranking. Common bands use Stage 1.

    Raises:
        ValueError: If rows, labels, baseline scores or probability limits disagree.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    # Detect stale or reordered notebook objects before estimating targeting value.
    methods = ["stage1", "platt", "isotonic"]
    if (
        not scores.index.is_unique or not scores.index.equals(predictions.index)
        or len(scores) != config.expected_rows or len(scores) < 100
        or not set(methods).issubset(predictions.columns)
        or not np.array_equal(scores.stage1_probability, predictions.stage1)
        or not scores.target.isin([0, 1]).all()
        or scores.target.sum() != config.expected_positives
        or scores.target.nunique() != 2
    ):
        raise ValueError("Check Section 6 row order, Stage 1 scores and outcome totals.")
    y = scores.target.to_numpy(dtype=np.int8)
    ranking, reliability, targeting = [], [], []
    edges = np.linspace(0, 1, 11)
    for method in methods:
        p = predictions[method].to_numpy(dtype=float)
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError(f"Invalid probabilities for {method}.")

        # Average precision matches the Stage 1 definition of PR-AUC.
        counts = np.unique(p, return_counts=True)[1]
        ranking.append(dict(
            method=method, roc_auc=roc_auc_score(y, p),
            average_precision=average_precision_score(y, p),
            distinct_scores=len(counts), tied_row_share=counts[counts > 1].sum() / len(p),
        ))

        # Pool equal-score boundary groups proportionally in adjacent deciles.
        totals = _ranked_totals(y, p, edges)
        bands = totals[["rows", "events", "mass"]].diff().iloc[1:].copy()
        bands["method"] = method
        bands["decile"] = np.arange(1, 11)
        bands["observed"] = bands.events / bands.rows
        bands["predicted"] = bands.mass / bands.rows
        bands["gap_pp"] = 100 * (bands.predicted - bands.observed)
        reliability.append(bands.drop(columns="mass"))

        # Lift compares captured prevalence with the observed monthly population rate.
        top = _ranked_totals(y, p, np.array([0.01, 0.05, 0.10, 0.20]))
        top["method"] = method
        top["top_pct"] = [1, 5, 10, 20]
        top["capture"] = top.events / y.sum()
        top["lift"] = (top.events / top.rows) / y.mean()
        targeting.append(top.drop(columns="mass"))

    # Keep baseline ties together for a like-for-like view of customer groups.
    # Midranks can produce uneven bands, so report actual counts.
    rank = predictions.stage1.rank(method="average", ascending=False)
    band = np.floor((rank - 1) * 10 / len(y)).astype(int) + 1
    common = predictions[methods].assign(observed=y).groupby(band).mean()
    common.index.name = "stage1_decile"
    common["rows"] = band.value_counts().reindex(common.index)
    for method in methods:
        common[method + "_gap_pp"] = 100 * (common[method] - common.observed)
    return {
        "ranking": pd.DataFrame(ranking),
        "reliability": pd.concat(reliability, ignore_index=True),
        "targeting": pd.concat(targeting, ignore_index=True),
        "common_bands": common.reset_index(),
    }


def log_validation_diagnostics(
    config: CalibrationConfig, run_id: str, reports: dict[str, pd.DataFrame]
) -> None:
    """Append aggregate evidence to the verified Section 7 run without reopening it.

    Args:
        config: Frozen Stage 1 lineage for this comparison.
        run_id: Existing comparison_run_id returned in Section 7.
        reports: Aggregate tables returned by validation_diagnostics.

    Raises:
        ValueError: If the run lineage or stored Section 7 metrics disagree.
    """
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    # A stale notebook variable must never redirect evidence to a different model.
    client = mlflow.tracking.MlflowClient()
    run = client.get_run(run_id)
    tags = run.data.tags
    if (tags.get("stage1_run_id") != config.stage1_run_id
            or tags.get("stage1_uri") != config.stage1_uri
            or tags.get("population") != "validation" or run.info.status != "FINISHED"):
        raise ValueError("Expected the completed Section 7 Validation comparison run.")
    for method in ("stage1", "platt", "isotonic"):
        if method + "_brier" not in run.data.metrics:
            raise ValueError(f"Missing Section 7 metric for {method}.")

    # Explicitly project aggregate evidence. No policy-level rows are logged.
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for name in ("ranking", "reliability", "targeting", "common_bands"):
            path = root / f"{name}.csv"
            reports[name].to_csv(path, index=False)
            client.log_artifact(run_id, str(path), artifact_path="calibration/diagnostics")

        # Separate scales make small residual calibration errors visible.
        colors = {"stage1": "#B45309", "platt": "#2457AB", "isotonic": "#007768"}
        labels = {"stage1": "Stage 1", "platt": "Platt", "isotonic": "Isotonic"}
        for chart in ("reliability", "common_risk_gaps", "targeting_lift"):
            fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), constrained_layout=True)
            try:
                for ax, method in zip(axes, colors):
                    color = colors[method]
                    ax.set_title(labels[method], color=color, weight="bold")
                    ax.grid(axis="y", alpha=0.2)
                    if chart == "reliability":
                        table = reports["reliability"]
                        data = table[table.method == method]
                        limit = 1.08 * max(data.predicted.max(), data.observed.max(), 0.01)
                        ax.plot([0, limit], [0, limit], "--", color="#777777")
                        ax.plot(data.predicted, data.observed, "o-", color=color)
                        ax.set(xlim=(0, limit), ylim=(0, limit),
                               xlabel="Predicted risk", ylabel="Observed review rate")
                        ax.xaxis.set_major_formatter(PercentFormatter(1))
                        ax.yaxis.set_major_formatter(PercentFormatter(1))
                    elif chart == "common_risk_gaps":
                        data = reports["common_bands"]
                        ax.bar(data.stage1_decile, data[method + "_gap_pp"], color=color)
                        ax.axhline(0, color="#333333", lw=0.9)
                        ax.set(xlabel="Stage 1 decile (1 = highest risk)",
                               ylabel="Predicted minus observed (pp)", xticks=range(1, 11))
                    else:
                        table = reports["targeting"]
                        data = table[table.method == method]
                        ax.bar(data.top_pct.astype(str), data.lift, color=color)
                        ax.axhline(1, color="#777777", ls="--")
                        ax.set(xlabel="Top share targeted (%)", ylabel="Lift vs population",
                               ylim=(0, max(1.1, table.lift.max() * 1.1)))
                title = {"reliability": "Predicted and observed risk by decile",
                         "common_risk_gaps": "Calibration gaps in the same policy groups",
                         "targeting_lift": "Targeting lift with proportional cutoff ties"}[chart]
                scale = "" if chart == "targeting_lift" else " | Panel scales vary"
                fig.suptitle(f"{title} | Monthly Validation{scale}")
                for ext in ("png", "pdf"):
                    path = root / f"{chart}.{ext}"
                    fig.savefig(path, dpi=300)
                    client.log_artifact(run_id, str(path), artifact_path="executive_summary")
            finally:
                plt.close(fig)
