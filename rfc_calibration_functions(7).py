"""RFC Stage 2 calibration, independent assessment and Unity Catalog registration.

The module defines reusable helpers only. The calling Databricks notebook selects
the operation and supplies the Spark session and job parameters explicitly.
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

# The label horizon and ingestion delay serve different business purposes.
OUTCOME_WINDOW_DAYS = 90
DATA_AVAILABILITY_LAG_DAYS = 3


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
        start_month: First month for forward assessment.
        outcomes_complete_through: Inclusive cutoff for observed review events.
        data_available_on: Date when the completed outcome feed became available.
        folds: Number of policy-disjoint validation groups.
        probe_rows: Maximum Validation rows for scoring parity checks.
        random_seed: Seed for repeatable policy-to-batch assignment.
    """

    model_config = ConfigDict(
        frozen=True, extra="forbid", str_strip_whitespace=True, validate_default=True, allow_inf_nan=False
    )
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
    start_month: str = Field(default="2025-07", pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    outcomes_complete_through: str = "2026-03-31"
    data_available_on: str = "2026-04-03"
    folds: int = Field(default=5, ge=2)
    probe_rows: int = Field(default=128, ge=1, le=1000)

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
        config_location=params.get("config_location") or "../../config",
        model_name="hi_right_fit_cover",
        catalog=catalog,
    )
    if model.model_name != "hi_right_fit_cover" or model.catalog != catalog:
        raise ValueError("BupaML model identity or catalog differs from the requested RFC model.")

    # Input tables may live outside the model registration schema.
    schema = params.get("ml_schema", "").strip() or model.data_schema
    default_source = f"{catalog}.{schema}.rfc_training_20261119034822_test_3_NS_v2"
    defaults = model.model_extra_args.get("calibrate", {})
    # Namespace job overrides and avoid persisting stale JSON defaults as widgets.
    values = {}
    for name, field in CalibrationConfig.model_fields.items():
        if name == "registered_name":
            continue
        default = default_source if name == "source_table" else field.default
        key = f"calibration_{name}"
        values[name] = params.get(key) or defaults.get(name, default)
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

    if not (len(columns) == len(set(columns)) == contract["raw_feature_count"] == config.expected_features):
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
    stats = (
        snapshots.agg(
            F.count("*").alias("rows"),
            F.countDistinct("policy_id").alias("policies"),
            F.countDistinct("policy_id", month).alias("policy_months"),
            F.sum(invalid.cast("long")).alias("invalid"),
            F.avg("target").alias("rate"),
            F.min("effective_dttm").alias("first"),
            F.max("effective_dttm").alias("last"),
        )
        .first()
        .asDict()
    )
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
        feature_df: Raw historical features for a manifest-defined population.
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
            values = values.replace({r"^\s*[Yy]\s*$": "1", r"^\s*[Nn]\s*$": "0"}, regex=True)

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


def score_snapshot_batches(
    config: CalibrationConfig,
    snapshots: DataFrame,
    frozen_model: PyFuncModel,
    schema: Schema,
    population: str = "Validation",
) -> pd.DataFrame:
    """Score one manifest-defined split in deterministic policy batches with bounded feature collection.

    Args:
        config: Batch count, sampling rate and seed.
        snapshots: Validated Spark rows restricted to one manifest split.
        frozen_model: Registered Stage 1 PyFunc verified against the training run.
        schema: Ordered signature of the frozen model.
        population: Progress label for the already filtered data.

    Returns:
        Policy keys, snapshot timestamps, observed targets and corrected probabilities.

    Raises:
        ValueError: If no rows are scored or a batch violates the model contract.
    """
    keys = ["policy_id", "effective_dttm", "target"]
    decimals = {field.name for field in snapshots.schema.fields if isinstance(field.dataType, DecimalType)}
    # Match the frozen signature without converting policy identifiers or labels.
    inputs = [
        (
            F.col(spec.name).cast("double").alias(spec.name)
            if spec.name in decimals and spec.type == DataType.double
            else F.col(spec.name)
        )
        for spec in schema.inputs
    ]
    # A policy's monthly history remains together regardless of Spark partition order.
    bucket = F.pmod(F.xxhash64("policy_id", F.lit(config.random_seed)), F.lit(config.batch_count))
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
        print(f"{population} {number + 1}/{config.batch_count} | {len(batch):,} rows")
        del batch, model_input, predictions

    if not parts:
        raise ValueError(f"No {population} snapshots were scored.")
    print(f"Scoring time: {(perf_counter() - started) / 60:.2f} minutes")
    return pd.concat(parts, ignore_index=True)


def reconcile_validation_scores(
    config: CalibrationConfig, scores: pd.DataFrame, monthly: pd.DataFrame
) -> pd.DataFrame:
    """Reconcile scored outcomes with Spark counts before choosing a calibrator.

    Args:
        config: Expected totals from the verified preflight run.
        scores: Four-column output of score_snapshot_batches.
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


def compare_snapshot_basis(scores: pd.DataFrame, manifest: DataFrame) -> pd.DataFrame:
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
    selected = chosen.merge(scores, on=["policy_id", "effective_dttm"], how="left", validate="one_to_one")
    if selected.target.isna().any() or not selected.target.eq(selected.policy_target).all():
        raise ValueError("Check selected snapshot dates and labels before calibration.")

    # Contrast equal policy weighting with equal policy-month weighting.
    records = []
    for name, frame in [("Stage 1 selected", selected), ("All monthly", scores)]:
        records.append(
            dict(
                population=name,
                rows=len(frame),
                observed=frame.target.mean(),
                predicted=frame.stage1_probability.mean(),
            )
        )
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
    output = {"stage1": p, "platt": np.full(len(p), np.nan), "isotonic": np.full(len(p), np.nan)}
    fold_id = np.zeros(len(y), dtype=int)
    # Split on policy ID to keep related monthly outcomes in one fold.
    partitions = GroupKFold(n_splits=folds).split(p, y, groups)
    for number, (fit, assess) in enumerate(partitions, 1):
        if fold_id[assess].any() or np.unique(y[fit]).size != 2:
            raise ValueError(f"Invalid assessment coverage or training classes in fold {number}.")
        # Fit the logistic mapping on corrected probabilities.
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
            records.append(
                dict(
                    method=method,
                    fold=number,
                    rows=len(actual),
                    brier=brier_score_loss(actual, prob),
                    log_loss=log_loss(actual, np.clip(prob, 1e-15, 1 - 1e-15), labels=[0, 1]),
                    observed_rate=actual.mean(),
                    mean_probability=prob.mean(),
                    calibration_gap=prob.mean() - actual.mean(),
                )
            )
    metrics = pd.DataFrame(records)
    # Order candidates by probability error first and log loss second.
    ranking = metrics[metrics.fold == 0].drop(columns="fold").sort_values(["brier", "log_loss"])
    return pd.DataFrame(output, index=scores.index), ranking, metrics[metrics.fold > 0]


def log_validation_comparison(
    config: CalibrationConfig,
    scores: pd.DataFrame,
    predictions: pd.DataFrame,
    ranking: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    basis: pd.DataFrame,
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
        mlflow.set_tags(
            {
                "stage1_run_id": config.stage1_run_id,
                "stage1_uri": config.stage1_uri,
                "population": "validation",
            }
        )
        mlflow.log_dict(config.model_dump(), "configuration/calibration.json")
        mlflow.log_dict({"run_id": config.stage1_run_id, "model": config.stage1_uri}, "lineage/stage1.json")
        # Use distinct metric names so MLflow can compare methods side by side.
        for row in ranking.itertuples():
            mlflow.log_metrics(
                {
                    f"{row.method}_{k}": float(getattr(row, k))
                    for k in ("brier", "log_loss", "calibration_gap")
                }
            )
        # Only aggregates leave the notebook session.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, frame in [
                ("candidate_metrics", ranking),
                ("fold_metrics", fold_metrics),
                ("population_comparison", basis),
                ("monthly", monthly.reset_index()),
            ]:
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


def _ranked_totals(y: np.ndarray, probability: np.ndarray, fraction: np.ndarray) -> pd.DataFrame:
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
    return pd.DataFrame(
        {
            "rows": capacity,
            "events": events,
            "mass": np.r_[0.0, np.cumsum(p, dtype=np.float64)][capacity],
            "threshold": threshold,
            "cutoff_group": right - left,
            "slots_in_group": slots,
            "split_tie": slots < right - left,
        }
    )


def validation_diagnostics(
    scores: pd.DataFrame, predictions: pd.DataFrame, config: CalibrationConfig
) -> dict[str, pd.DataFrame]:
    """Compare probability accuracy and targeting on pooled Validation snapshots.

    Args:
        scores: Reconciled monthly scores in their original grouped validation order.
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
        not scores.index.is_unique
        or not scores.index.equals(predictions.index)
        or len(scores) != config.expected_rows
        or len(scores) < 100
        or not set(methods).issubset(predictions.columns)
        or not np.array_equal(scores.stage1_probability, predictions.stage1)
        or not scores.target.isin([0, 1]).all()
        or scores.target.sum() != config.expected_positives
        or scores.target.nunique() != 2
    ):
        raise ValueError("Check grouped validation row order, Stage 1 scores and outcome totals.")
    y = scores.target.to_numpy(dtype=np.int8)
    ranking, reliability, targeting = [], [], []
    edges = np.linspace(0, 1, 11)
    for method in methods:
        p = predictions[method].to_numpy(dtype=float)
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError(f"Invalid probabilities for {method}.")

        # Average precision matches the Stage 1 definition of PR-AUC.
        counts = np.unique(p, return_counts=True)[1]
        ranking.append(
            dict(
                method=method,
                roc_auc=roc_auc_score(y, p),
                average_precision=average_precision_score(y, p),
                distinct_scores=len(counts),
                tied_row_share=counts[counts > 1].sum() / len(p),
            )
        )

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


def _log_validation_diagnostics(run_id: str, reports: dict[str, pd.DataFrame]) -> None:
    """Append aggregate evidence to the verified comparison run without reopening it.

    Args:
        run_id: Existing comparison_run_id returned in comparison.
        reports: Aggregate tables returned by validation_diagnostics.

    """
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    client = mlflow.tracking.MlflowClient()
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
                        ax.set(
                            xlim=(0, limit),
                            ylim=(0, limit),
                            xlabel="Predicted risk",
                            ylabel="Observed review rate",
                        )
                        ax.xaxis.set_major_formatter(PercentFormatter(1))
                        ax.yaxis.set_major_formatter(PercentFormatter(1))
                    elif chart == "common_risk_gaps":
                        data = reports["common_bands"]
                        ax.bar(data.stage1_decile, data[method + "_gap_pp"], color=color)
                        ax.axhline(0, color="#333333", lw=0.9)
                        ax.set(
                            xlabel="Stage 1 decile (1 = highest risk)",
                            ylabel="Predicted minus observed (pp)",
                            xticks=range(1, 11),
                        )
                    else:
                        table = reports["targeting"]
                        data = table[table.method == method]
                        ax.bar(data.top_pct.astype(str), data.lift, color=color)
                        ax.axhline(1, color="#777777", ls="--")
                        ax.set(
                            xlabel="Top share targeted (%)",
                            ylabel="Lift vs population",
                            ylim=(0, max(1.1, table.lift.max() * 1.1)),
                        )
                title = {
                    "reliability": "Predicted and observed risk by decile",
                    "common_risk_gaps": "Calibration gaps in the same policy groups",
                    "targeting_lift": "Targeting lift with proportional cutoff ties",
                }[chart]
                scale = "" if chart == "targeting_lift" else " | Panel scales vary"
                fig.suptitle(f"{title} | Monthly Validation{scale}")
                for ext in ("png", "pdf"):
                    path = root / f"{chart}.{ext}"
                    fig.savefig(path, dpi=300)
                    client.log_artifact(run_id, str(path), artifact_path="executive_summary")
            finally:
                plt.close(fig)


def _validation_identity(scores: pd.DataFrame, config: CalibrationConfig) -> str:
    """Bind temporal evidence to the exact in-memory Validation observations.

    Args:
        scores: Reconciled monthly Validation observations.
        config: Preflight population expectations.

    Returns:
        SHA-256 digest of ordered pandas row hashes, without exposing identifiers.

    Raises:
        ValueError: If the reconciled population size has changed.
    """
    from hashlib import sha256

    fields = ["policy_id", "effective_dttm", "target", "stage1_probability"]
    # Full key and label checks already ran against Spark control totals.
    if len(scores) != config.expected_rows:
        raise ValueError("Validation population size changed after reconciliation.")
    # Detect accidental score changes between assessment and final fitting.
    hashes = pd.util.hash_pandas_object(scores[fields], index=False)
    return sha256(hashes.to_numpy().tobytes()).hexdigest()


def verify_comparison_run(config: CalibrationConfig, run_id: str, candidates: pd.DataFrame) -> Any:
    """Check the recovered comparison before associating new evidence with it.

    Args:
        config: Frozen Stage 1 lineage.
        run_id: Completed comparison run ID.
        candidates: Pooled grouped validation results, including the baseline.

    Returns:
        The verified MLflow run.

    Raises:
        ValueError: If run status, source lineage or historical metrics differ.
    """
    run = mlflow.get_run(run_id)
    tags = run.data.tags
    if (
        run.info.status != "FINISHED"
        or tags.get("population") != "validation"
        or tags.get("stage1_run_id") != config.stage1_run_id
        or tags.get("stage1_uri") != config.stage1_uri
    ):
        raise ValueError("The comparison does not match this Stage 1 version.")
    if sorted(candidates.method) != ["isotonic", "platt", "stage1"]:
        raise ValueError("Expected one pooled result for each of the three methods.")
    # Compare full-precision values, since the Databricks summary rounds metrics.
    for row in candidates.itertuples():
        for metric in ("brier", "log_loss", "calibration_gap"):
            key = f"{row.method}_{metric}"
            saved = run.data.metrics.get(key, np.nan)
            if not np.isclose(saved, getattr(row, metric), rtol=1e-6, atol=1e-8):
                raise ValueError(f"Comparison run mismatch for {key}.")
    return run


def assess_temporal_calibration(
    config: CalibrationConfig,
    scores: pd.DataFrame,
    start_month: str,
    maturity_days: int,
) -> dict[str, Any]:
    """Backtest calibration mappings against successive Validation months.

    Args:
        config: Validation totals and frozen Stage 1 settings.
        scores: Scored monthly snapshots with historical targets.
        start_month: First assessment month in YYYY-MM format.
        maturity_days: Minimum outcome buffer before assessment, strictly exceeded.

    Returns:
        Monthly and weighted results, assessment settings and input fingerprint.

    Raises:
        ValueError: If a month is missing, history is insufficient or scores are invalid.
    """
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss

    digest = _validation_identity(scores, config)
    dates = pd.to_datetime(scores.effective_dttm, errors="raise")
    months = dates.dt.to_period("M")
    periods = pd.period_range(start_month, months.max(), freq="M")
    if (
        maturity_days < OUTCOME_WINDOW_DAYS + DATA_AVAILABILITY_LAG_DAYS
        or len(periods) == 0
        or dates.isna().any()
    ):
        raise ValueError("Check the outcome buffer and requested assessment months.")
    p = scores.stage1_probability.to_numpy(dtype=float)
    y = scores.target.to_numpy(dtype=np.int8)
    records = []
    for period in periods:
        assess = (months == period).to_numpy()
        if not assess.any():
            raise ValueError(f"Missing Validation month {period}.")
        # Freeze each mapping before the earliest snapshot in its assessment month.
        cutoff = dates[assess].min() - pd.Timedelta(days=maturity_days)
        fit = (dates < cutoff).to_numpy()
        if len(np.unique(y[fit])) != 2 or len(np.unique(y[assess])) != 2:
            raise ValueError(f"Both outcome classes required for {period}.")
        # Repeated policies can recur across months. grouped validation tests policy isolation.
        logistic = LogisticRegression(solver="lbfgs", max_iter=1000, random_state=42)
        logistic.fit(p[fit, None], y[fit])
        iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        iso.fit(p[fit], y[fit])
        base, actual = p[assess], y[assess]
        estimates = {
            "stage1": base,
            "platt": logistic.predict_proba(base[:, None])[:, 1],
            "isotonic": iso.predict(base),
        }
        # Compare the same high-risk group for every mapping. Include boundary ties.
        high = base >= np.quantile(base, 0.90)
        for method, pred in estimates.items():
            if not np.isfinite(pred).all() or ((pred < 0) | (pred > 1)).any():
                raise ValueError(f"Invalid {method} probabilities for {period}.")
            records.append(
                dict(
                    month=str(period),
                    method=method,
                    fit_rows=int(fit.sum()),
                    last_fit=str(dates[fit].max()),
                    rows=len(actual),
                    observed=actual.mean(),
                    predicted=pred.mean(),
                    gap_pp=100 * (pred.mean() - actual.mean()),
                    brier=brier_score_loss(actual, pred),
                    log_loss=log_loss(actual, np.clip(pred, 1e-15, 1 - 1e-15), labels=[0, 1]),
                    high_rows=int(high.sum()),
                    high_observed=actual[high].mean(),
                    high_predicted=pred[high].mean(),
                    high_gap_pp=100 * (pred[high].mean() - actual[high].mean()),
                )
            )
        print(f"{period} | {fit.sum():,} mature fitting rows | {len(actual):,} assessed")

    # Pool losses by observation count. Absolute gaps prevent monthly cancellation.
    monthly = pd.DataFrame(records)
    pooled = []
    for method, frame in monthly.groupby("method"):
        pooled.append(
            dict(
                method=method,
                rows=int(frame.rows.sum()),
                brier=np.average(frame.brier, weights=frame.rows),
                log_loss=np.average(frame.log_loss, weights=frame.rows),
                max_abs_gap_pp=frame.gap_pp.abs().max(),
                max_high_gap_pp=frame.high_gap_pp.abs().max(),
            )
        )
    return dict(
        monthly=monthly,
        pooled=pd.DataFrame(pooled).sort_values(["brier", "log_loss"]),
        start_month=start_month,
        maturity_days=maturity_days,
        fingerprint=digest,
    )


def log_temporal_review(
    config: CalibrationConfig, run_id: str, candidates: pd.DataFrame, review: dict[str, Any]
) -> None:
    """Preserve month-level evidence without exposing policy identifiers.

    Args:
        config: Frozen model and Validation population settings.
        run_id: Existing comparison run.
        candidates: Grouped cross-validation results for run reconciliation.
        review: Temporal results from forward assessment.

    Raises:
        ValueError: If the comparison run belongs to another assessment.
    """
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import matplotlib.pyplot as plt

    verify_comparison_run(config, run_id, candidates)
    client = mlflow.tracking.MlflowClient()
    # Keep the charts and source summaries together for reproducible reporting.
    with TemporaryDirectory() as temp:
        root = Path(temp)
        for key in ("monthly", "pooled"):
            path = root / f"{key}.csv"
            review[key].to_csv(path, index=False)
            client.log_artifact(run_id, str(path), artifact_path="calibration/temporal")
        settings = {k: review[k] for k in ("start_month", "maturity_days", "fingerprint")}
        client.log_dict(run_id, settings, "calibration/temporal/settings.json")

        # Show residual errors on separate scales from the uncalibrated baseline.
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
        try:
            for ax, metric, title in zip(
                axes, ["gap_pp", "high_gap_pp"], ["All snapshots", "Highest Stage 1 risk decile"]
            ):
                for method, color in [("isotonic", "#007768"), ("platt", "#2457AB")]:
                    part = review["monthly"].query("method == @method")
                    ax.plot(part.month, part[metric], marker="o", color=color, label=method.title())
                ax.axhline(0, color="#333333", lw=0.9)
                ax.set(title=title, ylabel="Predicted minus observed (percentage points)")
                ax.tick_params(axis="x", rotation=35)
                ax.legend()
            fig.suptitle("Later-month Validation | Calibration gaps with frozen Stage 1")
            for ext in ("png", "pdf"):
                path = root / f"temporal_gaps.{ext}"
                fig.savefig(path, dpi=300)
                client.log_artifact(run_id, str(path), artifact_path="executive_summary")
        finally:
            plt.close(fig)


def freeze_validation_mapping(
    config: CalibrationConfig,
    scores: pd.DataFrame,
    comparison_id: str,
    candidates: pd.DataFrame,
    review: dict[str, Any],
    method: str,
    outcomes_complete_through: str,
    data_available_on: str,
) -> dict[str, Any]:
    """Freeze a reviewed calibration mapping before any independent Test evaluation.

    Args:
        config: Pinned training and Validation lineage.
        scores: All reconciled Validation snapshots.
        comparison_id: Original Validation comparison run.
        candidates: Pooled grouped assessment results.
        review: Temporal assessment from the same in-memory data.
        method: Approved isotonic mapping. Platt remains a comparison benchmark.
        outcomes_complete_through: Last complete event date, YYYY-MM-DD.
        data_available_on: Verified availability date including ingestion lag.

    Returns:
        Fit run ID, artifact URI and model lineage for later packaging.

    Raises:
        ValueError: If the selected method, data or maturity check is inconsistent.
        RuntimeError: If a run is active or the artifact fails reload verification.
    """
    import mlflow.sklearn
    from sklearn.isotonic import IsotonicRegression

    # Never turn a preliminary ranking into an automatic production decision.
    winner = candidates.sort_values(["brier", "log_loss"]).iloc[0].method
    if method != "isotonic" or method != winner:
        raise ValueError("Review the grouped comparison before selecting a method.")
    if _validation_identity(scores, config) != review["fingerprint"]:
        raise ValueError("Validation data changed since the temporal review.")
    last = pd.to_datetime(scores.effective_dttm).max().normalize()
    required = last + pd.Timedelta(days=OUTCOME_WINDOW_DAYS)
    available = pd.to_datetime(data_available_on, format="%Y-%m-%d")
    earliest = required + pd.Timedelta(days=DATA_AVAILABILITY_LAG_DAYS)
    if pd.isna(available) or available < earliest:
        raise ValueError(f"Confirm source availability on or after {earliest.date()}.")
    through = pd.to_datetime(outcomes_complete_through, format="%Y-%m-%d")
    if pd.isna(through) or through < required:
        raise ValueError(f"Confirm complete outcome coverage through {required.date()}.")
    if available < through + pd.Timedelta(days=DATA_AVAILABILITY_LAG_DAYS):
        raise ValueError("Availability must include the three-day reporting lag.")
    if mlflow.active_run() is not None:
        raise RuntimeError("Inspect the active MLflow run before starting a new fit.")

    # Verify the persisted evidence before creating a separate, traceable fit run.
    original = verify_comparison_run(config, comparison_id, candidates)
    settings = mlflow.artifacts.load_dict(f"runs:/{comparison_id}/calibration/temporal/settings.json")
    if any(settings[k] != review[k] for k in ("fingerprint", "start_month", "maturity_days")):
        raise ValueError("Log the reviewed temporal results in the temporal assessment first.")

    p = scores.stage1_probability.to_numpy(dtype=float)
    y = scores.target.to_numpy(dtype=np.int8)
    grid = np.linspace(0, 1, 10001)
    with mlflow.start_run(
        experiment_id=original.info.experiment_id, run_name="rfc_stage2_validation_fit"
    ) as fit_run:
        mlflow.set_tags(
            {
                "comparison_run_id": comparison_id,
                "stage1_uri": config.stage1_uri,
                "stage1_run_id": config.stage1_run_id,
                "population": "validation",
            }
        )
        # Match the fitting and inference shapes used in grouped validation.
        estimator = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
        estimator.fit(p, y)
        probe = grid

        # Reload the mapping before allowing independent evaluation.
        info = mlflow.sklearn.log_model(
            sk_model=estimator,
            name="rfc_calibration_mapping",
            input_example=probe[::2500],
            pyfunc_predict_fn="predict",
        )
        restored = mlflow.sklearn.load_model(info.model_uri)
        before, after = estimator.predict(probe), restored.predict(probe)
        error = float(np.max(np.abs(after - before)))
        if (
            not np.isfinite(error)
            or error > 1e-12
            or np.any(np.diff(after) < -1e-12)
            or after.min() < 0
            or after.max() > 1
        ):
            raise RuntimeError("Calibration mapping failed reload, range or monotonicity checks.")

        # Record the immutable inputs needed by the later combined PyFunc wrapper.
        frozen = dict(
            fit_run_id=fit_run.info.run_id,
            comparison_run_id=comparison_id,
            stage1_uri=config.stage1_uri,
            stage1_run_id=config.stage1_run_id,
            mapping_uri=info.model_uri,
            method=method,
            input_column="stage1_probability",
            test_used_for_selection=False,
            validation_rows=len(y),
            outcomes_complete_through=outcomes_complete_through,
            data_available_on=data_available_on,
            outcome_window_days=OUTCOME_WINDOW_DAYS,
            data_availability_lag_days=DATA_AVAILABILITY_LAG_DAYS,
            validation_months=sorted(
                pd.to_datetime(scores.effective_dttm).dt.strftime("%Y-%m").unique().tolist()
            ),
            reload_max_error=error,
            **settings,
        )
        mlflow.log_dict(config.model_dump(), "configuration/calibration.json")
        mlflow.log_dict(frozen, "model_contract/pre_test_freeze.json")
        mlflow.log_metric("mapping_reload_max_error", error)
    return frozen


def restore_rfc_fit(config: CalibrationConfig, fit_id: str) -> tuple[dict, Any]:
    """Recover a completed isotonic fit and reconcile its lineage before Test.

    Args:
        config: Current Stage 1 lineage and snapshot source.
        fit_id: Completed calibration fit run identifier.

    Returns:
        Copy of the contract with explicit date semantics and the fitted mapping.

    Raises:
        ValueError: If the fit, source, model version or correction settings differ.
    """
    import mlflow.sklearn
    from sklearn.isotonic import IsotonicRegression

    fit = mlflow.get_run(fit_id)
    root = f"runs:/{fit_id}"
    frozen = mlflow.artifacts.load_dict(f"{root}/model_contract/pre_test_freeze.json")
    saved = mlflow.artifacts.load_dict(f"{root}/configuration/calibration.json")
    if fit.info.status != "FINISHED" or frozen["fit_run_id"] != fit_id:
        raise ValueError("Expected a completed matching calibration fit.")
    for key in ("source_table", "logged_model_uri", "negative_sampling_rate", "expected_features"):
        if saved[key] != getattr(config, key):
            raise ValueError(f"Changed fit configuration: {key}")
    if (
        frozen["stage1_uri"] != config.stage1_uri
        or frozen["stage1_run_id"] != config.stage1_run_id
        or frozen["method"] != "isotonic"
        or frozen["input_column"] != "stage1_probability"
        or frozen["test_used_for_selection"] is not False
        or frozen["validation_rows"] != config.expected_rows
        or not 0 <= frozen["reload_max_error"] <= 1e-12
        or frozen["maturity_days"] != OUTCOME_WINDOW_DAYS + DATA_AVAILABILITY_LAG_DAYS
    ):
        raise ValueError("Unexpected pre-Test calibration contract.")

    # The original Round 4 fit stored the availability date in the outcome field.
    # Interpret only that verified historical record. Never rewrite the source run.
    if "data_available_on" not in frozen:
        if (
            fit_id != "7d3fc3b3061744c294f0addd2b15ed57"
            or frozen["comparison_run_id"] != "a1419780c3c549f8bd289bc5401e9488"
            or frozen["fingerprint"] != "8cd422921ec0859c1f1deca789573b270e403e92070d886bdb9f1b778d22325a"
            or frozen["mapping_uri"] != "models:/m-85d71d9df78f4c73bc8104851062e6c1"
            or frozen["outcomes_complete_through"] != "2026-04-03"
        ):
            raise ValueError("Unrecognised legacy fit. Verify both dates.")
        frozen = dict(frozen, data_available_on="2026-04-03", outcomes_complete_through="2026-03-31")
    # Legacy contracts lacked separate horizon fields. Reject conflicting new records.
    frozen.setdefault("outcome_window_days", OUTCOME_WINDOW_DAYS)
    frozen.setdefault("data_availability_lag_days", DATA_AVAILABILITY_LAG_DAYS)
    if (
        frozen["outcome_window_days"] != OUTCOME_WINDOW_DAYS
        or frozen["data_availability_lag_days"] != DATA_AVAILABILITY_LAG_DAYS
    ):
        raise ValueError("Unexpected outcome horizon or availability lag.")
    if mlflow.models.get_model_info(frozen["mapping_uri"]).run_id != fit_id:
        raise ValueError("Mapping does not belong to the selected fit.")
    mapping = mlflow.sklearn.load_model(frozen["mapping_uri"])
    if not isinstance(mapping, IsotonicRegression):
        raise ValueError("Expected the reviewed isotonic regression mapping.")
    return frozen, mapping


def load_test_history(
    session: SparkSession,
    config: CalibrationConfig,
    manifest_name: str,
    columns: list[str],
    frozen: dict,
) -> tuple[DataFrame, pd.DataFrame]:
    """Recover only Test-policy history and verify monthly label coverage.

    Args:
        session: Active Spark session.
        config: Verified monthly source and training lineage.
        manifest_name: Original Stage 1 split assignment table.
        columns: Ordered model features.
        frozen: Verified pre-Test contract with separate event and arrival dates.

    Returns:
        Test-only Spark frame and monthly reconciliation totals.

    Raises:
        ValueError: If policy isolation, coverage, dates or labels are invalid.
    """
    manifest = session.table(manifest_name).select("policy_id", "dataset")
    if manifest.groupBy("policy_id").count().filter("count > 1").take(1):
        raise ValueError("Repeated policy assignment in the training manifest.")
    ids = manifest.filter("dataset = 'test'").select("policy_id")
    # Reconcile membership with the exact unique-policy split used for Stage 1.
    names = load_run_artifact(config, "lineage/source_tables.json")
    original = session.table(names["test"]).select("policy_id")
    if (
        ids.exceptAll(original).take(1)
        or original.exceptAll(ids).take(1)
        or ids.filter("policy_id is null").take(1)
    ):
        raise ValueError("Test policies differ from the Stage 1 split.")
    history = (
        session.table(config.source_table)
        .join(ids, "policy_id", "left_semi")
        .select("policy_id", "effective_dttm", "target", *columns)
    )
    if history.select("policy_id").distinct().count() != ids.count():
        raise ValueError("Missing Test policy history.")
    # Reconcile policy-month uniqueness and outcome totals before inference.
    monthly = (
        history.groupBy(F.date_format("effective_dttm", "yyyy-MM").alias("month"))
        .agg(
            F.count("*").alias("rows"),
            F.countDistinct("policy_id").alias("policies"),
            F.sum("target").alias("positives"),
            F.max("effective_dttm").alias("last_date"),
            F.sum(F.when(F.col("target").isin(0, 1), 0).otherwise(1)).alias("invalid"),
        )
        .orderBy("month")
        .toPandas()
    )
    if (
        monthly.empty
        or monthly.month.isna().any()
        or monthly.invalid.sum()
        or not monthly.rows.eq(monthly.policies).all()
        or not 0 < monthly.positives.sum() < monthly.rows.sum()
    ):
        raise ValueError("Invalid Test keys, duplicate policy-months or invalid labels.")
    # Match the twelve snapshot months represented in the reviewed Round 4 fit.
    if frozen["fit_run_id"] == "7d3fc3b3061744c294f0addd2b15ed57":
        if monthly.month.tolist() != pd.period_range("2025-01", "2025-12", freq="M").astype(str).tolist():
            raise ValueError("Expected all twelve Round 4 Test months.")
    if "validation_months" in frozen and monthly.month.tolist() != frozen["validation_months"]:
        raise ValueError("Test and Validation months differ.")
    last = pd.Timestamp(monthly.last_date.max()).normalize()
    required = last + pd.Timedelta(days=frozen["outcome_window_days"])
    ready = required + pd.Timedelta(days=frozen["data_availability_lag_days"])
    through = pd.Timestamp(frozen["outcomes_complete_through"])
    available = pd.Timestamp(frozen["data_available_on"])
    if pd.isna(through) or pd.isna(available) or through < required or available < ready:
        raise ValueError("Test extends beyond verified outcome coverage.")
    return history, monthly


def evaluate_frozen_test(
    scores: pd.DataFrame, monthly: pd.DataFrame, mapping: Any
) -> dict[str, pd.DataFrame]:
    """Measure calibration and targeting on the fixed monthly Test population.

    Args:
        scores: Test keys, outcomes and corrected Stage 1 predictions.
        monthly: Independent Spark control totals.
        mapping: Previously frozen isotonic estimator.

    Returns:
        Aggregate metrics, monthly rates, decile reliability and cutoff evidence.

    Raises:
        ValueError: If outcomes or predictions cannot be reconciled.
    """
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

    month = pd.to_datetime(scores.effective_dttm).dt.strftime("%Y-%m")
    counts = scores.groupby(month).target.agg(["size", "sum"])
    if (
        not np.array_equal(counts.index, monthly.month)
        or not np.array_equal(counts.to_numpy(), monthly[["rows", "positives"]].to_numpy())
        or pd.MultiIndex.from_arrays([scores.policy_id, month]).has_duplicates
    ):
        raise ValueError("Scored Test population differs from Spark control totals.")
    y = scores.target.to_numpy(dtype=np.int8)
    base = scores.stage1_probability.to_numpy(dtype=float)
    metrics, risk, targeting = [], [], []
    rates = pd.DataFrame({"month": month, "observed": y})
    # Compare the two locked outputs only. Test never chooses a method.
    for name, p in {"stage1": base, "calibrated": mapping.predict(base)}.items():
        if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError(f"Invalid Test probabilities for {name}.")
        rates[name] = p
        metrics.append(
            dict(
                method=name,
                rows=len(y),
                positives=int(y.sum()),
                observed=y.mean(),
                predicted=p.mean(),
                gap_pp=100 * (p.mean() - y.mean()),
                brier=brier_score_loss(y, p),
                log_loss=log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1]),
                roc_auc=roc_auc_score(y, p),
                average_precision=average_precision_score(y, p),
                distinct_scores=len(np.unique(p)),
            )
        )
        # Proportional cutoff ties keep lift independent of collection order.
        top = _ranked_totals(y, p, np.array([0.01, 0.05, 0.10, 0.20]))
        top["method"], top["top_pct"] = name, [1, 5, 10, 20]
        top["capture"] = top.events / y.sum()
        top["lift"] = (top.events / top.rows) / y.mean()
        targeting.append(top)
        bins = _ranked_totals(y, p, np.linspace(0, 1, 11))
        bins = bins[["rows", "events", "mass"]].diff().iloc[1:].copy()
        bins["decile"], bins["method"] = range(1, 11), name
        bins["observed"] = bins.events / bins.rows
        bins["predicted"] = bins.mass / bins.rows
        bins["gap_pp"] = 100 * (bins.predicted - bins.observed)
        risk.append(bins)
    report = rates.groupby("month").mean().reset_index()
    report["calibrated_gap_pp"] = 100 * (report.calibrated - report.observed)
    return {
        "metrics": pd.DataFrame(metrics),
        "monthly": report,
        "reliability": pd.concat(risk, ignore_index=True),
        "targeting": pd.concat(targeting, ignore_index=True),
    }


def log_test_evidence(frozen: dict, reports: dict[str, pd.DataFrame]) -> str:
    """Archive aggregate performance and presentation charts for the locked fit.

    Args:
        frozen: Verified lineage with corrected outcome and availability dates.
        reports: Aggregate tables returned by evaluate_frozen_test.

    Returns:
        Completed Test run identifier for the packaging decision.

    Raises:
        RuntimeError: If another run is active.
    """
    import matplotlib.pyplot as plt
    from pathlib import Path
    from tempfile import TemporaryDirectory

    if mlflow.active_run():
        raise RuntimeError("Finish the active run before logging Test evidence.")
    experiment = mlflow.get_run(frozen["fit_run_id"]).info.experiment_id
    with mlflow.start_run(experiment_id=experiment, run_name="rfc_stage2_test") as run:
        # Preserve the decision made before opening Test, including the source fit.
        mlflow.set_tags({k: frozen[k] for k in ("fit_run_id", "comparison_run_id", "stage1_run_id")})
        mlflow.log_dict(frozen, "model_contract/pre_test_freeze.json")
        for row in reports["metrics"].to_dict("records"):
            method = row.pop("method")
            mlflow.log_metrics({f"{method}_{k}": float(v) for k, v in row.items()})

        # Export only aggregate tables. Never include policy identifiers or inputs.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, frame in reports.items():
                frame.to_csv(root / f"{name}.csv", index=False)
            fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
            try:
                # Compare high-risk concentration with month-to-month calibration.
                bins = reports["reliability"]
                for method, group in bins.groupby("method"):
                    axes[0].plot(group.predicted * 100, group.observed * 100, "o-", label=method)
                limit = 100 * bins[["observed", "predicted"]].max().max()
                axes[0].plot([0, limit], [0, limit], "--", color="grey", label="Ideal")
                axes[0].set(
                    title="Test reliability by risk decile", xlabel="Predicted (%)", ylabel="Observed (%)"
                )
                monthly = reports["monthly"]
                for key in ("observed", "calibrated"):
                    axes[1].plot(monthly.month, 100 * monthly[key], "o-", label=key)
                axes[1].tick_params(axis="x", rotation=55)
                axes[1].set(title="Monthly cover reviews on Test", ylabel="Rate (%)")
                for axis in axes:
                    axis.legend()
                    axis.grid(alpha=0.2)
                for extension in ("png", "pdf"):
                    fig.savefig(root / f"test_calibration.{extension}", dpi=300)
            finally:
                plt.close(fig)
            mlflow.log_artifacts(directory, artifact_path="evaluation/test")
    return run.info.run_id


def _make_pyfunc() -> mlflow.pyfunc.PythonModel:
    """Build a portable PyFunc without a dependency on the notebook directory.

    Returns:
        A local class instance serialised by value for Spark worker processes.
    """

    class CalibratedRFC(mlflow.pyfunc.PythonModel):
        """Apply the frozen calibration mapping once to corrected Stage 1 scores."""

        def load_context(self, context: Any) -> None:
            """Load packaged model directories once per scoring worker.

            Args:
                context: MLflow context containing local paths to both components.
            """
            import mlflow.pyfunc
            import mlflow.sklearn

            self.base = mlflow.pyfunc.load_model(context.artifacts["base"])
            self.mapping = mlflow.sklearn.load_model(context.artifacts["mapping"])

        def predict(self, context, model_input, params=None) -> np.ndarray:
            """Return one pair of probabilities per policy snapshot.

            Args:
                context: MLflow execution context.
                model_input: Pandas frame matching the Stage 1 feature signature.
                params: Reserved MLflow inference parameters.

            Returns:
                Float64 array with columns p0 and p1.

            Raises:
                ValueError: If either component produces invalid probabilities.
            """
            import numpy as np

            # Stage 1 already corrects the training sampling rate.
            base = self.base.predict(model_input)["stage1_probability"].to_numpy(dtype=float)
            if not np.isfinite(base).all() or ((base < 0) | (base > 1)).any():
                raise ValueError("Invalid Stage 1 probabilities.")
            p = np.asarray(self.mapping.predict(base), dtype=np.float64)
            if p.shape != (len(model_input),) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
                raise ValueError("Invalid calibrated probabilities.")
            return np.column_stack((1.0 - p, p))

    return CalibratedRFC()


def _synthetic_example(schema: Schema) -> pd.DataFrame:
    """Construct a documentation example without using policy records.

    Args:
        schema: Frozen input signature.

    Returns:
        A single artificial row in registered feature order.
    """
    example = {}
    for spec in schema.inputs:
        if spec.type == DataType.string:
            example[spec.name] = ["UNKNOWN"]
        else:
            example[spec.name] = np.zeros(1, dtype=spec.type.to_numpy())
    return pd.DataFrame(example)


def package_candidate(
    session: SparkSession,
    frozen: dict,
    test_id: str,
    schema: Schema,
    sample: pd.DataFrame,
    expected: np.ndarray,
) -> str:
    """Package both artifacts and verify local and Spark scoring before registration.

    Args:
        session: Current Databricks Spark session.
        frozen: Verified fit contract.
        test_id: Reviewed aggregate Test run.
        schema: Original ordered MLflow feature signature.
        sample: Prepared Validation features used only in memory.
        expected: Reference probability pairs in sample order.

    Returns:
        MLflow logged model URI after both parity checks pass.

    Raises:
        ValueError: If Test lineage or output shape is inconsistent.
        AssertionError: If any probability differs beyond numerical tolerance.
    """
    from pathlib import Path
    from mlflow.models.signature import ModelSignature
    from mlflow.types.schema import TensorSpec
    from pyspark.sql.types import ArrayType, DoubleType, LongType, StructField, StructType

    evidence = mlflow.get_run(test_id)
    if mlflow.active_run() or sample.empty or expected.shape != (len(sample), 2):
        raise ValueError("Check Test evidence, active run and reference sample.")
    # Inherit the frozen dependency pins and avoid embedding customer examples.
    paths = {
        k: mlflow.artifacts.download_artifacts(artifact_uri=frozen[key])
        for k, key in (("base", "stage1_uri"), ("mapping", "mapping_uri"))
    }
    # Keep Stage 1 dependencies and require a compatible sklearn mapping runtime.
    from importlib.metadata import version

    requirements = (Path(paths["base"]) / "requirements.txt").read_text().splitlines()
    for package in ("scikit-learn", "cloudpickle"):
        pin = f"{package}=={version(package)}"
        matches = [r for r in requirements if r.lower().replace("_", "-").startswith(package + "==")]
        if matches and matches[0].lower().replace("_", "-") != pin:
            raise ValueError(f"Stage 1 requires {matches[0]}, current environment has {pin}.")
        if not matches:
            requirements.append(pin)
    signature = ModelSignature(inputs=schema, outputs=Schema([TensorSpec(np.dtype("float64"), (-1, 2))]))
    with mlflow.start_run(experiment_id=evidence.info.experiment_id, run_name="rfc_stage2_calibrated"):
        mlflow.set_tags(
            {
                "test_run_id": test_id,
                "fit_run_id": frozen["fit_run_id"],
                "stage1_run_id": frozen["stage1_run_id"],
            }
        )
        mlflow.log_dict(
            dict(frozen, test_run_id=test_id, output_columns=["p0", "p1"]), "model_contract/calibrated.json"
        )
        info = mlflow.pyfunc.log_model(
            name="rfc_final_prediction_pipeline_calibrated",
            python_model=_make_pyfunc(),
            input_example=_synthetic_example(schema),
            artifacts=paths,
            signature=signature,
            pip_requirements=requirements,
        )
        local = mlflow.pyfunc.load_model(info.model_uri).predict(sample)
        np.testing.assert_allclose(local, expected, atol=1e-12, rtol=0, equal_nan=False)

        # Attach a temporary position because Spark does not preserve row order.
        fields = [StructField("_position", LongType(), False)] + [
            StructField(s.name, s.type.to_spark(), True) for s in schema.inputs
        ]
        indexed = sample.reset_index(drop=True).copy()
        indexed.insert(0, "_position", np.arange(len(sample), dtype=np.int64))
        probe = session.createDataFrame(indexed, StructType(fields))
        score = mlflow.pyfunc.spark_udf(
            session, model_uri=info.model_uri, result_type=ArrayType(DoubleType()), env_manager="local"
        )
        pairs = probe.select("_position", score(F.struct(*schema.input_names())).alias("pair"))
        distributed = np.asarray([r.pair for r in pairs.orderBy("_position").collect()])
        np.testing.assert_allclose(distributed, expected, atol=1e-12, rtol=0, equal_nan=False)
        mlflow.log_metrics(
            {
                "spark_max_error": float(np.max(abs(distributed - expected))),
                "reload_max_error": float(np.max(abs(local - expected))),
            }
        )
    return info.model_uri


class CalibrationJob(BaseModel):
    """Choose one Stage 2 operation without relying on prior notebook state.

    Attributes:
        action: Read-only verification, assessment, fitting, Test, packaging or registration.
        version: Immutable version to check in verify mode.
        fit_run_id: Previously frozen mapping required for independent Test.
        test_run_id: Reviewed Test evidence required for packaging.
        candidate_uri: Exact logged model approved for registration.
        config_location: Directory containing BupaML metadata.
    """

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)
    action: str = Field(default="verify", pattern="^(verify|compare|fit|test|package|register)$")
    version: int = Field(default=1, gt=0)
    fit_run_id: str = ""
    test_run_id: str = ""
    candidate_uri: str = ""
    config_location: str = "../../config"


def load_job(widgets: Any) -> CalibrationJob:
    """Read the requested operation and its immutable input reference.

    Args:
        widgets: Databricks job or interactive parameters.

    Returns:
        Validated operation. Write-producing actions require an explicit choice.
    """
    import re

    params = widgets.getAll()
    values = {}
    for name, field in CalibrationJob.model_fields.items():
        key = "config_location" if name == "config_location" else f"calibration_{name}"
        if key not in params and name != "config_location":
            widgets.text(key, str(field.default))
        values[name] = params.get(key) or field.default
    job = CalibrationJob(**values)
    for action, ref in (("test", job.fit_run_id), ("package", job.test_run_id)):
        if job.action == action and not re.fullmatch(r"[a-fA-F0-9]{32}", ref):
            raise ValueError(f"Provide the source run ID for {action}.")
    if job.action == "register" and not re.fullmatch(r"models:/m-[a-zA-Z0-9]+", job.candidate_uri):
        raise ValueError("Supply the exact models:/m-... URI returned by packaging.")
    return job


def assess_validation(
    session: SparkSession,
    config: CalibrationConfig,
    base: PyFuncModel,
    schema: Schema,
    manifest: str,
    fit: bool = False,
) -> str:
    """Compare policy-held-out and forward performance before opening Test.

    Args:
        session: Current Spark session.
        config: Frozen lineage, expected counts and verified outcome dates.
        base: Registered uncalibrated model.
        schema: Ordered Stage 1 inputs.
        manifest: Policy split table.
        fit: Freeze the approved isotonic method after the comparison.

    Returns:
        Comparison run ID or, in fit mode, the new fit run ID.
    """
    # Reconcile the monthly population and explain the selected-policy base rate.
    history = load_validation_snapshots(
        config, session, manifest, config.source_table, schema.input_names()
    )
    monthly = validate_snapshot_population(config, history).toPandas()
    scores = score_snapshot_batches(config, history, base, schema)
    report = reconcile_validation_scores(config, scores, monthly)
    basis = compare_snapshot_basis(scores, session.table(manifest))
    print(basis.to_string(index=False))
    print(report.to_string(index=False))

    # Stage 1 is frozen. Only the calibration mappings vary across folds.
    predictions, candidates, fold_metrics = compare_calibrators(scores, config.folds)
    diagnostics = validation_diagnostics(scores, predictions, config)
    review = assess_temporal_calibration(
        config, scores, config.start_month, OUTCOME_WINDOW_DAYS + DATA_AVAILABILITY_LAG_DAYS
    )
    for frame in (candidates, diagnostics["ranking"], diagnostics["targeting"], review["pooled"]):
        print(frame.to_string(index=False))

    # All comparison artifacts share one new run. Previously completed runs stay intact.
    comparison = log_validation_comparison(config, scores, predictions, candidates, fold_metrics, basis)
    _log_validation_diagnostics(comparison, diagnostics)
    log_temporal_review(config, comparison, candidates, review)
    print("Validation comparison run", comparison)
    if not fit:
        return comparison
    frozen = freeze_validation_mapping(
        config,
        scores,
        comparison,
        candidates,
        review,
        "isotonic",
        config.outcomes_complete_through,
        config.data_available_on,
    )
    print(json.dumps(frozen, indent=2))
    return frozen["fit_run_id"]


def assess_test(
    session: SparkSession,
    config: CalibrationConfig,
    base: PyFuncModel,
    schema: Schema,
    manifest: str,
    fit_id: str,
) -> str:
    """Measure the frozen mapping on Test policies exactly as fitted.

    Args:
        session: Active Spark session.
        config: Source and model settings.
        base: Frozen Stage 1 model.
        schema: Ordered Stage 1 inputs.
        manifest: Original split table.
        fit_id: Approved fit run ID.

    Returns:
        Test evidence run ID for subsequent packaging.
    """
    frozen, mapping = restore_rfc_fit(config, fit_id)
    history, controls = load_test_history(session, config, manifest, schema.input_names(), frozen)
    scores = score_snapshot_batches(config, history, base, schema, population="Test")
    reports = evaluate_frozen_test(scores, controls, mapping)
    for name, frame in reports.items():
        print(name, frame.to_string(index=False), sep="\n")
    return log_test_evidence(frozen, reports)


def _reviewed_fit(config: CalibrationConfig, test_id: str) -> tuple[dict, Any]:
    """Follow a completed Test run back to the exact mapping it evaluated.

    Args:
        config: Selected Stage 1 identity and source.
        test_id: Test evidence run.

    Returns:
        Verified freeze contract and mapping.
    """
    evidence = mlflow.get_run(test_id)
    if evidence.info.status != "FINISHED" or "calibrated_brier" not in evidence.data.metrics:
        raise ValueError("Incomplete Test evidence.")
    frozen, mapping = restore_rfc_fit(config, evidence.data.tags["fit_run_id"])
    if mlflow.artifacts.load_dict(f"runs:/{test_id}/model_contract/pre_test_freeze.json") != frozen:
        raise ValueError("Test evidence does not match the selected fit.")
    return frozen, mapping


def _reference(
    session: SparkSession,
    config: CalibrationConfig,
    base: PyFuncModel,
    schema: Schema,
    manifest: str,
    mapping: Any,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compose reference probabilities from the two frozen components.

    Args:
        session: Current Spark session.
        config: Source and sample size.
        base: Stage 1 probability model.
        schema: Required feature order.
        manifest: Original policy assignments.
        mapping: Restored isotonic mapping.

    Returns:
        In-memory Validation probe and expected p0 and p1 pairs.
    """
    source = load_validation_snapshots(config, session, manifest, config.source_table, schema.input_names())
    sample = prepare_model_input(source.limit(config.probe_rows).toPandas(), schema)
    if sample.empty:
        raise ValueError("No Validation rows available for verification.")
    p = mapping.predict(base.predict(sample)["stage1_probability"].to_numpy(dtype=float))
    return sample, np.column_stack((1.0 - p, p))


def build_candidate(
    session: SparkSession,
    config: CalibrationConfig,
    base: PyFuncModel,
    schema: Schema,
    manifest: str,
    test_id: str,
) -> str:
    """Build the calibrated PyFunc from an explicitly reviewed Test run.

    Args:
        session: Active Spark session.
        config: Current Stage 1 settings.
        base: Frozen model.
        schema: Registered inputs.
        manifest: Policy split table.
        test_id: Reviewed Test evidence identifier.

    Returns:
        URI of the candidate verified locally and on Spark.
    """
    frozen, mapping = _reviewed_fit(config, test_id)
    sample, expected = _reference(session, config, base, schema, manifest, mapping)
    return package_candidate(session, frozen, test_id, schema, sample, expected)



def _log_training_metrics(model_name: str, batch_id: str, metrics: dict) -> None:
    """Publish aggregate operational metrics under the BupaML training prefix.

    Args:
        model_name: Model name without the catalog or schema.
        batch_id: Batch identifier from Stage 1 training.
        metrics: Numeric observations keyed by unprefixed metric name.
    """
    from BupaML.ml.metrics import log_metrics

    # Keep operational names separate from the MLflow model evaluation contract.
    logging_prefix = "T_"
    for key, value in metrics.items():
        log_metrics(
            model_name=model_name,
            metric_name=f"{logging_prefix}{key}",
            metric_value=float(value),
            batch_process_id=batch_id,
        )


def verify_or_register(
    session: SparkSession,
    config: CalibrationConfig,
    base: PyFuncModel,
    schema: Schema,
    manifest: str,
    job: CalibrationJob,
) -> str:
    """Verify an existing version or register one reviewed candidate via BupaML.

    Args:
        session: Active Spark session.
        config: Original Stage 1 configuration.
        base: Loaded uncalibrated model.
        schema: Original feature contract.
        manifest: Split assignment table.
        job: Explicit operation and its version or candidate URI.

    Returns:
        Verified immutable calibrated model URI. No alias is modified.
    """
    from BupaML import BupaModel
    from BupaML.ml.utils import register_model_by_run_id

    client = mlflow.MlflowClient()
    name = config.registered_name.removesuffix("_uncalibrated") + "_calibrated"
    if job.action == "verify":
        version = client.get_model_version(name, str(job.version))
        run_id = version.run_id
    elif job.action == "register":
        candidate = mlflow.get_logged_model(job.candidate_uri.removeprefix("models:/"))
        run_id = candidate.source_run_id
        # dev2 registers a run path. Resolve it before making a registry change.
        source = mlflow.models.get_model_info(f"runs:/{run_id}/{candidate.name}")
        if (
            source.model_id != candidate.model_id
            or candidate.name != "rfc_final_prediction_pipeline_calibrated"
        ):
            raise ValueError("BupaML registration path does not identify the approved logged model.")
    else:
        raise ValueError("Select verify or register.")

    # Bind both parity checks to the same independent Test and Stage 1 version.
    run = mlflow.get_run(run_id)
    contract = mlflow.artifacts.load_dict(f"runs:/{run_id}/model_contract/calibrated.json")
    frozen, mapping = _reviewed_fit(config, run.data.tags["test_run_id"])
    if (
        run.info.status != "FINISHED"
        or run.data.tags["fit_run_id"] != frozen["fit_run_id"]
        or run.data.tags["stage1_run_id"] != config.stage1_run_id
        or contract != dict(frozen, test_run_id=run.data.tags["test_run_id"], output_columns=["p0", "p1"])
        or any(
            not 0 <= run.data.metrics.get(k, np.inf) <= 1e-12
            for k in ("spark_max_error", "reload_max_error")
        )
    ):
        raise ValueError("Package verification or recorded lineage failed.")
    sample, expected = _reference(session, config, base, schema, manifest, mapping)

    if job.action == "register":
        # Avoid repeating a successful registration after an interrupted metadata update.
        token = None
        while True:
            page = client.search_model_versions(filter_string=f"name = '{name}'", page_token=token)
            if any(v.run_id == run_id for v in page):
                raise ValueError("Already registered. Use verify with the existing version.")
            token = page.token
            if not token:
                break
        meta = BupaModel(
            config_location=job.config_location,
            model_name="hi_right_fit_cover",
            catalog=config.registered_name.split(".")[0],
        )
        if meta.model_location + "_calibrated" != name:
            raise ValueError("BupaML output location differs from the approved destination.")
        meta.model_location = name
        # Tie calibration evidence to the same training batch before creating a version.
        batch_id = mlflow.get_run(config.stage1_run_id).data.tags.get("batch_process_id")
        if not batch_id:
            raise ValueError("Stage 1 batch_process_id is missing. Check the training run tags.")
        _log_training_metrics(
            name.split(".")[-1],
            batch_id,
            {
                "calibration_validation_rowcount": frozen["validation_rows"],
                "calibration_reload_max_error": run.data.metrics["reload_max_error"],
                "calibration_spark_max_error": run.data.metrics["spark_max_error"],
            },
        )
        version = register_model_by_run_id(
            bupamodel=meta, run_id=run_id, artifact_path=candidate.name, user_prefix=None
        )
        print("Created version", version.name, version.version)

    # Check the registry output independently of the logged model URI.
    if version.name != name or version.run_id != run_id:
        raise ValueError("Unexpected registered model identity or source run.")
    uri = f"models:/{name}/{version.version}"
    actual = mlflow.pyfunc.load_model(uri).predict(sample)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False)
    print("Registered model maximum error", float(np.max(np.abs(actual - expected))))
    return uri
