"""RFC training configuration, model evaluation and MLflow inference utilities.

The functions preserve the existing RFC Stage 1 probability and metric logic.
"""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import NamedTuple, Literal
import gc
import json
import time
from typing import Any, Sequence

import matplotlib.pyplot as plt
import mlflow
import mlflow.pyfunc
import cloudpickle
import sys
from copy import deepcopy
from tempfile import TemporaryDirectory
import numpy as np
import optuna
import pandas as pd
import shap
from mlflow.models import infer_signature
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DecimalType,
    NumericType,
    StringType,
)
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


from pydantic import BaseModel, ConfigDict, Field
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

EXPECTED_PACKAGE_VERSIONS = {
    "numpy": "1.24.4",
    "bupaml": "2.1.6.dev2",
    "xgboost": "2.1.4",
    "scikit-learn": "1.3.0",
    "category_encoders": "2.6.0",
    "optuna": "4.5.0",
    "shap": "0.49.1",
    "mlflow-skinny": "3.18.0",
    "pydantic": "2.14.4",
    "fairlearn": "0.13.0",
    "cloudpickle": "3.0.0",
}


def validate_package_versions(
    expected_versions: dict[str, str],
) -> dict[str, str]:
    """Check the approved dependencies before starting a long training job.

    Args:
        expected_versions: Exact distribution versions required by the model.

    Returns:
        Installed package versions for the MLflow environment record.

    Raises:
        RuntimeError: If any dependency is missing or incompatible.
    """
    installed_versions: dict[str, str] = {}
    failures: dict[str, str] = {}

    for package_name, expected_version in expected_versions.items():
        try:
            installed_version = version(package_name)
            installed_versions[package_name] = installed_version

            if installed_version != expected_version:
                failures[package_name] = f"expected {expected_version}, found {installed_version}"
        except PackageNotFoundError:
            failures[package_name] = "not installed"

    if failures:
        raise RuntimeError(f"Package contract validation failed: {failures}")

    return installed_versions


# Workflow defaults and input validation
IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"


class RFCTrainingConfig(BaseModel):
    """Validated immutable configuration for one RFC training execution."""

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        validate_default=True,
        str_strip_whitespace=True,
        allow_inf_nan=False,
    )

    training_action: Literal["preflight", "train"] = "preflight"
    batch_process_id: str = Field(
        default="20261119034822",
        pattern=r"^[A-Za-z0-9_]+$",
    )
    ml_catalog: str = Field(
        default="bdp4_prod_ml_build",
        pattern=f"^{IDENTIFIER}$",
    )
    ml_schema: str = Field(pattern=f"^{IDENTIFIER}$")
    table_prefix_name: str = Field(default="rfc", pattern=f"^{IDENTIFIER}$")
    registered_model_name: str = Field(
        pattern=rf"^{IDENTIFIER}\.{IDENTIFIER}\.hi_right_fit_cover_uncalibrated$"
    )
    mlflow_experiment: str = Field(
        default="/Users/nadeep.silva@bupa.com.au/RFC2026/rfc_round4_full_prod",
        pattern=r"^/[^/\r\n]+(/[^/\r\n]+)*$",
    )
    training_table_name: str = ""
    validation_table_name: str = ""
    test_table_name: str = ""
    manifest_table_name: str = ""

    random_seed: int = Field(default=42, ge=0, le=2**32 - 1)

    # Training population and DataFrame collection controls
    negative_sample_pct: float = Field(default=40.0, gt=0, le=100)
    train_collection_batches: int = Field(default=10, gt=0)
    validation_collection_batches: int = Field(default=10, gt=0)
    test_collection_batches: int = Field(default=10, gt=0)

    # Expected feature counts
    expected_raw_feature_count: int = Field(default=140, ge=140, le=140)

    # Baseline model settings
    baseline_n_estimators: int = Field(default=200, gt=0)
    baseline_max_depth: int = Field(default=4, gt=0)
    baseline_learning_rate: float = Field(default=0.05, gt=0, le=1)
    baseline_subsample: float = Field(default=0.8, gt=0, le=1)
    baseline_colsample_bytree: float = Field(default=0.8, gt=0, le=1)

    # Optuna HPO controls
    hpo_trial_count: int = Field(default=15, gt=0)
    hpo_early_stopping_rounds: int = Field(default=50, gt=0)
    xgboost_jobs: int = Field(default=16, gt=0)

    # Final-model explainability controls
    shap_sample_rows: int = Field(default=5000, gt=0)
    shap_max_display: int = Field(default=30, gt=0)

    @property
    def negative_sampling_rate(self) -> float:
        """Return the negative retention fraction for posterior correction."""
        return self.negative_sample_pct / 100.0

    @property
    def table_prefix(self) -> str:
        """Return the batch-specific prefix used to construct RFC table names."""
        return (
            f"{self.ml_catalog}.{self.ml_schema}."
            f"{self.table_prefix_name}_training_{self.batch_process_id}"
        )

    def resolve_table(self, name: str, suffix: str) -> str:
        """Allow a short name in the configured schema or a qualified UC name."""
        import re

        if not name:
            return f"{self.table_prefix}_{suffix}"
        parts = name.split(".")
        if len(parts) not in (1, 3) or not all(re.fullmatch(IDENTIFIER, x) for x in parts):
            raise ValueError(f"Invalid RFC table name: {name!r}")
        return name if len(parts) == 3 else f"{self.ml_catalog}.{self.ml_schema}.{name}"

    @property
    def train_table(self) -> str:
        """Return the configured unique-policy Train table name."""
        return self.resolve_table(self.training_table_name, "train_unique_policy_v2")

    @property
    def validation_table(self) -> str:
        """Return the configured unique-policy Validation table name."""
        return self.resolve_table(self.validation_table_name, "validation_unique_policy_v2")

    @property
    def test_table(self) -> str:
        """Return the configured unique-policy Test table name."""
        return self.resolve_table(self.test_table_name, "test_unique_policy_v2")

    @property
    def manifest_table(self) -> str:
        """Return the configured unique-policy manifest table name."""
        return self.resolve_table(self.manifest_table_name, "unique_policy_manifest")


RFC_MODEL_NAME = "hi_right_fit_cover"


def load_rfc_model(widgets: Any) -> Any:
    """Load the use case and model metadata through BupaML.

    Args:
        widgets: Job parameters for the catalog and configuration directory.

    Returns:
        Base BupaML identity before applying the Stage 1 registry suffix.
    """
    from BupaML import BupaModel

    existing = widgets.getAll()
    if "ml_catalog" not in existing:
        widgets.text("ml_catalog", RFCTrainingConfig.model_fields["ml_catalog"].default)
    catalog = widgets.get("ml_catalog").strip()
    if not catalog:
        raise ValueError("ml_catalog must be set")
    location = existing.get("config_location", "../../config").strip()
    if existing.get("model_config_path") and "config_location" not in existing:
        path = Path(existing["model_config_path"])
        if path.name != RFC_MODEL_NAME + ".json" or path.parent.name != "models":
            raise ValueError("Set config_location to the directory containing metadata.json")
        location = str(path.parent.parent)
    if not location:
        raise ValueError("config_location cannot be blank")
    return BupaModel(config_location=location, model_name=RFC_MODEL_NAME, catalog=catalog)


def load_training_config(widgets: Any, model: Any) -> RFCTrainingConfig:
    """Resolve job overrides while preserving the BupaML registry schema.

    Args:
        widgets: Databricks parameters supplied by the job or interactive session.
        model: Resolved base model and repository metadata.

    Returns:
        Validated Stage 1 parameters with a separate uncalibrated destination.
    """
    existing = widgets.getAll()
    catalog = widgets.get("ml_catalog").strip()
    base = f"{catalog}.{model.model_output_schema}.{RFC_MODEL_NAME}"
    if model.model_name != RFC_MODEL_NAME or model.catalog != catalog or model.model_location != base:
        raise ValueError("BupaML identity or location conflicts with the RFC configuration")
    destination = f"{model.model_location}_uncalibrated"
    previous = existing.get("registered_model_name", "").strip()
    if previous and previous != destination:
        raise ValueError(f"Remove stale registered_model_name or set it to {destination}")
    train_args = model.model_extra_args["train"]
    # Legacy model_name widgets sometimes contain the data preparation prefix.
    legacy = existing.get("model_name", "").strip()
    prefix = "rfc" if legacy in ("", RFC_MODEL_NAME) else legacy
    values = {
        "ml_catalog": catalog,
        "ml_schema": existing.get("ml_schema", "").strip() or model.data_schema,
        "registered_model_name": destination,
        "table_prefix_name": existing.get("table_prefix_name")
        or train_args.get("table_prefix_name")
        or prefix,
    }
    # Explicit job values override metadata. Keep other defaults in the model configuration.
    for name, field in RFCTrainingConfig.model_fields.items():
        if name in values or name == "expected_raw_feature_count":
            continue
        default = train_args.get(name, field.default)
        if name == "training_action" and name not in existing:
            widgets.text(name, str(default))
        raw = str(existing.get(name, default)).strip()
        try:
            values[name] = raw if name == "training_action" else field.annotation(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid training parameter {name}.") from exc
    return RFCTrainingConfig(**values)


def configure_training_mlflow(config: RFCTrainingConfig) -> None:
    """Use Unity Catalog and explicit logging for the selected experiment.

    Args:
        config: Settings for the requested training run.
    """
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(config.mlflow_experiment)
    mlflow.autolog(disable=True)


# Evaluation and inference
def calculate_lift(
    labels: np.ndarray,
    probabilities: np.ndarray,
    percentile: int,
) -> float:
    """Calculate response-rate lift for a top-scored population percentage.

    Rows are ranked by probability in descending order using a stable sort.
    The selected population contains the requested percentage of rows,
    rounded up to the next whole row, with a minimum of one row.

    Lift is calculated as the mean target value in the selected population
    divided by the mean target value in the complete supplied population.

    Args:
        labels:
            Observed binary target values.
        probabilities:
            Probabilities used to rank observations.
        percentile:
            Percentage of the highest-scored population to include.

    Returns:
        Response-rate lift for the requested top-scored population.
    """
    top_count = max(
        1,
        int(np.ceil(len(labels) * percentile / 100.0)),
    )

    top_indices = np.argsort(
        -probabilities,
        kind="stable",
    )[:top_count]

    return float(np.mean(labels[top_indices]) / np.mean(labels))


def evaluate_model(
    labels: np.ndarray,
    raw_probabilities: np.ndarray,
    corrected_probabilities: np.ndarray,
) -> dict[str, float]:
    """Calculate the RFC evaluation metrics for supplied model probabilities.

    Raw probabilities are used for:
    - ROC-AUC;
    - PR-AUC;
    - precision, recall and F1 at a raw probability threshold of 0.5; and
    - lift at the top 1%, 5%, 10% and 20%.

    Corrected probabilities are used for:
    - Brier score; and
    - log loss.

    Corrected probabilities are clipped to [1e-15, 1 - 1e-15] for the
    log-loss calculation.

    Args:
        labels:
            Observed binary target values.
        raw_probabilities:
            Raw positive-class probabilities produced by the model.
        corrected_probabilities:
            Probabilities supplied for the corrected Brier and log-loss
            calculations.

    Returns:
        Dictionary containing the calculated RFC evaluation metrics.
    """
    raw_predictions = (raw_probabilities >= 0.5).astype(np.int8)

    return {
        "ROC-AUC": float(roc_auc_score(labels, raw_probabilities)),
        "PR-AUC": float(average_precision_score(labels, raw_probabilities)),
        "Precision @ raw 0.5": float(
            precision_score(
                labels,
                raw_predictions,
                zero_division=0,
            )
        ),
        "Recall @ raw 0.5": float(
            recall_score(
                labels,
                raw_predictions,
                zero_division=0,
            )
        ),
        "F1 @ raw 0.5": float(
            f1_score(
                labels,
                raw_predictions,
                zero_division=0,
            )
        ),
        "Lift @ Top 1%": calculate_lift(
            labels,
            raw_probabilities,
            1,
        ),
        "Lift @ Top 5%": calculate_lift(
            labels,
            raw_probabilities,
            5,
        ),
        "Lift @ Top 10%": calculate_lift(
            labels,
            raw_probabilities,
            10,
        ),
        "Lift @ Top 20%": calculate_lift(
            labels,
            raw_probabilities,
            20,
        ),
        "Corrected Brier": float(
            brier_score_loss(
                labels,
                corrected_probabilities,
            )
        ),
        "Corrected Log Loss": float(
            log_loss(
                labels,
                np.clip(
                    corrected_probabilities,
                    1e-15,
                    1.0 - 1e-15,
                ),
                labels=[0, 1],
            )
        ),
    }


def apply_stage1_prior_correction(
    raw_probabilities: np.ndarray,
    negative_sampling_rate: float,
) -> np.ndarray:
    """Restore population odds after retaining a fraction of Train negatives.

    Args:
        raw_probabilities: XGBoost probabilities from the sampled population.
        negative_sampling_rate: Fraction of negative policies retained.

    Returns:
        Corrected Stage 1 probabilities before isotonic calibration.
    """
    probabilities = np.asarray(raw_probabilities, dtype=np.float64)
    return (
        negative_sampling_rate
        * probabilities
        / (1.0 - probabilities + negative_sampling_rate * probabilities)
    )


class RFCFinalPyFuncModel(mlflow.pyfunc.PythonModel):
    """MLflow PyFunc model implementing the RFC inference probability pipeline.

    The model packages the fitted preprocessing/model pipeline together with
    the feature definitions and probability-processing components required
    by predict().
    """

    def __init__(
        self,
        pipeline: Pipeline,
        selected_features: list[str],
        numeric_features: list[str],
        binary_features: list[str],
        negative_sampling_rate: float,
    ) -> None:
        """Initialise the RFC inference model.

        Args:
            pipeline:
                Fitted pipeline used to generate positive-class probabilities.
            selected_features:
                Ordered features required by the fitted pipeline.
            numeric_features:
                Features converted to numeric float64 values before
                prediction.
            binary_features:
                Features eligible for Y/N conversion when their input dtype
                is object.
            negative_sampling_rate:
                Rate used by the Stage 1 probability correction.
        """
        self.pipeline = pipeline
        self.selected_features = selected_features
        self.numeric_features = numeric_features
        self.binary_features = binary_features
        self.negative_sampling_rate = negative_sampling_rate

    def _prepare_inputs(
        self,
        model_input: pd.DataFrame,
    ) -> pd.DataFrame:
        """Validate and prepare a Pandas inference request.

        Input must be a Pandas DataFrame containing every feature listed in
        selected_features. Additional input columns are excluded, and the
        retained columns are ordered according to selected_features.

        Object-typed configured binary features are normalised by trimming
        whitespace, converting to uppercase, and mapping Y to 1.0 and N to
        0.0.

        Configured numeric features are converted with pd.to_numeric using
        errors="coerce" and stored as float64.


        Args:
            model_input:
                Pandas DataFrame containing the inference observations.

        Returns:
            Prepared Pandas DataFrame containing the selected features in
            their configured order.

        Raises:
            TypeError:
                If model_input is not a Pandas DataFrame.
            ValueError:
                If one or more selected features are missing from model_input.
        """
        if not isinstance(model_input, pd.DataFrame):
            raise TypeError("RFC model input must be a pandas DataFrame.")

        missing_features = sorted(set(self.selected_features) - set(model_input.columns))
        if missing_features:
            raise ValueError("Missing required RFC features: " f"{missing_features}")

        prepared_input = model_input.loc[
            :,
            self.selected_features,
        ].copy()

        # Convert string-typed configured binary features from Y/N values.
        for column in self.binary_features:
            if column in prepared_input.columns and (
                prepared_input[column].dtype == "object"
                or pd.api.types.is_string_dtype(prepared_input[column].dtype)
            ):
                normalised_value = prepared_input[column].astype("string").str.strip().str.upper()
                prepared_input[column] = normalised_value.map(
                    {
                        "Y": 1.0,
                        "N": 0.0,
                    }
                )

        # Convert configured numeric features to float64. Values that cannot
        # be converted are represented as NaN.
        for column in self.numeric_features:
            prepared_input[column] = pd.to_numeric(
                prepared_input[column],
                errors="coerce",
            ).astype("float64")

        # Recalculate the missing-value indicator when it is included in the
        # selected inference features.
        return prepared_input

    def predict(
        self,
        context: mlflow.pyfunc.PythonModelContext,
        model_input: pd.DataFrame,
        params: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Generate raw, Stage 1 and final probabilities.

        The fitted pipeline first generates the positive-class raw
        probability. Stage 1 probabilities are then calculated using
        negative_sampling_rate.

        The final probability equals the Stage 1 corrected probability.

        Args:
            context:
                MLflow PyFunc prediction context. It is accepted by the
                PyFunc interface and is not referenced by this implementation.
            model_input:
                Pandas DataFrame containing inference observations.
            params:
                Optional MLflow prediction parameters. They are accepted by
                the method signature and are not referenced by this
                implementation.

        Returns:
            Pandas DataFrame containing:
            - raw_probability: positive-class probability returned by the
              fitted pipeline;
            - stage1_probability: raw probability after applying the Stage 1
              correction; and
            - probability: Stage 1 corrected probability.
        """
        prepared_input = self._prepare_inputs(model_input)

        raw_probability = self.pipeline.predict_proba(prepared_input)[:, 1]

        stage1_probability = apply_stage1_prior_correction(raw_probability, self.negative_sampling_rate)

        final_probability = stage1_probability

        return pd.DataFrame(
            {
                "raw_probability": raw_probability,
                "stage1_probability": stage1_probability,
                "probability": final_probability,
            }
        )


REQUIRED_SPLIT_COLUMNS = {
    "policy_id",
    "effective_dttm",
    "target",
}

# Minimum fields required to reconcile persisted splits to the manifest:
#   policy_id               - unique policy identifier
#   dataset                 - assigned modelling split
#   selected_effective_dttm - authoritative selected observation timestamp
#   policy_target           - authoritative policy-level binary target
REQUIRED_MANIFEST_COLUMNS = {
    "policy_id",
    "dataset",
    "selected_effective_dttm",
    "policy_target",
}


# Validation functions


def audit_split(
    dataset_name: str,
    dataset_df: DataFrame,
) -> dict[str, Any]:
    """Validate the integrity contract for one persisted modelling split.

    The audit verifies that the split:

    - contains all columns required for integrity validation;
    - contains exactly one row per policy;
    - contains no null policy IDs;
    - contains only binary target values (0 or 1); and
    - contains both positive and negative observations.

    It also records row and policy counts, target distribution, prevalence,
    and effective-date coverage for validation evidence.

    Args:
        dataset_name:
            Logical name of the modelling split, such as "train",
            "validation", or "test".
        dataset_df:
            Persisted Spark DataFrame representing the modelling split.

    Returns:
        Dictionary containing the dataset name and calculated integrity
        evidence.

    Raises:
        ValueError:
            If required validation columns are missing or the split violates
            the unique-policy, policy-ID, or target integrity contract.
    """
    missing_columns = sorted((REQUIRED_SPLIT_COLUMNS | set(SELECTED_FEATURES)) - set(dataset_df.columns))
    if missing_columns:
        raise ValueError(f"{dataset_name} is missing required columns: {missing_columns}")

    audit_row = dataset_df.agg(
        F.count("*").alias("row_count"),
        F.countDistinct("policy_id").alias("policy_count"),
        F.sum(F.when(F.col("target") == 1, 1).otherwise(0)).alias("positive_count"),
        F.sum(F.when(F.col("target") == 0, 1).otherwise(0)).alias("negative_count"),
        F.sum(F.when(F.col("policy_id").isNull(), 1).otherwise(0)).alias("null_policy_count"),
        F.sum(
            F.when(
                F.col("target").isNull() | ~F.col("target").isin(0, 1),
                1,
            ).otherwise(0)
        ).alias("invalid_target_count"),
        F.count("effective_dttm").alias("dated_rows"),
        F.min("effective_dttm").alias("min_effective_dttm"),
        F.max("effective_dttm").alias("max_effective_dttm"),
    ).first()

    audit = audit_row.asDict()
    if audit["row_count"] == 0:
        raise ValueError(f"{dataset_name} is empty.")

    audit["prevalence"] = audit["positive_count"] / audit["row_count"]

    if audit["row_count"] != audit["policy_count"]:
        raise ValueError(
            f"{dataset_name} violates the unique-policy contract: "
            f"rows={audit['row_count']:,}, "
            f"policies={audit['policy_count']:,}."
        )
    if audit.pop("dated_rows") != audit["row_count"]:
        raise ValueError(f"{dataset_name} contains missing snapshot timestamps.")
    if audit["invalid_target_count"] != 0:
        raise ValueError(f"{dataset_name} contains invalid target values.")
    if audit["positive_count"] <= 0:
        raise ValueError(f"{dataset_name} contains no positive observations.")
    if audit["negative_count"] <= 0:
        raise ValueError(f"{dataset_name} contains no negative observations.")

    audit["min_effective_dttm"] = str(audit["min_effective_dttm"])
    audit["max_effective_dttm"] = str(audit["max_effective_dttm"])

    return {
        "dataset": dataset_name,
        **audit,
    }


def reconcile_split_to_manifest(split_name: str, split_df: DataFrame, manifest: DataFrame) -> dict:
    """Reconcile membership, labels and selected snapshots with one join per split.

    Args:
        split_name: Manifest assignment to reconcile.
        split_df: Unique-policy modelling population.
        manifest: Verified policy-to-split assignments.

    Returns:
        Aggregate discrepancies retained in the Stage 1 lineage artifacts.

    Raises:
        ValueError: If a policy, selected timestamp or outcome differs.
    """
    actual = split_df.select("policy_id", "effective_dttm", "target")
    expected = manifest.filter(F.col("dataset") == split_name).select(
        "policy_id", "selected_effective_dttm", "policy_target"
    )
    # Source timestamps and manifest assignments have already passed null checks.
    both = F.col("effective_dttm").isNotNull() & F.col("selected_effective_dttm").isNotNull()
    mismatch = (F.col("effective_dttm") != F.col("selected_effective_dttm")) | ~F.col("target").eqNullSafe(
        F.col("policy_target")
    )
    counts = (
        actual.join(expected, "policy_id", "full")
        .agg(
            F.count(F.when(F.col("effective_dttm").isNull(), 1)).alias("missing_from_split"),
            F.count(F.when(F.col("selected_effective_dttm").isNull(), 1)).alias("missing_from_manifest"),
            F.count(F.when(both & mismatch, 1)).alias("snapshot_or_target_mismatch"),
        )
        .first()
        .asDict()
    )
    if any(counts.values()):
        raise ValueError(f"{split_name} differs from its manifest: {counts}")
    return {"dataset": split_name, **counts}


class Populations(NamedTuple):
    """Persisted modelling splits, their assignment manifest and source names."""

    train: DataFrame
    validation: DataFrame
    test: DataFrame
    manifest: DataFrame
    tables: dict[str, str]


class FeatureGroups(NamedTuple):
    """Train-derived feature groups in the fitted encoder order."""

    binary: list[str]
    categorical: list[str]
    numeric: list[str]


class DevelopmentData(NamedTuple):
    """Train and Validation matrices and collection evidence."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    X_validation: pd.DataFrame
    y_validation: np.ndarray
    evidence: dict


class Selection(NamedTuple):
    """Refit winning pipeline, fitted tree count and Validation evidence."""

    pipeline: Pipeline
    parameters: dict
    rounds: int
    best_score: float
    metrics: dict
    validation_encoded: Any


def load_populations(spark: Any, config: RFCTrainingConfig) -> Populations:
    """Load the batch-specific modelling populations and assignment manifest.

    Args:
        spark: Active Spark session.
        config: Validated source table settings.

    Returns:
        Lazy Spark frames and the exact table names used for lineage.
    """
    tables = {
        "train": config.train_table,
        "validation": config.validation_table,
        "test": config.test_table,
        "manifest": config.manifest_table,
    }

    # These persisted tables are the authoritative modelling populations.
    train_full_df = spark.table(config.train_table)
    validation_full_df = spark.table(config.validation_table)
    test_full_df = spark.table(config.test_table)

    # The manifest is the authoritative record of policy assignment, selected
    # observation date and policy-level target.
    manifest_df = spark.table(config.manifest_table)
    return Populations(train_full_df, validation_full_df, test_full_df, manifest_df, tables)


def validate_populations(data: Populations) -> dict:
    """Verify one authoritative assignment per policy across the three splits.

    Args:
        data: Persisted populations and their original assignment manifest.

    Returns:
        Split counts, isolation evidence and reconciliation results.
    """
    train_full_df, validation_full_df, test_full_df, manifest_df, _ = data
    missing_manifest_columns = sorted(REQUIRED_MANIFEST_COLUMNS - set(manifest_df.columns))
    if missing_manifest_columns:
        raise ValueError(f"Manifest is missing required columns: {missing_manifest_columns}")

    splits = {"train": train_full_df, "validation": validation_full_df, "test": test_full_df}
    # A single, complete manifest assignment plus exact split membership proves isolation.
    bad = (
        F.col("dataset").isNull()
        | ~F.col("dataset").isin(*splits)
        | F.col("selected_effective_dttm").isNull()
    )
    stats = manifest_df.agg(F.count("*"), F.countDistinct("policy_id"), F.count(F.when(bad, 1))).first()
    if stats[0] != stats[1] or stats[2]:
        raise ValueError("Invalid manifest assignment, missing key or repeated policy.")
    audits = {role: audit_split(role, frame) for role, frame in splits.items()}
    checks = {role: reconcile_split_to_manifest(role, frame, manifest_df) for role, frame in splits.items()}
    # Preserve the overlap evidence format without three additional pairwise joins.
    from itertools import combinations

    isolation = [
        {
            "split_pair": f"{left}/{right}",
            "overlap_count": 0,
            "basis": "unique manifest with exact split reconciliation",
        }
        for left, right in combinations(splits, 2)
    ]
    return {"split_audit": audits, "policy_overlap": isolation, "manifest_reconciliation": checks}


RFC_EXCLUDE_COLUMNS = [
    "policy_id",
    "effective_dttm",
    "target",
    "target_first_event_date",
    "target_first_source",
    "days_from_snapshot_to_first_event",
    "policy_latest_coverchange_date",
    "policy_package_code_prev",
    "policy_package_code",
    "policy_package_cd",
    "policy_package_name_prev",
    "policy_package_name",
    "policy_package_dsc",
    "blr_first_login_date",
    "top3_lifetime_last_order_date",
    "blr_recent_event_date",
    "top1_lifetime_last_order_date",
    "top2_lifetime_last_order_date",
    "policy_date_paid_to",
    "policy_latest_coverchange_dtls",
    "policy_last_payment_date",
    "top1_24m_last_order_date",
    "top3_24m_last_order_date",
    "top2_24m_last_order_date",
    "policy_latest_call_date",
    "policy_is_hi_suspension_fh_start_date",
    "policy_is_hi_suspension_fh_end_date",
    "policy_future_org_id",
    "policy_future_org_name",
    "policy_future_org_discount_per",
    "policy_overseas_type",
    "policy_hosp_prod_desc",
    "policy_is_ancl_prod_desc",
    "policy_member_financial_status",
    "policy_portfolio_dsc",
    "policy_ambulance_product_id",
    "policy_ambulance_product_rank",
    "policy_fund_no",
    "state",
    "MEMBERSHIP_STATUS_SUSPENDED",
    "policy_ancillary_product_id",
    "policy_extras_product_id",
    "policy_hospital_product_id",
    "policy_national_pharmacy_product_id",
    "policy_pharmacy_product_id",
    "policy_future_org_from_date",
    "policy_future_org_to_date",
    "policy_ancillary_product_id_prev",
    "policy_hospital_product_id_prev",
    "policy_national_pharm_product_id_prev",
]


RFC_HIGH_CARDINALITY_COLUMNS = [
    "blr_recent_order_item",
    "policy_latest_call_app_tag",
    "top1_24m_order_item",
    "top1_lifetime_order_item",
    "top2_24m_order_item",
    "top2_lifetime_order_item",
    "top3_24m_order_item",
    "top3_lifetime_order_item",
]


RFC_NUMERIC_STRING_COLUMNS = [
    "policy_org_discount_per",
]


RFC_ADDITIONAL_BINARY_COLUMNS = [
    "Hosp_group_OverseasHospitalOnsale",
]


RFC_EXCLUDED_PRODUCT_ID_COLUMNS = [
    "policy_national_pharmacy_product_id",
    "policy_pharmacy_product_id",
]


RFC_RAW_DATE_COLUMNS = [
    "policy_org_from_date",
    "policy_org_to_date",
]


SELECTED_FEATURES = [
    "policy_premium_paid_cy_q3",
    "policy_premium_paid_cy",
    "policy_premium_paid_cy_q2",
    "policy_latest_coverchange_days_since",
    "mybupa_login_cnt_12_month",
    "policy_family_type",
    "ieo_decile_2021",
    "irsad_decile_2021",
    "policy_premium_paid_cy_q1",
    "adult_age_min",
    "policy_annual_base_rate_amt",
    "TENURE_DAYS",
    "policy_hospital_product_rank",
    "web_cnt_12_month",
    "policy_extras_product_rank",
    "policy_premium_paid_py_q4",
    "TENURE_MONTHS",
    "call_cover_review_cnt_12_month",
    "without_contributor_adult_age_min",
    "female_adult_age_min",
    "ier_decile_2021",
    "policy_is_hosp_prod_excess_amt",
    "policy_org_discount_per",
    "without_contributor_adult_age_max",
    "policy_is_hosp_prod_rank",
    "policy_premium_paid_py",
    "policy_org_days_til_end",
    "web_cnt_1_month",
    "policy_is_scheduled_payment",
    "female_adult_age_max",
    "call_customer_service_cnt_12_month",
    "policy_anc_avg_outofpocket_per_claim_24_month",
    "policy_max_prev_anc_benefit_24_month",
    "mybupa_login_cnt_9_month",
    "policy_is_ancl_prod_rank",
    "avg_age",
    "adult_age_max",
    "policy_total_prev_anc_outofpocket_24_month",
    "policy_blua_oda_claim_limit_cy",
    "blr_lifetime_tenure_days_max",
    "male_adult_age_min",
    "child_age_max",
    "policy_total_talk_time_per_call_12m",
    "male_adult_age_max",
    "min_age",
    "policy_min_prev_hos_benefit_36_month",
    "policy_anc_avg_outofpocket_per_claim_12_month",
    "person_location_state",
    "policy_total_prev_anc_outofpocket_6_month",
    "policy_latest_payment_method",
    "policy_min_prev_anc_outofpocket_24_month",
    "policy_is_hosp_prod_market_seg",
    "policy_total_prev_anc_outofpocket_12_month",
    "policy_lifestage_sub_segment",
    "policy_total_prev_hos_days_60_month",
    "policy_is_ancl_prod_market_seg",
    "policy_anc_outofpocket_to_spend_ratio_6_month",
    "policy_org_sub_type",
    "child_age_min",
    "policy_call_leg_talk_time_other_12m",
    "policy_is_hosp_prod_off_sale",
    "Ancl_group_RetailAncillaryOffsale",
    "policy_is_mbr_type_cvr_type",
    "retail_visit_cnt_12_month",
    "policy_anc_outofpocket_to_benefit_ratio_24_month",
    "policy_min_prev_med_benefit_24_month",
    "blr_lifetime_tenure_days_sum",
    "mybupa_login_cnt_1_month",
    "policy_count_of_dependents_over_18",
    "policy_call_leg_talk_time_customer_service_12m",
    "policy_lifestage_segment",
    "policy_anc_outofpocket_to_spend_ratio_24_month",
    "months_to_end_of_fy",
    "web_cnt_3_month",
    "policy_payment_arrangement",
    "days_to_min_lhc_person_expiry_date",
    "policy_anc_outofpocket_to_benefit_ratio_12_month",
    "irsd_decile_2021",
    "policy_total_prev_hos_days_36_month",
    "policy_avg_prev_hos_days_60_month",
    "blr_lifetime_tenure_days_avg",
    "policy_med_outofpocket_to_benefit_ratio_36_month",
    "policy_min_prev_med_benefit_12_month",
    "days_to_max_lhc_person_expiry_date",
    "policy_count_of_persons_covered",
    "months_to_rate_rise",
    "policy_call_leg_talk_time_customer_service_6m",
    "policy_avg_prev_med_outofpocket_36_month",
    "policy_total_prev_hos_days_12_month",
    "policy_avg_prev_med_service_60_month",
    "policy_anc_outofpocket_to_spend_ratio_12_month",
    "policy_min_prev_hos_benefit_12_month",
    "policy_avg_prev_anc_outofpocket_24_month",
    "policy_total_prev_med_outofpocket_24_month",
    "policy_fund_number",
    "sales_channel_name",
    "call_cover_review_cnt_6_month",
    "web_cnt_6_month",
    "policy_hos_avg_days_per_claim_6_month",
    "mybupa_login_cnt_6_month",
    "policy_cover_type",
    "policy_call_leg_talk_time_customer_service_3m",
    "call_cover_review_cnt_1_month",
    "policy_total_prev_hos_days_24_month",
    "policy_call_leg_count_other_12m",
    "Hosp_group_CorporateHospitalOffsale",
    "policy_is_ddd_in_past_3_months",
    "policy_med_outofpocket_to_spend_ratio_6_month",
    "policy_is_hosp_prod_tier",
    "policy_max_prev_hos_days_60_month",
    "policy_family_type_code",
    "policy_is_ancl_prod_off_sale",
    "policy_lifestage_segment_group",
    "policy_med_outofpocket_to_benefit_ratio_12_month",
    "policy_is_hosp_prod_copay",
    "call_cover_review_cnt_3_month",
    "avg_lhc_person",
    "policy_call_leg_talk_time_customer_service_1m",
    "messaging_cnt_12_month",
    "policy_max_prev_hos_days_36_month",
    "policy_call_leg_talk_time_other_3m",
    "policy_avg_prev_med_outofpocket_12_month",
    "policy_latest_coverchange_1yr",
    "female_adult_cnt",
    "policy_max_prev_med_outofpocket_12_month",
    "policy_is_ancl_prod_srv_sel",
    "policy_total_talk_time_per_call_1m",
    "policy_call_leg_hold_time_other_6m",
    "policy_count_of_dependents",
    "policy_total_prev_med_episodes_12_month",
    "policy_org_retention_offer",
    "policy_max_prev_hos_days_12_month",
    "blr_lifetime_tenure_days_min",
    "min_lhc_person",
    "policy_avg_prev_anc_outofpocket_12_month",
    "policy_latest_coverchange_6mths",
    "policy_total_legs_12m",
    "Ancl_group_RetailAncillaryOnsale",
    "call_retention_cnt_12_month",
    "policy_total_calls_12m",
]


def resolve_features(train_full_df: DataFrame, config: RFCTrainingConfig) -> FeatureGroups:
    """Determine the encoding of the frozen input list from Train alone.

    Args:
        train_full_df: Complete Train population before negative sampling.
        config: Expected feature count and execution settings.

    Returns:
        Binary indicators and ordered categorical and numeric preprocessing definitions.
    """
    schema_types = {field.name: field.dataType for field in train_full_df.schema.fields}

    # Selected feature validation

    if len(SELECTED_FEATURES) != config.expected_raw_feature_count:
        raise ValueError(
            f"Expected {config.expected_raw_feature_count} selected features, "
            f"found {len(SELECTED_FEATURES)}."
        )

    if len(SELECTED_FEATURES) != len(set(SELECTED_FEATURES)):
        raise ValueError("Selected feature list contains duplicate names.")

    missing_selected_features = sorted(set(SELECTED_FEATURES) - set(train_full_df.columns))
    if missing_selected_features:
        raise ValueError(f"Selected features are missing from Train: {missing_selected_features}")

    # Feature type classification

    # Profile only selected columns. Unrelated source fields cannot change the encoder.
    excluded = set(SELECTED_FEATURES).intersection(RFC_EXCLUDE_COLUMNS)
    if excluded:
        raise ValueError(f"Excluded features in the model contract: {sorted(excluded)}")
    categorical_columns = [c for c in SELECTED_FEATURES if isinstance(schema_types[c], StringType)]
    numeric_columns = [c for c in SELECTED_FEATURES if isinstance(schema_types[c], NumericType)]
    unsupported = set(SELECTED_FEATURES) - set(categorical_columns + numeric_columns)
    if unsupported:
        raise TypeError(f"Unsupported selected feature types: {sorted(unsupported)}")

    binary_profile_expressions = []

    for column in categorical_columns:
        normalised_value = F.upper(F.trim(F.col(column)))

        binary_profile_expressions.extend(
            [
                F.max(
                    F.when(
                        normalised_value.isNotNull() & ~normalised_value.isin("Y", "N"),
                        1,
                    ).otherwise(0)
                ).alias(f"{column}__has_other"),
                F.max(F.when(normalised_value == "Y", 1).otherwise(0)).alias(f"{column}__has_y"),
                F.max(F.when(normalised_value == "N", 1).otherwise(0)).alias(f"{column}__has_n"),
            ]
        )

    binary_profile = (
        train_full_df.agg(*binary_profile_expressions).first().asDict()
        if binary_profile_expressions
        else {}
    )

    # A profiled string column is a binary candidate when Train contains no
    # non-null values outside Y/N and contains at least one Y or N value.
    binary_candidate_columns = [
        column
        for column in categorical_columns
        if binary_profile.get(f"{column}__has_other", 0) == 0
        and (
            binary_profile.get(f"{column}__has_y", 0) == 1 or binary_profile.get(f"{column}__has_n", 0) == 1
        )
    ]

    # Binary columns consist of the Train-profiled binary candidates plus
    # configured additional binary columns that are categorical in Train.
    binary_columns = sorted(
        set(binary_candidate_columns) | (set(RFC_ADDITIONAL_BINARY_COLUMNS) & set(categorical_columns))
    )

    # Active feature groups

    # One-hot columns are categorical columns not assigned to the binary,
    # high-cardinality or numeric-string groups.
    onehot_columns = sorted(
        set(categorical_columns)
        - set(binary_columns)
        - set(RFC_HIGH_CARDINALITY_COLUMNS)
        - set(RFC_NUMERIC_STRING_COLUMNS)
    )

    # Numeric model columns combine schema-derived numeric columns with configured
    # numeric-string columns, excluding the configured product-ID and raw-date
    # columns.
    numeric_model_columns = sorted(
        (set(numeric_columns) | set(RFC_NUMERIC_STRING_COLUMNS))
        - set(RFC_EXCLUDED_PRODUCT_ID_COLUMNS)
        - set(RFC_RAW_DATE_COLUMNS)
    )

    numeric = binary_columns + [c for c in numeric_model_columns if c in SELECTED_FEATURES]
    active = onehot_columns + numeric
    if len(active) != len(SELECTED_FEATURES) or set(active) != set(SELECTED_FEATURES):
        raise ValueError("Every selected feature must belong to exactly one encoder group.")
    print(f"Ordered features: {len(active)} ({len(onehot_columns)} categorical, {len(numeric)} numeric)")
    return FeatureGroups(binary_columns, onehot_columns, numeric)


def sample_train(
    train_full_df: DataFrame, config: RFCTrainingConfig, train_audit: dict
) -> tuple[DataFrame, dict]:
    """Keep every positive and the exact seeded sample of negative policies.

    Args:
        train_full_df: Complete unique-policy Train population.
        config: Negative retention percentage and sampling seed.
        train_audit: Verified Train class counts from the split audit.

    Returns:
        Persisted sample and observed class counts. The caller releases the cache.
    """
    train_positive_df = train_full_df.filter(F.col("target") == 1)
    train_negative_df = train_full_df.filter(F.col("target") == 0)
    full_positive_count = train_audit["positive_count"]
    full_negative_count = train_audit["negative_count"]

    # Calculate the number of negative observations required by the configured
    # negative sampling rate.
    required_negative_count = int(round(full_negative_count * config.negative_sampling_rate))
    if required_negative_count <= 0:
        raise ValueError(
            "Negative sampling produced zero training negatives; "
            "the training population must retain both target classes."
        )

    # Negative sampling

    # Rank negative observations using a hash derived from policy_id and the
    # configured random seed, with policy_id providing the secondary ordering.
    # Retain the first required_negative_count observations from that ordering.
    sampled_negative_df = (
        train_negative_df.withColumn(
            "_sampling_hash",
            F.xxhash64(
                "policy_id",
                F.lit(config.random_seed),
            ),
        )
        .orderBy(
            "_sampling_hash",
            "policy_id",
        )
        .limit(required_negative_count)
        .drop("_sampling_hash")
    )

    # Training population construction and validation

    # Persist only the fields required by the model so the sampled sort runs once.
    sample = (
        train_positive_df.unionByName(sampled_negative_df)
        .select("policy_id", "target", *SELECTED_FEATURES)
        .persist()
    )
    try:
        totals = {int(r.target): int(r["count"]) for r in sample.groupBy("target").count().collect()}
        if totals != {1: full_positive_count, 0: required_negative_count}:
            raise ValueError("Sampled Train counts differ from the approved retention rule.")
    except Exception:
        sample.unpersist()
        raise
    evidence = dict(
        negative_sample_pct=config.negative_sample_pct,
        negative_sampling_rate=config.negative_sampling_rate,
        full_positive_count=full_positive_count,
        full_negative_count=full_negative_count,
        training_positive_count=totals[1],
        training_negative_count=totals[0],
        training_row_count=sum(totals.values()),
    )
    return sample, evidence


def calculate_total_gain(
    classifier: XGBClassifier,
    feature_mapping: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate XGBoost total gain by encoded and originating feature.

    XGBoost total gain is retrieved from the fitted classifier and mapped to
    encoded features using their encoded index. Encoded features with no
    returned total-gain value are assigned 0.0.

    Encoded gain is then aggregated by business_feature to produce one total
    gain value for each originating feature represented in the mapping.

    Args:
        classifier:
            Fitted XGBClassifier from which total-gain values are retrieved.
        feature_mapping:
            Encoded-to-originating feature mapping produced by
            build_encoded_feature_mapping().

    Returns:
        A tuple containing:
        - encoded_gain: total gain for each encoded feature, sorted from
          highest to lowest total gain;
        - business_gain: summed total gain for each originating feature,
          sorted from highest to lowest total gain.

    Raises:
        RuntimeError:
            If total gain is not preserved when encoded-feature gain is
            aggregated by originating feature.
    """
    gain_map = classifier.get_booster().get_score(importance_type="total_gain")

    encoded_gain = feature_mapping.copy()
    encoded_gain["total_gain"] = encoded_gain["encoded_index"].map(
        lambda index: float(gain_map.get(f"f{index}", 0.0))
    )

    encoded_gain = encoded_gain.sort_values(
        "total_gain",
        ascending=False,
    ).reset_index(drop=True)

    business_gain = (
        encoded_gain.groupby(
            "business_feature",
            as_index=False,
        )["total_gain"]
        .sum()
        .sort_values(
            "total_gain",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    if not np.isclose(
        encoded_gain["total_gain"].sum(),
        business_gain["total_gain"].sum(),
    ):
        raise RuntimeError("Aggregating encoded-feature gain changed the total gain.")

    return encoded_gain, business_gain


class RFCTrainer:
    """Run-scoped operations using the same validated inputs for all three splits."""

    def __init__(self, config: RFCTrainingConfig, features: FeatureGroups) -> None:
        """Bind one training execution to its immutable settings and feature groups.

        Args:
            config: Validated job settings.
            features: Ordered preprocessing groups derived from Train only.
        """
        self.config = config
        self.features = features

    def correct(self, raw: np.ndarray) -> np.ndarray:
        """Apply the negative retention correction exactly once.

        Args:
            raw: Uncorrected XGBoost probabilities.

        Returns:
            Population-adjusted probabilities.
        """
        return apply_stage1_prior_correction(raw, self.config.negative_sampling_rate)

    def prepare_rfc_features(self, dataset_df: DataFrame) -> DataFrame:
        """Apply the RFC Spark-level feature conversions to a dataset.

        Args:
            dataset_df: One policy batch with the selected source fields.

        Returns:
            Numeric binary indicators and a parsed organisation discount.
        """
        # Fit and scoring both convert Y/N only for numeric binary indicators.
        expressions = []
        for column in self.features.binary:
            flag = F.upper(F.trim(F.col(column)))
            expressions.append(F.when(flag == "Y", 1.0).when(flag == "N", 0.0).alias(column))
        overrides = dict(zip(self.features.binary, expressions))
        overrides["policy_org_discount_per"] = F.expr("try_cast(policy_org_discount_per AS DOUBLE)")
        prepared_df = dataset_df.withColumns(overrides)
        return prepared_df

    # sklearn preprocessing definition

    def build_preprocessor(self) -> ColumnTransformer:
        """Build the unfitted sklearn preprocessor for selected RFC features.

        Selected categorical features are one-hot encoded. Unknown categories
        encountered during transformation are ignored.

        Selected numeric features are passed through unchanged by the
        ColumnTransformer. Columns not assigned to either selected feature group
        are dropped.

        Returns:
            Unfitted ColumnTransformer configured for the selected categorical
            and numeric feature groups.
        """
        return ColumnTransformer(
            transformers=[
                (
                    "categorical",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=True,
                    ),
                    self.features.categorical,
                ),
                (
                    "numeric",
                    "passthrough",
                    self.features.numeric,
                ),
            ],
            remainder="drop",
            sparse_threshold=0.3,
        )

    def prepare_pandas_batch(
        self,
        dataset_df: DataFrame,
        feature_columns: Sequence[str],
    ) -> tuple[pd.DataFrame, np.ndarray]:
        """Convert one prepared Spark batch to Pandas features and NumPy labels.

        The existing RFC Spark-level feature conversions are applied before the
        requested features and target are selected.

        Spark DecimalType columns in the selected data are cast to double before
        conversion to Pandas. Columns included in self.features.numeric are
        then converted to numeric float32 values in Pandas, with values that
        cannot be converted represented as NaN.

        Args:
            dataset_df:
                Spark DataFrame containing one modelling-data batch.
            feature_columns:
                Ordered feature columns to include in the returned Pandas
                DataFrame.

        Returns:
            A tuple containing:
            - Pandas DataFrame with the requested feature columns.
            - NumPy array containing target values as int8.
        """
        prepared_df = self.prepare_rfc_features(dataset_df).select(
            *feature_columns,
            "target",
        )

        # Cast selected Spark decimal columns to double before Pandas conversion.
        decimal_columns = [
            field.name for field in prepared_df.schema.fields if isinstance(field.dataType, DecimalType)
        ]

        if decimal_columns:
            prepared_df = prepared_df.select(
                *[
                    (
                        F.col(column).cast("double").alias(column)
                        if column in decimal_columns
                        else F.col(column)
                    )
                    for column in prepared_df.columns
                ]
            )

        batch_pdf = prepared_df.toPandas()

        X_batch = batch_pdf[list(feature_columns)].copy()
        y_batch = batch_pdf["target"].to_numpy(dtype=np.int8)

        # Convert selected numeric preprocessing columns present in this batch
        # to float32. Values that cannot be parsed as numeric become NaN.
        for column in self.features.numeric:
            if column in X_batch.columns:
                X_batch[column] = pd.to_numeric(
                    X_batch[column],
                    errors="coerce",
                ).astype(np.float32)

        return X_batch, y_batch

    def collect_modelling_dataset(
        self,
        dataset_df: DataFrame,
        dataset_name: str,
        feature_columns: Sequence[str],
        batch_count: int,
        expected_row_count: int,
    ) -> tuple[pd.DataFrame, np.ndarray, dict[str, float]]:
        """Collect one complete Spark modelling dataset in policy-based batches.

        Rows are assigned to collection batches by applying xxhash64 to policy_id
        and self.config.random_seed, then applying positive modulo using batch_count.
        Each batch is converted independently through self.prepare_pandas_batch().

        All collected feature batches are concatenated into one Pandas DataFrame,
        and all label batches are concatenated into one NumPy array.

        The completed collection is validated against the source row count,
        requested feature-column order and expected binary target values.

        Args:
            dataset_df:
                Spark DataFrame containing the modelling dataset to collect.
            dataset_name:
                Name used to identify the dataset in batch progress output.
            feature_columns:
                Ordered feature columns to collect.
            expected_row_count: Population size from the split or sample audit.
            batch_count:
                Number of collection batches used to partition the Spark dataset.

        Returns:
            A tuple containing:
            - complete Pandas feature DataFrame;
            - complete NumPy target array; and
            - collection evidence containing row count, feature-column count,
              elapsed collection time and Pandas/NumPy memory size.
        """
        started = time.perf_counter()
        # Reuse audited counts rather than scanning the input again.

        # Assign each row to one of batch_count collection batches using policy_id
        # and the configured random seed.
        batched_df = dataset_df.withColumn(
            "_collection_batch",
            F.pmod(
                F.xxhash64(
                    "policy_id",
                    F.lit(self.config.random_seed),
                ),
                F.lit(batch_count),
            ),
        )

        feature_parts: list[pd.DataFrame] = []
        label_parts: list[np.ndarray] = []

        for batch_id in range(batch_count):
            X_part, y_part = self.prepare_pandas_batch(
                batched_df.filter(F.col("_collection_batch") == batch_id),
                feature_columns,
            )

            feature_parts.append(X_part)
            label_parts.append(y_part)

            print(f"{dataset_name} batch {batch_id + 1}/" f"{batch_count}: {len(y_part):,} rows")

        X_dataset = pd.concat(
            feature_parts,
            ignore_index=True,
        )
        y_dataset = np.concatenate(label_parts)

        del feature_parts, label_parts
        gc.collect()

        # Confirm that collection preserved the complete source population,
        # requested feature order and binary target values.
        if len(X_dataset) != len(y_dataset) or len(y_dataset) != expected_row_count:
            raise RuntimeError(
                f"{dataset_name} collection row count mismatch: "
                f"features={len(X_dataset):,}, labels={len(y_dataset):,}, "
                f"expected={expected_row_count:,}."
            )
        if list(X_dataset.columns) != list(feature_columns):
            raise RuntimeError(f"{dataset_name} collection feature order mismatch.")
        if set(np.unique(y_dataset)) != {0, 1}:
            raise RuntimeError(f"{dataset_name} collection must contain both target classes.")

        # Collection evidence records the resulting dataset dimensions,
        # collection duration and in-memory Pandas/NumPy representation size.
        evidence = {
            "row_count": float(expected_row_count),
            "column_count": float(len(feature_columns)),
            "collection_minutes": (time.perf_counter() - started) / 60.0,
            "pandas_memory_mb": float(
                (
                    X_dataset.memory_usage(
                        index=True,
                        deep=True,
                    ).sum()
                    + y_dataset.nbytes
                )
                / (1024**2)
            ),
        }

        return X_dataset, y_dataset, evidence

    def build_baseline_pipeline(self) -> Pipeline:
        """Build the unfitted baseline preprocessing and XGBoost pipeline.

        The pipeline applies the configured RFC preprocessor followed by an
        XGBClassifier using the baseline model parameters stored in self.config.

        Returns:
            Unfitted sklearn Pipeline containing the RFC preprocessor and
            baseline XGBoost classifier.
        """
        return Pipeline(
            [
                (
                    "preprocessor",
                    self.build_preprocessor(),
                ),
                (
                    "classifier",
                    XGBClassifier(
                        objective="binary:logistic",
                        n_estimators=self.config.baseline_n_estimators,
                        max_depth=self.config.baseline_max_depth,
                        learning_rate=self.config.baseline_learning_rate,
                        subsample=self.config.baseline_subsample,
                        colsample_bytree=self.config.baseline_colsample_bytree,
                        tree_method="hist",
                        eval_metric="aucpr",
                        random_state=self.config.random_seed,
                        n_jobs=self.config.xgboost_jobs,
                    ),
                ),
            ]
        )

    # HPO model

    def build_hpo_classifier(
        self,
        trial: optuna.Trial,
    ) -> XGBClassifier:
        """Build one unfitted XGBoost classifier from an Optuna trial.

        The Optuna trial selects values from the search ranges defined below.
        Remaining XGBoost settings are fixed directly or obtained from self.config.

        Args:
            trial:
                Optuna trial used to select the HPO parameter values.

        Returns:
            Unfitted XGBClassifier configured with the selected trial parameters.
        """
        return XGBClassifier(
            objective="binary:logistic",
            n_estimators=trial.suggest_int(
                "n_estimators",
                500,
                1000,
                step=100,
            ),
            max_depth=trial.suggest_int(
                "max_depth",
                5,
                8,
            ),
            learning_rate=trial.suggest_float(
                "learning_rate",
                0.05,
                0.10,
            ),
            min_child_weight=trial.suggest_float(
                "min_child_weight",
                2.0,
                7.0,
            ),
            subsample=trial.suggest_float(
                "subsample",
                0.65,
                0.90,
            ),
            colsample_bytree=trial.suggest_float(
                "colsample_bytree",
                0.55,
                0.85,
            ),
            gamma=trial.suggest_float(
                "gamma",
                0.0,
                0.6,
            ),
            reg_alpha=trial.suggest_float(
                "reg_alpha",
                0.1,
                1.5,
            ),
            reg_lambda=trial.suggest_float(
                "reg_lambda",
                0.8,
                3.0,
            ),
            tree_method="hist",
            eval_metric="aucpr",
            early_stopping_rounds=self.config.hpo_early_stopping_rounds,
            random_state=self.config.random_seed,
            n_jobs=self.config.xgboost_jobs,
        )

    def build_encoded_feature_mapping(
        self,
        preprocessor: ColumnTransformer,
    ) -> pd.DataFrame:
        """Map encoded preprocessor output features to originating feature names.

        Encoded feature names are obtained from the fitted ColumnTransformer.
        For categorical features, each category produced by the fitted
        categorical encoder is mapped back to its originating selected
        categorical column.

        Selected numeric columns are appended in the same feature-group order
        defined by the preprocessor.

        Args:
            preprocessor:
                Fitted ColumnTransformer containing the categorical encoder and
                numeric preprocessing branch.

        Returns:
            DataFrame containing:
            - encoded_index: position of the encoded feature;
            - encoded_feature: feature name returned by the fitted preprocessor;
            - business_feature: originating selected feature name.

        Raises:
            RuntimeError:
                If fitted encoder categories do not align with selected
                categorical features or output feature mappings.
        """
        encoded_feature_names = preprocessor.get_feature_names_out().tolist()
        fitted_encoder = preprocessor.named_transformers_["categorical"]
        if len(fitted_encoder.categories_) != len(self.features.categorical):
            raise RuntimeError(
                "Fitted categorical encoder feature count does not match "
                "the selected categorical feature list."
            )

        business_feature_names: list[str] = []

        for feature_name, categories in zip(
            self.features.categorical,
            fitted_encoder.categories_,
        ):
            business_feature_names.extend([feature_name] * len(categories))

        business_feature_names.extend(self.features.numeric)

        if len(encoded_feature_names) != len(business_feature_names):
            raise RuntimeError("Encoded feature names do not align with originating features.")

        return pd.DataFrame(
            {
                "encoded_index": np.arange(
                    len(encoded_feature_names),
                    dtype=int,
                ),
                "encoded_feature": encoded_feature_names,
                "business_feature": business_feature_names,
            }
        )

    def collect_development(
        self,
        training_population_df: DataFrame,
        validation_full_df: DataFrame,
        train_rows: int,
        validation_rows: int,
    ) -> DevelopmentData:
        """Collect sampled Train and complete Validation before fitting.

        Args:
            training_population_df: Persisted policy sample.
            validation_full_df: Complete Validation population.
            train_rows: Audited sample size.
            validation_rows: Audited Validation size.

        Returns:
            Ordered feature matrices, labels and collection evidence.
        """
        X_train, y_train, TRAIN_COLLECTION_EVIDENCE = self.collect_modelling_dataset(
            training_population_df,
            "Train",
            SELECTED_FEATURES,
            self.config.train_collection_batches,
            train_rows,
        )

        # Collect the complete persisted Validation population using the configured
        # Validation batch count and the same selected feature list.
        X_validation, y_validation, VALIDATION_COLLECTION_EVIDENCE = self.collect_modelling_dataset(
            validation_full_df,
            "Validation",
            SELECTED_FEATURES,
            self.config.validation_collection_batches,
            validation_rows,
        )

        print("Train and Validation collection: PASS")
        print(json.dumps(TRAIN_COLLECTION_EVIDENCE, indent=2))
        print(json.dumps(VALIDATION_COLLECTION_EVIDENCE, indent=2))
        return DevelopmentData(
            X_train,
            y_train,
            X_validation,
            y_validation,
            {"train": TRAIN_COLLECTION_EVIDENCE, "validation": VALIDATION_COLLECTION_EVIDENCE},
        )

    def log_lineage(
        self, tables: dict, audit: dict, sampling: dict, collection: dict, versions: dict
    ) -> None:
        """Record configuration, population evidence and the ordered input schema.

        Args:
            tables: Authoritative split and manifest names.
            audit: Population checks and split reconciliation.
            sampling: Train class counts before and after sampling.
            collection: Matrix sizes and collection timings.
            versions: Installed dependency versions.
        """
        mlflow.set_tags(
            {
                "batch_process_id": self.config.batch_process_id,
                "business_model": "Right Fit Cover propensity",
                "run_role": "production_training_and_packaging",
                "test_used_for_selection": "false",
                "post_test_tuning_permitted": "false",
            }
        )

        mlflow.log_dict(
            self.config.model_dump(),
            "configuration/training_configuration.json",
        )
        mlflow.log_dict(
            versions,
            "environment/package_versions.json",
        )
        mlflow.log_dict(
            tables,
            "lineage/source_tables.json",
        )
        for name, evidence in audit.items():
            mlflow.log_dict(evidence, f"lineage/{name}.json")
        mlflow.log_dict(sampling, "lineage/training_sampling.json")
        mlflow.log_dict(collection, "runtime/development_collection.json")
        mlflow.log_dict(
            {
                "selected_features": SELECTED_FEATURES,
                "categorical_features": (self.features.categorical),
                "numeric_features": self.features.numeric,
            },
            "feature_contract/selected_features.json",
        )

    def fit_baseline(self, dev: DevelopmentData) -> dict:
        """Measure the fixed baseline before hyperparameter optimisation.

        Args:
            dev: Development matrices without Test observations.

        Returns:
            Validation metrics for comparison with the selected pipeline.
        """
        X_train, y_train, X_validation, y_validation, _ = dev
        baseline_started = time.perf_counter()
        baseline_pipeline = self.build_baseline_pipeline()
        baseline_pipeline.fit(
            X_train,
            y_train,
        )

        baseline_raw_validation = baseline_pipeline.predict_proba(X_validation)[:, 1]
        baseline_stage1_validation = self.correct(baseline_raw_validation)
        baseline_metrics = evaluate_model(
            y_validation,
            baseline_raw_validation,
            baseline_stage1_validation,
        )
        baseline_runtime_minutes = (time.perf_counter() - baseline_started) / 60.0

        mlflow.log_metrics(
            {
                "baseline_validation_pr_auc": (baseline_metrics["PR-AUC"]),
                "baseline_validation_roc_auc": (baseline_metrics["ROC-AUC"]),
                "baseline_validation_stage1_brier": (baseline_metrics["Corrected Brier"]),
                "baseline_validation_stage1_log_loss": (baseline_metrics["Corrected Log Loss"]),
                "baseline_runtime_minutes": (baseline_runtime_minutes),
            }
        )
        return baseline_metrics

    def tune_and_refit(self, dev: DevelopmentData) -> Selection:
        """Maximise Validation average precision and refit on Train.

        Args:
            dev: Sampled Train and complete Validation matrices.

        Returns:
            Winning pipeline and encoded Validation data for explainability.
        """
        X_train, y_train, X_validation, y_validation, _ = dev
        hpo_preprocessor = self.build_preprocessor()
        X_train_encoded = hpo_preprocessor.fit_transform(X_train)
        X_validation_encoded = hpo_preprocessor.transform(X_validation)

        if sparse.issparse(X_train_encoded):
            X_train_encoded = X_train_encoded.tocsr()

        if sparse.issparse(X_validation_encoded):
            X_validation_encoded = X_validation_encoded.tocsr()

        encoded_feature_count = int(X_train_encoded.shape[1])
        if X_validation_encoded.shape[1] != encoded_feature_count:
            raise RuntimeError(
                "Train and Validation encoded feature counts differ: "
                f"Train={encoded_feature_count}, "
                f"Validation={X_validation_encoded.shape[1]}."
            )

        # Hyperparameter optimisation

        def hpo_objective(
            trial: optuna.Trial,
        ) -> float:
            """Fit, evaluate and log one nested Optuna HPO trial.

            The candidate classifier is fitted on encoded Train data. Encoded
            Validation is supplied as the XGBoost evaluation set used by the
            configured early-stopping process.

            The trial returns Validation PR-AUC as the Optuna objective.
            Trial parameters, effective tree count, Validation metrics and
            runtime are logged to a nested MLflow run.

            Args:
                trial:
                    Optuna trial containing the candidate parameter choices.

            Returns:
                Validation PR-AUC for the fitted candidate classifier.
            """
            trial_started = time.perf_counter()
            trial_classifier = self.build_hpo_classifier(trial)

            with mlflow.start_run(
                run_name=(f"hpo_trial_{trial.number:03d}"),
                nested=True,
            ):
                trial_classifier.fit(
                    X_train_encoded,
                    y_train,
                    eval_set=[
                        (
                            X_validation_encoded,
                            y_validation,
                        )
                    ],
                    verbose=False,
                )

                validation_raw_probability = trial_classifier.predict_proba(X_validation_encoded)[:, 1]
                validation_stage1_probability = self.correct(validation_raw_probability)
                trial_metrics = evaluate_model(
                    y_validation,
                    validation_raw_probability,
                    validation_stage1_probability,
                )

                best_iteration = int(trial_classifier.best_iteration)
                trial.set_user_attr(
                    "best_iteration",
                    best_iteration,
                )
                trial.set_user_attr(
                    "selected_n_estimators",
                    best_iteration + 1,
                )

                mlflow.log_params(
                    {
                        **trial.params,
                        "trial_number": trial.number,
                        "best_iteration": best_iteration,
                        "selected_n_estimators": (best_iteration + 1),
                    }
                )
                mlflow.log_metrics(
                    {
                        "validation_pr_auc": (trial_metrics["PR-AUC"]),
                        "validation_roc_auc": (trial_metrics["ROC-AUC"]),
                        "validation_stage1_brier": (trial_metrics["Corrected Brier"]),
                        "validation_stage1_log_loss": (trial_metrics["Corrected Log Loss"]),
                        "trial_runtime_minutes": (time.perf_counter() - trial_started) / 60.0,
                    }
                )

                return trial_metrics["PR-AUC"]

        hpo_study = optuna.create_study(
            study_name=(f"rfc_xgb_{self.config.batch_process_id}"),
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=self.config.random_seed),
        )
        hpo_study.optimize(
            hpo_objective,
            n_trials=self.config.hpo_trial_count,
            gc_after_trial=True,
            show_progress_bar=True,
        )

        completed_trials = [
            trial for trial in hpo_study.trials if trial.state == optuna.trial.TrialState.COMPLETE
        ]
        if not completed_trials:
            raise RuntimeError("HPO completed without a successful trial.")

        # Read the selected parameters and effective tree count from the
        # highest-valued completed Optuna trial.
        best_trial = hpo_study.best_trial
        selected_parameters = dict(best_trial.params)
        selected_n_estimators = int(best_trial.user_attrs["best_iteration"]) + 1
        selected_parameters["n_estimators"] = selected_n_estimators

        # Selected classifier

        # Fit a new classifier on encoded Train using the selected HPO
        # parameters and effective tree count.
        selected_classifier = XGBClassifier(
            objective="binary:logistic",
            **selected_parameters,
            tree_method="hist",
            eval_metric="aucpr",
            random_state=self.config.random_seed,
            n_jobs=self.config.xgboost_jobs,
        )
        selected_classifier.fit(
            X_train_encoded,
            y_train,
            verbose=False,
        )

        selected_validation_raw = selected_classifier.predict_proba(X_validation_encoded)[:, 1]
        selected_validation_stage1 = self.correct(selected_validation_raw)
        selected_validation_metrics = evaluate_model(
            y_validation,
            selected_validation_raw,
            selected_validation_stage1,
        )
        selected_pipeline = Pipeline(
            [
                (
                    "preprocessor",
                    hpo_preprocessor,
                ),
                (
                    "classifier",
                    selected_classifier,
                ),
            ]
        )
        return Selection(
            selected_pipeline,
            selected_parameters,
            selected_n_estimators,
            float(hpo_study.best_value),
            selected_validation_metrics,
            X_validation_encoded,
        )

    def explain(self, selected: Selection) -> tuple[str, str]:
        """Explain the selected model using a seeded Validation sample.

        Args:
            selected: Refit pipeline and its encoded Validation matrix.

        Returns:
            Highest-ranked business features by total gain and mean absolute SHAP.
        """
        hpo_preprocessor = selected.pipeline.named_steps["preprocessor"]
        selected_classifier = selected.pipeline.named_steps["classifier"]
        X_validation_encoded = selected.validation_encoded
        feature_mapping = self.build_encoded_feature_mapping(hpo_preprocessor)
        encoded_gain, business_gain = calculate_total_gain(
            selected_classifier,
            feature_mapping,
        )
        mlflow.log_table(
            encoded_gain,
            "explainability/encoded_total_gain.json",
        )
        mlflow.log_table(
            business_gain,
            "explainability/business_total_gain.json",
        )

        # Select up to self.config.shap_sample_rows encoded Validation rows without
        # replacement, then calculate mean absolute SHAP values.
        shap_rng = np.random.default_rng(self.config.random_seed)
        shap_row_count = min(
            self.config.shap_sample_rows,
            X_validation_encoded.shape[0],
        )
        shap_indices = np.sort(
            shap_rng.choice(
                X_validation_encoded.shape[0],
                size=shap_row_count,
                replace=False,
            )
        )
        X_shap = X_validation_encoded[shap_indices]

        shap_explainer = shap.TreeExplainer(selected_classifier)
        shap_values = np.asarray(shap_explainer.shap_values(X_shap))
        # Log shap chrts
        encoded_feature_names = feature_mapping["encoded_feature"].tolist()

        # SHAP beeswarm chart
        # Keep slide-ready PNGs at the existing paths and provide vector PDFs.
        for stem, style in (("shap_beeswarm", "dot"), ("shap_mean_abs_bar", "bar")):
            figure = plt.figure()
            try:
                shap.summary_plot(
                    shap_values,
                    X_shap,
                    feature_names=encoded_feature_names,
                    plot_type=style,
                    max_display=self.config.shap_max_display,
                    show=False,
                )
                for extension in ("png", "pdf"):
                    mlflow.log_figure(
                        plt.gcf(),
                        f"explainability/{stem}.{extension}",
                        save_kwargs={"dpi": 300, "bbox_inches": "tight"},
                    )
            finally:
                plt.close(figure)

        encoded_shap = feature_mapping.copy()
        encoded_shap["mean_abs_shap"] = np.mean(
            np.abs(shap_values),
            axis=0,
        )
        business_shap = (
            encoded_shap.groupby(
                "business_feature",
                as_index=False,
            )["mean_abs_shap"]
            .sum()
            .sort_values(
                "mean_abs_shap",
                ascending=False,
            )
            .reset_index(drop=True)
        )

        mlflow.log_table(
            encoded_shap,
            "explainability/" "encoded_mean_abs_shap.json",
        )
        mlflow.log_table(
            business_shap,
            "explainability/" "business_mean_abs_shap.json",
        )
        # Provide aggregate business-level tables for presentation preparation.
        with TemporaryDirectory() as directory:
            for stem, frame in (
                ("business_total_gain", business_gain),
                ("business_mean_abs_shap", business_shap),
            ):
                path = Path(directory) / f"{stem}.csv"
                frame.to_csv(path, index=False)
                mlflow.log_artifact(str(path), artifact_path="explainability")
        return business_gain.iloc[0]["business_feature"], business_shap.iloc[0]["business_feature"]

    def freeze_contract(self, selected: Selection) -> None:
        """Freeze the selected model and probability policy before Test inference.

        Args:
            selected: Winning hyperparameters and effective boosting rounds.
        """
        selected_parameters = selected.parameters
        selected_n_estimators = selected.rounds
        encoded_feature_count = int(selected.validation_encoded.shape[1])
        frozen_model_contract = {
            "selected_parameters": selected_parameters,
            "selected_n_estimators": (selected_n_estimators),
            "raw_feature_count": len(SELECTED_FEATURES),
            "encoded_feature_count": (encoded_feature_count),
            "negative_sampling_rate": (self.config.negative_sampling_rate),
            "selected_probability_method": "stage1",
            "model_role": "uncalibrated",
            "sampling_correction_applied": True,
            "calibration_applied": False,
            "calibration_workflow": "calibrate_model_rfc",
            "calibration_input_column": "stage1_probability",
            "stage2_required_for_calibrated_scores": True,
            "test_used_for_selection": False,
        }
        mlflow.log_dict(
            frozen_model_contract,
            "model_contract/pre_test_freeze.json",
        )

    def evaluate_test(self, selected_pipeline: Pipeline, test_full_df: DataFrame, test_rows: int) -> dict:
        """Evaluate the frozen classifier once on the unique-policy Test split.

        Args:
            selected_pipeline: Refit classifier and Train-only preprocessing.
            test_full_df: Untouched Test features and outcomes.
            test_rows: Audited Test size.

        Returns:
            Holdout metrics for reporting only.
        """
        X_test, y_test, test_collection_evidence = self.collect_modelling_dataset(
            test_full_df,
            "Test",
            SELECTED_FEATURES,
            self.config.test_collection_batches,
            test_rows,
        )

        test_raw_probability = selected_pipeline.predict_proba(X_test)[:, 1]
        test_stage1_probability = self.correct(test_raw_probability)

        test_final_probability = test_stage1_probability

        test_metrics = evaluate_model(
            y_test,
            test_raw_probability,
            test_final_probability,
        )

        mlflow.log_dict(
            test_collection_evidence,
            "runtime/test_collection.json",
        )
        mlflow.log_dict(
            test_metrics,
            "evaluation/test_metrics.json",
        )
        return test_metrics

    def package_and_verify(
        self, selected_pipeline: Pipeline, X_validation: pd.DataFrame
    ) -> tuple[str, float]:
        """Log a portable model and compare every output with local predictions.

        Args:
            selected_pipeline: Frozen preprocessing and classifier pipeline.
            X_validation: Validation matrix used for in-memory parity checks.

        Returns:
            Immutable logged model URI and maximum absolute probability error.
        """
        model = RFCFinalPyFuncModel(
            pipeline=selected_pipeline,
            selected_features=SELECTED_FEATURES,
            numeric_features=self.features.numeric,
            binary_features=self.features.binary,
            negative_sampling_rate=self.config.negative_sampling_rate,
        )
        probe = X_validation.head(100).copy()
        # Use synthetic examples for the public signature and real rows for parity.
        for column in self.features.numeric:
            probe[column] = probe[column].astype("float64")
        example = pd.DataFrame(
            {c: ["UNKNOWN"] if c in self.features.categorical else [0.0] for c in SELECTED_FEATURES}
        )
        signature = infer_signature(example, model.predict(None, example))
        reference = model.predict(None, probe)
        requirements = [f"{key}=={value}" for key, value in EXPECTED_PACKAGE_VERSIONS.items()]

        # Ship the PyFunc and correction function by value. Scoring workers do
        # not need the training repository or an importable rfc_functions module.
        module = sys.modules[__name__]
        already_registered = __name__ in cloudpickle.list_registry_pickle_by_value()
        if not already_registered:
            cloudpickle.register_pickle_by_value(module)
        try:
            info = mlflow.pyfunc.log_model(
                name=STAGE1_ARTIFACT,
                python_model=model,
                signature=signature,
                input_example=example,
                pip_requirements=requirements,
            )
        finally:
            if not already_registered:
                cloudpickle.unregister_pickle_by_value(module)
        error = verify_probabilities(info.model_uri, probe, reference)
        return info.model_uri, error


STAGE1_ARTIFACT = "rfc_final_prediction_pipeline"


def verify_probabilities(uri: str, probe: pd.DataFrame, reference: pd.DataFrame) -> float:
    """Check the downstream probability contract after serialization or registration.

    Args:
        uri: Logged model or immutable Unity Catalog version URI.
        probe: Schema-aligned Validation rows.
        reference: Independently obtained probability frame.

    Returns:
        Largest absolute discrepancy over all three output fields.
    """
    restored = mlflow.pyfunc.load_model(uri)
    if restored.metadata.get_input_schema().input_names() != SELECTED_FEATURES:
        raise ValueError("Stage 1 feature order changed during packaging.")
    result = restored.predict(probe)
    fields = ["raw_probability", "stage1_probability", "probability"]
    if list(result.columns) != fields or len(result) != len(reference):
        raise ValueError("Unexpected Stage 1 output schema or row count.")
    values = result.to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Invalid probabilities returned by the packaged model.")
    np.testing.assert_allclose(values, reference[fields].to_numpy(), rtol=0, atol=1e-12, equal_nan=False)
    return float(np.max(np.abs(values - reference[fields].to_numpy())))


def training_summary(
    main_run_id: str,
    execution_started: float,
    baseline_metrics: dict,
    selected: Selection,
    top_features: tuple[str, str],
    test_metrics: dict,
    model_uri: str,
    reload_max_error: float,
) -> dict:
    """Build the run summary consumed by the Stage 2 lineage check.

    Args:
        main_run_id: Stage 1 parent run ID.
        execution_started: Monotonic start time.
        baseline_metrics: Baseline Validation metrics.
        selected: Validation-selected classifier and boosting rounds.
        top_features: Leading gain and SHAP features.
        test_metrics: Frozen-model Test results.
        model_uri: Logged Stage 1 model.
        reload_max_error: Local and reloaded prediction difference.

    Returns:
        JSON-compatible training results before registration details are attached.
    """
    final_summary = {
        "main_run_id": main_run_id,
        "final_model_uri": (model_uri),
        "baseline_validation_pr_auc": (baseline_metrics["PR-AUC"]),
        "hpo_best_validation_pr_auc": float(selected.best_score),
        "selected_validation_pr_auc": (selected.metrics["PR-AUC"]),
        "selected_n_estimators": (selected.rounds),
        "top_total_gain_feature": (top_features[0]),
        "top_shap_feature": (top_features[1]),
        "selected_probability_method": "stage1",
        "model_role": "uncalibrated",
        "sampling_correction_applied": True,
        "calibration_applied": False,
        "calibration_workflow": "calibrate_model_rfc",
        "calibration_input_column": "stage1_probability",
        "stage2_required_for_calibrated_scores": True,
        "test_pr_auc": (test_metrics["PR-AUC"]),
        "test_roc_auc": (test_metrics["ROC-AUC"]),
        "test_corrected_brier": (test_metrics["Corrected Brier"]),
        "test_corrected_log_loss": (test_metrics["Corrected Log Loss"]),
        "reload_max_probability_error": (reload_max_error),
        "post_test_tuning_permitted": False,
        "selection_metric": "validation_average_precision",
        "execution_runtime_minutes": (time.perf_counter() - execution_started) / 60.0,
    }
    return final_summary


def register_stage1(
    model: Any, config: RFCTrainingConfig, run_id: str, uri: str, probe: pd.DataFrame
) -> dict:
    """Register the verified Stage 1 artifact through the dev2 metadata utility.

    Args:
        model: Original BupaML model metadata.
        config: Approved uncalibrated Unity Catalog destination.
        run_id: Current parent training run.
        uri: Exact MLflow model that passed local reload checks.
        probe: Schema-aligned Validation rows for registered version verification.

    Returns:
        Registration lineage and maximum reload error. No alias is changed.
    """
    from BupaML.ml.utils import register_model_by_run_id

    # Resolve the run path used internally by BupaML before creating a version.
    source = mlflow.models.get_model_info(f"runs:/{run_id}/{STAGE1_ARTIFACT}")
    if not source.model_id or uri != f"models:/{source.model_id}":
        raise ValueError("BupaML source differs from the verified Stage 1 model.")
    meta = deepcopy(model)
    if meta.model_location + "_uncalibrated" != config.registered_model_name:
        raise ValueError("Stage 1 registry destination does not match the model metadata.")
    meta.model_location = config.registered_model_name
    reference = mlflow.pyfunc.load_model(uri).predict(probe)
    version_info = register_model_by_run_id(
        bupamodel=meta, run_id=run_id, artifact_path=STAGE1_ARTIFACT, user_prefix=None
    )
    registered_uri = f"models:/{version_info.name}/{version_info.version}"
    print("Created Stage 1 version", registered_uri)
    if version_info.name != config.registered_model_name or version_info.run_id != run_id:
        raise ValueError("Inspect the created version. Registration lineage differs.")
    error = verify_probabilities(registered_uri, probe, reference)
    return dict(
        registered_model_name=version_info.name,
        registered_model_version=str(version_info.version),
        registered_model_uri=registered_uri,
        registered_reload_max_error=error,
    )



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


def run_training(
    model: Any,
    config: RFCTrainingConfig,
    data: Populations,
    audit: dict,
    features: FeatureGroups,
    versions: dict,
) -> dict:
    """Train and register one uncalibrated model after the data audit succeeds.

    Args:
        model: BupaML metadata for the base model.
        config: Immutable run settings with an explicit training action.
        data: Authoritative modelling inputs.
        audit: Split integrity evidence and population counts.
        features: Train-derived preprocessing groups.
        versions: Verified runtime versions.

    Returns:
        Completed Stage 1 summary consumed by calibration and scoring.
    """
    if config.training_action != "train" or mlflow.active_run():
        raise RuntimeError("Select train and finish any active MLflow run first.")
    configure_training_mlflow(config)
    trainer = RFCTrainer(config, features)
    splits = audit["split_audit"]
    run_name = f"rfc_full_prod_train_{config.negative_sample_pct:g}pc"
    with mlflow.start_run(run_name=run_name) as run:
        started = time.perf_counter()
        print("Stage 1 parent run", run.info.run_id)
        sampled, sampling = sample_train(data.train, config, splits["train"])
        try:
            dev = trainer.collect_development(
                sampled, data.validation, sampling["training_row_count"], splits["validation"]["row_count"]
            )
        finally:
            sampled.unpersist()

        # Only Train fits preprocessing and XGBoost. Validation determines the winning trial.
        trainer.log_lineage(data.tables, audit, sampling, dev.evidence, versions)
        baseline = trainer.fit_baseline(dev)
        selected = trainer.tune_and_refit(dev)
        top_features = trainer.explain(selected)
        trainer.freeze_contract(selected)

        # Release development matrices before collecting Test on the driver.
        probe = dev.X_validation.head(100).copy()
        for column in features.numeric:
            probe[column] = probe[column].astype("float64")
        del dev
        selected = selected._replace(validation_encoded=None)
        gc.collect()

        # Test metrics are reporting evidence only. No model selection follows this step.
        test_metrics = trainer.evaluate_test(selected.pipeline, data.test, splits["test"]["row_count"])
        uri, error = trainer.package_and_verify(selected.pipeline, probe)
        summary = training_summary(
            run.info.run_id, started, baseline, selected, top_features, test_metrics, uri, error
        )
        mlflow.log_dict(summary, "summary/pre_registration.json")
        mlflow.log_metrics(
            {
                "test_pr_auc": summary["test_pr_auc"],
                "test_roc_auc": summary["test_roc_auc"],
                "test_corrected_brier": summary["test_corrected_brier"],
                "test_corrected_log_loss": summary["test_corrected_log_loss"],
                "reload_max_error": error,
            }
        )
        # Write the final contract only after the registered version reproduces all outputs.
        _log_training_metrics(
            config.registered_model_name.split(".")[-1],
            config.batch_process_id,
            {
                "training_rowcount": sampling["training_row_count"],
                "validation_rowcount": splits["validation"]["row_count"],
                "test_rowcount": splits["test"]["row_count"],
                "test_pr_auc": summary["test_pr_auc"],
                "test_roc_auc": summary["test_roc_auc"],
            },
        )
        summary.update(register_stage1(model, config, run.info.run_id, uri, probe))
        summary["execution_runtime_minutes"] = (time.perf_counter() - started) / 60
        mlflow.log_dict(summary, "summary/final_training_summary.json")
    return summary
