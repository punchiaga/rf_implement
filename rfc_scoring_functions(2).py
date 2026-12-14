"""Score RFC policy snapshots with the two registered PyFuncs and BupaML dev2.

Inputs:
    Existing RFC metadata and scoring job parameters.
Outputs:
    Helpers for model verification, batch scoring and controlled publication.
Checks:
    Importing this module does not read or write customer records.
"""
from copy import deepcopy
from functools import reduce
from typing import Any
import re

import mlflow
from BupaML import BupaModel
from BupaML.ml.metrics import log_metrics
from BupaML.ml.score import score_with_udf
from BupaML.ml.utils import write_scores
from BupaML.utils import generate_batch_process_dttm
from pyspark.sql import DataFrame, SparkSession, Window, functions as F, types as T

KEYS = ["policy_id", "effective_dttm"]
OUTPUT = {"p0": "double", "p1": "double", "prediction": "int", "decile_20": "int"}
VARIANTS = ("calibrated", "uncalibrated")


def scoring_config(widgets: Any) -> tuple[dict, Any]:
    """Resolve job overrides above extra_args.score and Round 4 defaults.

    Args:
        widgets: Databricks widget interface.

    Returns:
        Scoring settings and unmodified RFC metadata.
    """
    params = widgets.getAll()
    base = BupaModel(config_location=params.get("config_location") or "../../config",
                     catalog=params.get("ml_catalog") or "bdp4_prod_ml_build",
                     model_name="hi_right_fit_cover")
    defaults = dict(ml_schema=base.data_schema, scoring_table_name="", batch_process_id="",
                    batch_process_dttm="", model_alias="", calibrated_version="1",
                    uncalibrated_version="1", threshold_calibrated="", threshold_uncalibrated="",
                    historical_test="false", write_test_scores="false",
                    sample_rows="10000", publish_scores="false")
    saved = base.model_extra_args.get("score", {})
    cfg = {}
    for key, default in defaults.items():
        value = params.get(key, saved.get(key, default))
        cfg[key] = str(value).strip() if value is not None else ""
    # An unconfigured interactive run may preview the frozen Test split only.
    # Never substitute historical data for an upstream job or a write request.
    if not cfg["scoring_table_name"]:
        if any(cfg[k].lower() != "false" for k in ("publish_scores", "write_test_scores")):
            raise ValueError("Set scoring_table_name explicitly before writing scores.")
        if int(cfg["sample_rows"]) <= 0:
            raise ValueError("Full scoring requires an explicit source table.")
        cfg["historical_test"] = "true"
    # Alias mode resolves both versions once before the first prediction.
    if cfg["model_alias"].startswith("@"):
        raise ValueError("Use a bare alias such as champion.")
    for flag in ("historical_test", "write_test_scores", "publish_scores"):
        cfg[flag] = cfg[flag].lower()
        if cfg[flag] not in ("true", "false"):
            raise ValueError(f"Expected true or false for {flag}.")
    if cfg["publish_scores"] == "true" and not cfg["batch_process_id"]:
        raise ValueError("Supply the upstream batch_process_id for production publication.")
    if cfg["historical_test"] == "true" and cfg["publish_scores"] == "true":
        raise ValueError("Historical inputs cannot be published to production.")
    if cfg["write_test_scores"] == "true" and cfg["historical_test"] != "true":
        raise ValueError("Test writes require historical_test=true.")
    if int(cfg["sample_rows"]) < 0:
        raise ValueError("Expected a boolean publish_scores and nonnegative sample_rows.")
    if cfg["publish_scores"].lower() == "true" and int(cfg["sample_rows"]):
        raise ValueError("Publication requires sample_rows=0 for a complete batch.")
    # Use the same execution time for the optional generated ID and both outputs.
    stamp = generate_batch_process_dttm(cfg["batch_process_dttm"], return_tz="datetime")
    cfg["batch_process_id"] = cfg["batch_process_id"] or stamp.strftime("%Y%m%d%H%M%S")
    cfg["batch_process_dttm"] = stamp
    return cfg, base


def resolve_models(cfg: dict, base: Any) -> tuple[dict, list]:
    """Verify the model pair, frozen lineage and BupaML output contract.

    Args:
        cfg: Resolved job settings.
        base: RFC metadata loaded from the existing config directory.

    Returns:
        Variant metadata with immutable versions and common input specifications.
    """
    mlflow.set_registry_uri("databricks-uc")
    client = mlflow.MlflowClient()
    models = {}
    for role in VARIANTS:
        # dev2 reads different attributes in score_with_udf and write_scores.
        meta = deepcopy(base)
        name = f"hi_right_fit_cover_{role}"
        meta.model_name = meta.cleaned_model_name = name
        meta.cleaned_full_name = f"{meta.cleaned_use_case_name}_{name}"
        meta.model_location = f"{meta.catalog}.{meta.model_output_schema}.{name}"
        if set(meta.get_output_cols()) != set(OUTPUT.items()):
            raise ValueError(f"Check the RFC metadata for {name}.")
        alias = cfg["model_alias"]
        mv = (client.get_model_version_by_alias(meta.model_location, alias) if alias
              else client.get_model_version(meta.model_location, cfg[f"{role}_version"]))
        uri = f"models:/{meta.model_location}/{mv.version}"
        signature = mlflow.models.get_model_info(uri).signature
        if not signature or not signature.inputs or not signature.outputs:
            raise ValueError(f"Missing model signature for {uri}.")
        models[role] = dict(meta=meta, uri=uri, version=str(mv.version), run=mv.run_id,
                            signature=signature, table=(f"{meta.catalog}.{meta.model_output_schema}."
                                   + ("test_" if cfg["historical_test"] == "true" else "")
                                   + name + "_scores"))
        print(role, uri, mv.run_id, "->", models[role]["table"])
        print("Output", signature.outputs)
    cal, raw = (models[k] for k in VARIANTS)
    # Prevent a later alias change from pairing unrelated model generations.
    contract = mlflow.artifacts.load_dict(
        f"runs:/{cal['run']}/model_contract/calibrated.json"
    )
    if (contract["stage1_uri"] != raw["uri"] or contract["stage1_run_id"] != raw["run"]
            or contract["output_columns"] != ["p0", "p1"]
            or contract["input_column"] != "stage1_probability"):
        raise ValueError("Registered pair differs from the Stage 2 packaging contract.")
    if not cfg["scoring_table_name"]:
        # Resolve the same Test table as training without hardcoding a run date.
        tables = mlflow.artifacts.load_dict(f"runs:/{raw['run']}/lineage/source_tables.json")
        catalog, schema, table = tables["test"].replace("`", "").split(".")
        if catalog != base.catalog or not table.endswith("_test_unique_policy_v2"):
            raise ValueError("Check the Test source in the Stage 1 lineage.")
        cfg.update(ml_schema=schema, scoring_table_name=table)
        print("Historical preview only. Test source", tables["test"])
    inputs = cal["signature"].inputs
    if (inputs.to_json() != raw["signature"].inputs.to_json()
            or set(inputs.input_names()).intersection(KEYS + ["target", "batch_process_id"])
            or "stage1_probability" not in raw["signature"].outputs.input_names()):
        raise ValueError("Unexpected feature order, identifiers or Stage 1 output.")
    print("Verified feature count", len(inputs.inputs))
    return models, inputs.inputs


def prepare_batch(session: SparkSession, cfg: dict, base: Any, specs: list) -> tuple[DataFrame, int, Any]:
    """Select a single prepared batch and preserve training-time feature encoding.

    Args:
        session: Active Databricks Spark session.
        cfg: Job settings including the source batch ID.
        base: RFC base metadata.
        specs: Ordered MLflow input fields.

    Returns:
        Cached feature frame, scored population size and execution timestamp.
    """
    parts = [base.catalog, cfg["ml_schema"], cfg["scoring_table_name"]]
    if not all(re.fullmatch(r"[A-Za-z0-9_]+", p) for p in parts) or not cfg["batch_process_id"]:
        raise ValueError("Supply ml_schema, scoring_table_name and batch_process_id.")
    stamp = cfg["batch_process_dttm"]
    source = session.table(".".join(parts))
    names = [s.name for s in specs]
    historical = cfg["historical_test"] == "true"
    required = KEYS + names + ([] if historical else ["batch_process_id"])
    missing = set(required) - set(source.columns)
    if missing:
        raise ValueError(f"Missing scoring columns: {sorted(missing)}")
    if historical:
        # Mirror a single production cycle without changing the Test source.
        snapshot = source.agg(F.max("effective_dttm")).first()[0]
        batch = source.where(F.col("effective_dttm") == F.lit(snapshot))
        print("Historical snapshot", snapshot)
    else:
        batch = source.where(F.col("batch_process_id") == cfg["batch_process_id"])
    # Reject duplicate keys before sampling. BupaML only prints a warning.
    stats = batch.agg(F.count("*"), F.countDistinct(*KEYS),
                      F.countDistinct("effective_dttm")).first()
    if not stats[0] or stats[0] != stats[1] or stats[2] != 1:
        raise ValueError("Expected one nonempty snapshot with unique non-null policy keys.")
    if int(cfg["sample_rows"]):
        batch = batch.orderBy(F.xxhash64("policy_id"), "policy_id").limit(int(cfg["sample_rows"]))
    typed, invalid = [], []
    for spec in specs:
        value = F.col(spec.name)
        dtype = spec.type.to_spark()
        # Translate binary flags only for numeric fields in the frozen signature.
        if isinstance(dtype, T.DoubleType) and isinstance(batch.schema[spec.name].dataType, T.StringType):
            flag = F.upper(F.trim(value))
            value = F.when(flag == "Y", "1").when(flag == "N", "0").otherwise(value)
        parsed = value.cast(dtype)
        invalid.append(value.isNotNull() & parsed.isNull())
        typed.append(parsed.alias(spec.name))
    if batch.where(reduce(lambda a, b: a | b, invalid)).select(F.lit(1)).take(1):
        raise ValueError("Feature cast would silently discard a value.")
    frame = batch.select(*KEYS, *typed).persist()
    count = frame.count()
    if count != (min(stats[0], int(cfg["sample_rows"])) if int(cfg["sample_rows"]) else stats[0]):
        frame.unpersist()
        raise ValueError("Batch population changed during preparation.")
    return frame, count, stamp


def score_pair(frame: DataFrame, models: dict, cfg: dict, stamp: Any, count: int) -> DataFrame:
    """Score both pinned versions and reconcile one probability pair per policy.

    Args:
        frame: Typed features and audit keys.
        models: Verified registered models.
        cfg: Batch parameters.
        stamp: Execution timestamp.
        count: Expected number of policy snapshots.

    Returns:
        Cached joined probabilities with both model versions.
    """
    scores = {}
    for role in VARIANTS:
        model = models[role]
        # Stage 1 returns a named frame. Stage 2 returns a two-column tensor.
        result = (T.ArrayType(T.DoubleType()) if role == "calibrated" else
                  T.StructType([T.StructField(n, T.DoubleType()) for n in
                                model["signature"].outputs.input_names()]))
        out = score_with_udf(
            bupamodel=model["meta"], df=frame, batch_process_id=cfg["batch_process_id"],
            batch_process_dttm=stamp, id_column="policy_id",
            model_version=model["version"], result_type=result,
        )
        pred = F.col("prediction")
        if role == "calibrated":
            scores[role] = out.select(*KEYS, "model_version", F.size(pred).alias("_size"),
                                      pred[0].alias("p0"), pred[1].alias("p1"))
        else:
            scores[role] = out.select(*KEYS, F.col("model_version").alias("model_version_uncalibrated"),
                                      pred["stage1_probability"].alias("p1_uncalibrated"))
    # A full join exposes missing model outputs before classification.
    paired = scores["calibrated"].join(scores["uncalibrated"], KEYS, "full").persist()
    bad = (F.col("_size") != 2) | (F.abs(F.col("p0") + F.col("p1") - 1) > 1e-10)
    for name in ("p0", "p1", "p1_uncalibrated"):
        p = F.col(name)
        bad = bad | p.isNull() | F.isnan(p) | ~p.between(0, 1)
    audit = paired.agg(F.count("*"), F.countDistinct(*KEYS),
                       F.sum(F.when(bad, 1).otherwise(0)), F.avg("p1"), F.avg("p1_uncalibrated")).first()
    if tuple(audit[:3]) != (count, count, 0):
        paired.unpersist()
        raise ValueError(f"Scoring reconciliation failed: {audit[:3]}")
    print("Rows, unique keys, invalid, mean p1, mean Stage 1", tuple(audit))
    return paired


def rank_scores(paired: DataFrame, cfg: dict, stamp: Any) -> tuple[DataFrame, dict]:
    """Generate the business view and two metadata-compatible score frames.

    Args:
        paired: Reconciled Stage 1 and Stage 2 outputs for one snapshot.
        cfg: Approved per-model decision thresholds and batch ID.
        stamp: Batch execution timestamp.

    Returns:
        Combined DataFrame and separate BupaML payloads.
    """
    combined = paired.drop("_size")
    for role in VARIANTS:
        key = f"threshold_{role}"
        if not cfg[key] or not 0 <= float(cfg[key]) <= 1:
            raise ValueError(f"Set {key} to a reviewed RFC probability in [0, 1].")
        suffix = "" if role == "calibrated" else "_uncalibrated"
        p = F.col("p1" + suffix)
        # Switcher assigns band 20 to the highest scores. Break isotonic ties
        # with the original corrected probability, then the stable policy key.
        order = [p, F.col("policy_id")]
        if role == "calibrated":
            order.insert(1, F.col("p1_uncalibrated"))
        combined = combined.withColumn("prediction" + suffix, (p >= float(cfg[key])).cast("int"))
        combined = combined.withColumn("decile_20" + suffix, F.ntile(20).over(Window.orderBy(*order)))
    # Rank only the narrow score frame. Batch metadata is added by write_scores.
    combined = (combined.withColumn("batch_process_id", F.lit(cfg["batch_process_id"]))
                .withColumn("batch_process_dttm", F.lit(stamp).cast("timestamp")).persist())
    # A single scoring cycle must retain all keys and both version references.
    summary = combined.agg(F.count("*"), F.countDistinct(*KEYS),
                           F.countDistinct("effective_dttm"),
                           F.count("model_version"), F.count("model_version_uncalibrated")).first()
    n = summary[0]
    if not n or tuple(summary) != (n, n, 1, n, n):
        combined.unpersist()
        raise ValueError("Expected one complete snapshot with both versions.")
    outputs = {"calibrated": combined.select(*KEYS, *OUTPUT, "model_version")}
    outputs["uncalibrated"] = combined.select(
        *KEYS, (1.0 - F.col("p1_uncalibrated")).alias("p0"),
        *[F.col(n + "_uncalibrated").alias(n)
          for n in ("p1", "prediction", "decile_20", "model_version")]
    )
    return combined, outputs


def publish_batch(session: SparkSession, cfg: dict, models: dict, outputs: dict, stamp: Any) -> list:
    """Preflight both destinations before calling the governed dev2 writer.

    Args:
        session: Current Spark session.
        cfg: Original execution settings.
        models: Pinned model metadata.
        outputs: Validated per-model score frames.
        stamp: Execution timestamp.

    Returns:
        Successfully reconciled table names. Writes are sequential and a
        failure after the first commit requires reviewing both destinations.
    """
    historical = cfg["historical_test"] == "true"
    if historical:
        if cfg["write_test_scores"] != "true" or cfg["publish_scores"] != "false":
            raise ValueError("Historical scoring may only write isolated test tables.")
    elif cfg["publish_scores"] != "true" or int(cfg["sample_rows"]) != 0:
        raise ValueError("Production requires explicit full-batch publication.")
    # Never mutate the inference metadata used to resolve registered models.
    writers = {}
    batch_id = cfg["batch_process_id"]
    counts = {}
    # Check every target first to reduce the risk of partial publication.
    for role in VARIANTS:
        table, df = models[role]["table"], outputs[role]
        meta = deepcopy(models[role]["meta"])
        if historical:
            meta.cleaned_model_name = "test_" + meta.cleaned_model_name
        destination = f"{meta.catalog}.{meta.model_output_schema}.{meta.cleaned_model_name}_scores"
        if destination != table or meta.cleaned_model_name.startswith("test_") != historical:
            raise ValueError("Unexpected writer destination. Resolve the model pair again.")
        writers[role] = meta
        if {k: v for k, v in df.dtypes if k not in KEYS + ["model_version"]} != OUTPUT:
            raise ValueError(f"Unexpected score schema for {table}.")
        counts[role] = {r.prediction: r["count"] for r in df.groupBy("prediction").count().collect()}
        if session.catalog.tableExists(table):
            if historical:
                raise ValueError(f"Test destination already exists. No changes made to {table}.")
            old = session.table(table)
            if (old.where(F.col("batch_process_id") == batch_id).take(1)
                    or old.join(df.select(*KEYS), KEYS, "left_semi").take(1)):
                raise ValueError(f"Existing batch or policy snapshot in {table}. Review before retry.")
    written = []
    for role in VARIANTS:
        meta, df = writers[role], outputs[role]
        print("Writing", models[role]["table"])
        table = write_scores(bupamodel=meta, df=df, batch_process_id=batch_id,
                             batch_process_dttm=stamp, catalog=meta.catalog, id_column="policy_id")
        written.append(table)
        print("Committed", table)
        stored = session.table(table).where(F.col("batch_process_id") == batch_id).select(*df.columns)
        if (table != models[role]["table"] or stored.exceptAll(df).take(1)
                or df.exceptAll(stored).take(1)):
            raise RuntimeError(f"Readback failed. Inspect tables before retrying: {written}")
    # Test runs must not contribute to production monitoring.
    if historical:
        return written
    # Log only aggregates once both writers and their readback checks succeed.
    for role, groups in counts.items():
        size = sum(groups.values())
        metrics = {"S_scoring_df_record_count": size, "S_scoring_rowcount": size,
                   "S_scoring_prediction_count_0": groups.get(0, 0),
                   "S_scoring_prediction_count_1": groups.get(1, 0),
                   "S_scoring_missing_pct_p1": 0.0}
        for metric, value in metrics.items():
            log_metrics(model_name=models[role]["meta"].model_name, metric_name=metric,
                        metric_value=value, batch_process_id=batch_id)
    return written
