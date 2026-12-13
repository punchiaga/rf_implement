# Databricks notebook source
# MAGIC %md
# MAGIC # RFC Stage 2 | Read-only Round 4 checks
# MAGIC Run in the Stage 1 environment. No fitting, registration, or Test scoring.
# MAGIC The monthly source is a candidate from z1.1. Confirm its history and label maturity before fitting.

# COMMAND ----------
import json
import mlflow
import numpy as np
import pandas as pd
from pyspark.sql import functions as F

mlflow.set_registry_uri("databricks-uc")
RUN = "ee3243e5d1ef42fe8e985945c85bc831"
BASE = "bdp4_prod_ml_build.hi_customer_right_fit_cover_data.hi_right_fit_cover"
NAME = BASE + "_uncalibrated"
VERSION = "1"
URI = f"models:/{NAME}/{VERSION}"
SOURCE = "bdp4_prod_ml_build.hi_customer_right_fit_cover_data.rfc_training_20261119034822_test_3_NS_v2"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def artifact(path):
    return mlflow.artifacts.load_dict(f"runs:/{RUN}/{path}.json")


summary = artifact("summary/final_training_summary")
contract = artifact("model_contract/pre_test_freeze")
tables = artifact("lineage/source_tables")
columns = artifact("feature_contract/selected_features")["selected_features"]
manifest_table = tables["manifest"]
require(summary["main_run_id"] == RUN and summary["registered_model_name"] == NAME
        and str(summary["registered_model_version"]) == VERSION, "Unexpected model lineage")
require(summary["final_model_uri"] == "models:/m-514e078f73ab4b67af9970bd863c8aa6",
        "Unexpected Round 4 model artifact")
require(contract["selected_probability_method"] == "stage1"
        and contract["negative_sampling_rate"] == 0.4, "Check prior correction")
require(len(columns) == len(set(columns)) == contract["raw_feature_count"] == 140,
        "Unexpected feature contract")
version_info = mlflow.tracking.MlflowClient().get_model_version(NAME, VERSION)
require(version_info.run_id == RUN, f"Check UC source run {version_info.run_id}")
stage1 = mlflow.pyfunc.load_model(URI)
schema = stage1.metadata.get_input_schema()
require(schema and schema.input_names() == columns, "Signature differs from training")
print("Stage 1 verified", URI, RUN)
print("Manifest", manifest_table)
print("Candidate monthly source", SOURCE)

# COMMAND ----------
# DBTITLE 1,Check Validation policy coverage and monthly keys
manifest = spark.table(manifest_table).select("policy_id", "dataset")
require(not manifest.filter(F.col("policy_id").isNull() | F.col("dataset").isNull()
                            | ~F.col("dataset").isin("train", "validation", "test")).take(1),
        "Invalid manifest assignment")
require(not manifest.groupBy("policy_id").count().filter("count > 1").take(1),
        "Repeated policy in manifest")
policies = manifest.filter("dataset = 'validation'").select("policy_id")
expected = policies.count()
require(expected == 182888, f"Round 4 expected 182888 validation policies, found {expected}")
source = spark.table(SOURCE)
keys = ["policy_id", "effective_dttm", "target"]
missing = set(keys + columns) - set(source.columns)
require(not missing, f"Missing source fields: {sorted(missing)}")
validation = source.join(policies, "policy_id", "left_semi").select(*keys, *columns)
month = F.date_format("effective_dttm", "yyyy-MM")
bad = F.col("target").isNull() | ~F.col("target").isin(0, 1) | month.isNull()
stats = validation.agg(
    F.count("*").alias("rows"), F.countDistinct("policy_id").alias("policies"),
    F.countDistinct("policy_id", month).alias("policy_months"),
    F.sum(bad.cast("long")).alias("invalid"), F.avg("target").alias("rate"),
    F.min("effective_dttm").alias("first"), F.max("effective_dttm").alias("last")
).first().asDict()
print(json.dumps(stats, default=str, indent=2))
require(stats["policies"] == expected and stats["rows"] == stats["policy_months"]
        and stats["invalid"] == 0 and 0 < stats["rate"] < 1,
        "Check missing policies, duplicate policy-months or labels")
monthly = validation.groupBy(month.alias("month")).agg(
    F.count("*").alias("rows"), F.sum("target").alias("positives"),
    F.avg("target").alias("observed_rate")).orderBy("month")
monthly.show(100, truncate=False)

# COMMAND ----------
# DBTITLE 1,Verify prediction interface on Validation only
sample = validation.select(*columns).limit(1000).toPandas()
for spec in schema.inputs:
    if spec.type.name == "double":
        x = sample[spec.name]
        if pd.api.types.is_object_dtype(x) or pd.api.types.is_string_dtype(x):
            x = x.map(lambda v: {"Y": 1., "N": 0.}.get(v.strip().upper(), v)
                      if isinstance(v, str) else v)
        sample[spec.name] = pd.to_numeric(x, errors="raise").astype("float64")
pred = stage1.predict(sample)
require(len(pred) == len(sample) and {"raw_probability", "stage1_probability",
        "probability"}.issubset(pred.columns), "Unexpected prediction schema")
raw = pred["raw_probability"].to_numpy(dtype=float)
p = pred["stage1_probability"].to_numpy(dtype=float)
require(np.isfinite(raw).all() and ((raw >= 0) & (raw <= 1)).all()
        and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(), "Invalid probabilities")
np.testing.assert_allclose(p, 0.4 * raw / (1 - raw + 0.4 * raw), rtol=1e-6, atol=1e-8)
np.testing.assert_allclose(p, pred["probability"], rtol=1e-6, atol=1e-8)
print("PASS", len(p), "Validation predictions. Stage 2 input is stage1_probability.")
