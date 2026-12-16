# Databricks notebook source
# MAGIC %md
# MAGIC # Right Fit Cover | Prepare scoring data
# MAGIC Use the day before the BupaML batch timestamp at 20:30 UTC, following Switcher.
# MAGIC Prepare one row per eligible policy. The RFC scoring notebook consumes this batch.
# MAGIC Set batch_process_dttm for a historical date. Leave batch_process_id blank to derive it.
# MAGIC Run from src/prep with the RFC BupaML metadata available.

# COMMAND ----------

# MAGIC %pip install bupaml==2.1.6.dev2 cloudpickle==3.0.0

# COMMAND ----------

dbutils.widgets.removeAll()
dbutils.library.restartPython()

# COMMAND ----------

spark.conf.set("spark.sql.adaptive.enabled", "true")

# COMMAND ----------

dbutils.widgets.text("batch_process_dttm","")
dbutils.widgets.text("batch_process_id", "")
dbutils.widgets.text("user_prefix", "")
dbutils.widgets.text("lakehouse_catalog","bdp4_prod_lh")
dbutils.widgets.text("fs_schema","ml_hi_feature_store")
dbutils.widgets.text("ml_catalog","bdp4_prod_ml_build")
dbutils.widgets.text("ml_schema","hi_customer_right_fit_cover_data")
dbutils.widgets.text("model_name", "rfc")

# COMMAND ----------

batch_process_id = dbutils.widgets.get("batch_process_id")
user_prefix = dbutils.widgets.get("user_prefix")
lakehouse_catalog = dbutils.widgets.get("lakehouse_catalog")
ml_catalog = dbutils.widgets.get("ml_catalog")
ml_schema = dbutils.widgets.get("ml_schema")
fs_schema = dbutils.widgets.get("fs_schema")
model_name = dbutils.widgets.get("model_name")

print(f"Lakehouse Catalog: {lakehouse_catalog}, ML Catalog: {ml_catalog}, ML Schema: {ml_schema}")

# COMMAND ----------

from datetime import timedelta
from BupaML import BupaModel
from BupaML.ml.metrics import log_metrics
from BupaML.ml.utils import write_input_table, generate_batch_process_dttm
from databricks.feature_engineering import FeatureLookup
from databricks.feature_engineering.client import FeatureEngineeringClient
from pyspark.sql import functions as F
from pyspark.sql.functions import col, lit, to_date, when, floor, datediff, to_timestamp

# COMMAND ----------

client = FeatureEngineeringClient()

# COMMAND ----------

# DBTITLE 1,Resolve the RFC scoring input metadata
# Keep the RFC widget shorthand and use its configured model metadata file.
logging_prefix = "PS_"
metadata_name = "hi_right_fit_cover" if model_name == "rfc" else model_name
model_meta = BupaModel(model_name=metadata_name, catalog=ml_catalog)
model_meta.print_model_summary(include_bus_meta=True)

# COMMAND ----------

# DBTITLE 1,Resolve the scoring batch
batch_process_dttm = generate_batch_process_dttm(dbutils.widgets.get("batch_process_dttm"), return_tz="datetime")

if dbutils.widgets.get("batch_process_id"):
    batch_process_id = dbutils.widgets.get("batch_process_id")
else:
    batch_process_id = batch_process_dttm.strftime("%Y%m%d%H%M%S")


print(f"batch_process_id: {batch_process_id}")
print(f"batch_process_dttm: {batch_process_dttm}")

# COMMAND ----------

# DBTITLE 1,Select the previous day's policy snapshot
"""Resolve the one effective timestamp shared by the entity, lookups and rates.

Inputs:
    BupaML batch timestamp.
Outputs:
    ISO policy date and the Switcher scoring timestamp in UTC.
"""
# Use the batch date so a historical replay does not depend on today's date.
yesterday_date = (batch_process_dttm - timedelta(days=1)).date()
as_of_date = yesterday_date.isoformat()
yesterday = f"{as_of_date}T20:30:00.000+00:00"
print("Scoring snapshot", yesterday)

# COMMAND ----------

# MAGIC %md
# MAGIC # Global Entity table Creation

# COMMAND ----------

# DBTITLE 1,Config
# RFC eligibility settings
config = {
    # Scope filters (applied at entity build)
    "portfolios": ["Domestic Retail", "Domestic Corporate"],
    "policy_statuses": ["active", "suspended"],
    "financial_statuses": ["A", "G"],

    # Tenure exclusion (applied at entity build, default OFF pending decision)
    # If we restrict new members from changing cover for X months after join,
    # use the same eligibility rule for training and scoring.
    "apply_tenure_exclusion": False,
    "min_tenure_months": 0,
}

print(f"Lakehouse Catalog: {lakehouse_catalog}")
print(f"ML Catalog: {ml_catalog}")
print(f"ML Schema: {ml_schema}")

# COMMAND ----------

portfolios_sql = ", ".join([f"'{p}'" for p in config["portfolios"]])
statuses_sql = ", ".join([f"'{s}'" for s in config["policy_statuses"]])

# COMMAND ----------

# DBTITLE 1,Prod Hist - New
# CHANGE V2 (perf): Window is needed for the deterministic de-dup added at the end of create_policy_product_hist_rfc.
from pyspark.sql.window import Window

# CHANGE 2026-11-20 (NS): Now also supplies the 23 product/premium columns for scoring, replacing the
# ml_hi_feature_store.policy_productpremium lookup, whose history only starts 2025-11-24 (Jan–Oct 2025 were null).

def create_policy_product_hist_rfc(effective_date):
    """
    Build RFC entity snapshot for a given date.

    Filters applied:
    - Business_Effective_Dttm <= effective_date <= Business_Expiry_Dttm (policy active at snapshot)
    - Policy_Status_Cd in ('active', 'suspended')
    - Portfolio_Dsc NOT LIKE 'International %' OR NULL (Ambulance Only)
    - Financial status A or G (via INNER JOIN)
    - Tenure exclusion (optional, config-driven)

    Output grain: policy_id + effective_date.
    Also supplies the 23 product/premium columns used in training (Option B),
    replacing the ml_hi_feature_store.policy_productpremium FeatureLookup.
    """
    portfolios_sql = ", ".join([f"'{p}'" for p in config["portfolios"]])
    statuses_sql = ", ".join([f"'{s}'" for s in config["policy_statuses"]])

    # --------------------------------------------------------------------
    # Gold policy product hist + scope filters
    # --------------------------------------------------------------------
    policy_hist_df = (
        spark.table(f"{lakehouse_catalog}.gld_policy_vw.dim_hi_policy_product_hist")
            # CHANGE V2 (perf): compare the raw columns instead of to_date(date_format(col)) so Delta can skip files.
            # Same result: effective date <= snapshot  <=>  effective_dttm < snapshot + 1 day.
            .filter(F.col("Business_Effective_Dttm") < F.date_add(F.lit(effective_date).cast("date"), 1))
            .filter(F.col("Business_Expiry_Dttm") >= F.lit(effective_date).cast("date"))
            .filter(f"Policy_Status_Cd in ({statuses_sql})")
            .filter(f"(Portfolio_Dsc  NOT LIKE 'International %' OR Portfolio_Dsc IS NULL)")
            .selectExpr(
                f"CAST('{effective_date}' AS DATE) as effective_date",
                "CAST(Policy_Id AS INT) as policy_id",
                "to_date(date_format(Business_Effective_Dttm, 'yyyy-MM-dd')) as Business_Effective_Dttm",
                "to_date(date_format(Business_Expiry_Dttm, 'yyyy-MM-dd')) as Business_Expiry_Dttm",
                "Policy_Start_Dt",
                "Policy_End_Dt",
                "Policy_Status_Cd",
                "case when Portfolio_Dsc is null then 'Ambulance Only' else Portfolio_Dsc end as Portfolio_Dsc",
                "Package_Dsc",
                "Hospital_Product_Id",
                "Hospital_Product_Rank",
                "Extras_Product_Id",
                "Extras_Product_Rank",
                "Pharmacy_Product_Id",
                "Pharmacy_Product_Rank",
                "Ambulance_Product_Id",
                "Ambulance_Product_Rank",
                "Cover_Type",
                "Family_Type",
                """CASE
                     WHEN Family_Type = 'Single Parent' THEN 'U'
                     WHEN Family_Type = 'Family Plus' THEN 'Z'
                     WHEN Family_Type = 'Couple' THEN 'C'
                     WHEN Family_Type = 'Single Parent Plus' THEN 'R'
                     WHEN Family_Type = 'Family' THEN 'F'
                     WHEN Family_Type = 'Single' THEN 'S'
                     WHEN Family_Type = 'Not specified' THEN 'NS'
                     ELSE NULL
                   END AS Family_Type_Code""",
                "Fund_No",
                "Package_Cd"
            )
    )

    # --------------------------------------------------------------------
    # Financial status filter (INNER JOIN to enforce A/G)
    # --------------------------------------------------------------------
    fin_status_df = (
        spark.table(f"{lakehouse_catalog}.ml_hi_feature_store.policy_memberfinancialstatus")
            # CHANGE V2 (perf): range predicate on the raw timestamp (was to_date(effective_dttm) == date) so file skipping works.
            .filter((F.col("effective_dttm") >= F.lit(effective_date).cast("date"))
                    & (F.col("effective_dttm") < F.date_add(F.lit(effective_date).cast("date"), 1)))
            .filter(F.col("policy_member_financial_status").isin(config["financial_statuses"]))
            .select("policy_id", "policy_member_financial_status")
    )

    filtered_df = policy_hist_df.alias("a").join(
        fin_status_df.alias("f"),
        F.col("a.policy_id") == F.col("f.policy_id"),
        how="inner"
    ).select("a.*", "f.policy_member_financial_status")

    # --------------------------------------------------------------------
    # Tenure exclusion (optional)
    # --------------------------------------------------------------------
    if config["apply_tenure_exclusion"]:
        min_tenure_days = config["min_tenure_months"] * 30
        filtered_df = filtered_df.filter(
            F.datediff(F.lit(effective_date), F.col("Policy_Start_Dt")) >= min_tenure_days
        )
        print(f"  Tenure exclusion applied: min_tenure_months={config['min_tenure_months']}")

    # --------------------------------------------------------------------
    # Base rate join (Annual_Base_Rate_Amt + premium business dates)
    # --------------------------------------------------------------------
    base_rate_df = (
        spark.table(f"{lakehouse_catalog}.slv_product.hi_package_standard_base_rate")
            .filter("edp_is_current = true")
            .filter("edp_record_type <> 'D'")
            .select(
                "Fund_No",
                "Package_Cd",
                "Family_Type_Cd",
                "Business_Effective_Dttm",
                "Business_Expiry_Dttm",
                "Annual_Base_Rate_Amt"
            )
    )

    # CHANGE V2 (perf): broadcast the small base-rate table so the range join does not shuffle the policy side.
    joined_df = filtered_df.alias("a").join(
        F.broadcast(base_rate_df.alias("b")),
        (F.col("a.Fund_No") == F.col("b.Fund_No")) &
        (F.col("a.Package_Cd") == F.col("b.Package_Cd")) &
        (F.col("a.Family_Type_Code") == F.col("b.Family_Type_Cd")) &
        (F.col("a.effective_date").between(F.col("b.Business_Effective_Dttm"), F.col("b.Business_Expiry_Dttm"))),
        how="left"
    ).select(
        "a.*",
        "b.Annual_Base_Rate_Amt",
        F.col("b.Business_Effective_Dttm").alias("Prem_Business_Effective_Dttm"),   # <<< NEW
        F.col("b.Business_Expiry_Dttm").alias("Prem_Business_Expiry_Dttm"),         # <<< NEW
    )

    # CHANGE V2 (perf/correctness): replaced the wide .distinct() shuffle with a one-row-per-policy de-dup
    # (latest business-effective row wins). Overlapping base-rate periods can no longer duplicate a policy/date,
    # which previously only surfaced at the late row-count assert.
    dedup_window = Window.partitionBy("policy_id").orderBy(
        F.col("Business_Effective_Dttm").desc(),
        F.col("Business_Expiry_Dttm").desc(),
        F.col("Prem_Business_Effective_Dttm").desc_nulls_last(),
    )
    joined_df = (joined_df
        .withColumn("_rn", F.row_number().over(dedup_window))
        .filter("_rn = 1")
        .drop("_rn"))

    return joined_df


# CHANGE 2026-11-20 (NS): added premium business dates from the base rate table -> policy_premium_business_*_dttm.


# COMMAND ----------

# DBTITLE 1,Materialise the single RFC scoring population
# Keep the RFC eligibility and premium rules, applying one scoring timestamp.
entity_tbl = f"{ml_catalog}.{ml_schema}.rfc_score_entity_policy_{batch_process_id}_wrk"
snapshot_df = create_policy_product_hist_rfc(as_of_date).withColumn(
    "effective_dttm", to_timestamp(lit(yesterday))
)
(
    snapshot_df.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(entity_tbl)
)
entity_policy_member_rfc_df = spark.table(entity_tbl)


# COMMAND ----------

# DBTITLE 1,duplicate test
# CHANGE V2 (correctness): the duplicate check was commented out in V1, so duplicates only failed at the very
# end of the pipeline. It is now active and runs right after the entity is built (one cheap aggregation).
dup_cnt = (entity_policy_member_rfc_df
           .groupBy("policy_id", "effective_date").count()
           .filter("count > 1").limit(1).count())
assert dup_cnt == 0, "Entity has >1 row per policy/date - investigate overlapping product history / base rate periods"


# COMMAND ----------

# DBTITLE 1,policy member rfc_df
entity_policy_member_rfc_df.createOrReplaceTempView("entity_policy_member_rfc_df")

# COMMAND ----------

# DBTITLE 1,Global Entity
# Keep the scoring keys separate from the RFC training entity view.
spark.sql("""CREATE OR REPLACE TEMPORARY VIEW rfc_scoring_entity AS
SELECT CAST(Policy_Id AS INT) AS policy_id, effective_dttm
FROM entity_policy_member_rfc_df
""")
spark.table("rfc_scoring_entity").createOrReplaceGlobalTempView("rfc_score_entity_policy")

# COMMAND ----------

# MAGIC %md
# MAGIC ### LHC features @ policy level

# COMMAND ----------

# DBTITLE 1,LHC
print(f"{ml_catalog}.{ml_schema}.rfc_score_policy_lhc_{batch_process_id}_wrk")

# COMMAND ----------

# DBTITLE 1,New

spark.sql(f"""create or replace table {ml_catalog}.{ml_schema}.rfc_score_policy_lhc_{batch_process_id}_wrk  as
with tab_1 as (
select
    a.effective_dttm,
    a.policy_member_id,
    cast(split(a.policy_member_id, '-')[0] as int) as policy_id,
    cast(split(a.policy_member_id, '-')[1] as int) as person_id,
    a.policy_person_lhc_person_effective_age,
    a.policy_person_lhc_person_per,
    a.policy_person_lhc_membership_avg_per,
    to_date(a.policy_person_lhc_person_expiry_date, 'yyyyMMdd') as policy_person_lhc_person_expiry_date,
    to_date(a.policy_person_lhc_membership_expiry_date, 'yyyyMMdd') as policy_person_lhc_membership_expiry_date

from {ml_catalog}.{ml_schema}.RFC_policy_member_membershiplifetimehealthcover a

inner join  global_temp.rfc_score_entity_policy b  -- rollup_entity_policy b  TEST
on to_date(a.effective_dttm) = to_date(b.effective_dttm)
and  cast(split(a.policy_member_id, '-')[0] as int) = b.policy_id
where a.policy_person_lhc_person_effective_age is not null
  and a.policy_person_lhc_person_effective_age > 0

),
tab_2 as (
  select
    effective_dttm,
    policy_id,
    count(distinct person_id) as lhc_persons_cnt,
    min(policy_person_lhc_person_effective_age) as min_lhc_person_age,
    max(policy_person_lhc_person_effective_age) as max_lhc_person_age,
    avg(policy_person_lhc_person_effective_age) as avg_lhc_person_age,
    min(policy_person_lhc_person_per) as min_lhc_person,
    max(policy_person_lhc_person_per) as max_lhc_person,
    avg(policy_person_lhc_person_per) as avg_lhc_person,
    min(policy_person_lhc_person_expiry_date) as min_policy_person_lhc_person_expiry_date,
    max(policy_person_lhc_person_expiry_date) as max_policy_person_lhc_person_expiry_date,
    min(policy_person_lhc_membership_expiry_date) as policy_person_lhc_membership_expiry_date
  from tab_1
  group by effective_dttm, policy_id
),
ranked as (
  select *,
    row_number() over (partition by effective_dttm, policy_id order by policy_id) as rn
  from tab_2
),
final_lhc as (
select *,
  datediff(min_policy_person_lhc_person_expiry_date, to_date(effective_dttm)) as days_to_min_lhc_person_expiry_date,
  datediff(max_policy_person_lhc_person_expiry_date, to_date(effective_dttm)) as days_to_max_lhc_person_expiry_date,
  datediff(policy_person_lhc_membership_expiry_date, to_date(effective_dttm)) as days_to_lhc_membership_expiry_date
from ranked
where rn = 1
order by policy_id
)
select a.policy_id, a.effective_dttm,
b.* EXCEPT (policy_id, effective_dttm, rn)
from global_temp.rfc_score_entity_policy as a --only left to spine
    left join  final_lhc as  b
on  a.policy_id = b.policy_id
and to_date(a.effective_dttm) = to_date(b.effective_dttm)
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Age features @ policy level

# COMMAND ----------

# DBTITLE 1,Age
print(f"Creating work table {ml_catalog}.{ml_schema}.rfc_score_policy_age_{batch_process_id}_wrk")


# COMMAND ----------

# DBTITLE 1,new

spark.sql(f"""
CREATE OR REPLACE TABLE {ml_catalog}.{ml_schema}.rfc_score_policy_age_{batch_process_id}_wrk  AS

WITH base AS (
  SELECT
    a.effective_dttm,
    CAST(SPLIT(a.policy_member_id, '-')[0] AS INT) AS policy_id,
    CAST(SPLIT(a.policy_member_id, '-')[1] AS INT) AS person_id,
    a.policy_person_adult_child,
    a.policy_person_is_female,
    a.policy_person_min_age,
    a.policy_person_max_age,
    a.policy_person_without_contributor_adult_age_max,
    a.policy_person_without_contributor_adult_age_min,
    a.policy_person_avg_age,
    a.policy_person_adult_age_min,
    a.policy_person_adult_age_max,
    a.policy_person_female_child_age_max,
    a.policy_person_female_adult_age_max,
    a.policy_person_female_adult_age_min,
    a.policy_person_female_child_age_min,
    a.policy_person_male_child_age_max,
    a.policy_person_male_adult_age_max,
    a.policy_person_male_adult_age_min,
    a.policy_person_male_child_age_min,
    a.policy_person_child_age_min,
    a.policy_person_child_age_max,
    a.policy_person_contributor_age
  FROM {ml_catalog}.{ml_schema}.rfc_policy_member_personalattributes a
),

filtered AS (
  SELECT /*+ BROADCAST(b) */
    b.effective_dttm AS b_effective_dttm,
    b.policy_id AS b_policy_id,
    base.*
  FROM base
  INNER JOIN global_temp.rfc_score_entity_policy b
    ON base.policy_id = b.policy_id
   AND DATE(base.effective_dttm) = DATE(b.effective_dttm)
  WHERE base.policy_person_contributor_age IS NOT NULL
),

aggregated AS (
  SELECT
    b_effective_dttm AS effective_dttm,
    b_policy_id AS policy_id,

    MAX(policy_person_contributor_age) AS contributor_age,
    MAX(policy_person_min_age) AS min_age,
    MAX(policy_person_max_age) AS max_age,

    MAX(policy_person_without_contributor_adult_age_max)
      AS without_contributor_adult_age_max,

    MAX(policy_person_without_contributor_adult_age_min)
      AS without_contributor_adult_age_min,

    MAX(policy_person_avg_age) AS avg_age,

    MAX(policy_person_adult_age_min) AS adult_age_min,
    MAX(policy_person_adult_age_max) AS adult_age_max,

    MAX(policy_person_female_child_age_max) AS female_child_age_max,
    MAX(policy_person_female_adult_age_max) AS female_adult_age_max,
    MAX(policy_person_female_adult_age_min) AS female_adult_age_min,
    MAX(policy_person_female_child_age_min) AS female_child_age_min,

    MAX(policy_person_male_child_age_max) AS male_child_age_max,
    MAX(policy_person_male_adult_age_max) AS male_adult_age_max,
    MAX(policy_person_male_adult_age_min) AS male_adult_age_min,
    MAX(policy_person_male_child_age_min) AS male_child_age_min,

    MAX(policy_person_child_age_min) AS child_age_min,
    MAX(policy_person_child_age_max) AS child_age_max,

    COUNT(CASE
        WHEN policy_person_adult_child = 'adult'
         AND policy_person_is_female = 'Y'
        THEN 1
    END) AS female_adult_cnt

  FROM filtered
  GROUP BY b_effective_dttm, b_policy_id
)

SELECT
  a.policy_id,
  a.effective_dttm,
  b.* EXCEPT (policy_id, effective_dttm)
FROM global_temp.rfc_score_entity_policy a
LEFT JOIN aggregated b
  ON a.policy_id = b.policy_id
  AND TO_DATE(a.effective_dttm) = TO_DATE(b.effective_dttm)
""")

# COMMAND ----------

print(f"Creating work table {ml_catalog}.{ml_schema}.rfc_score_policy_sales_channel_{batch_process_id}_wrk")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Sales channel @ policy level

# COMMAND ----------

# DBTITLE 1,Sales Channel

# NOTE: THE feature policy_person_sales_channel_code kept in the script it might be easier in modelling NS
# for one-hot-encoding it might be easier

# Sales channel @ policy level


spark.sql(f"""
CREATE OR REPLACE TABLE {ml_catalog}.{ml_schema}.rfc_score_policy_sales_channel_{batch_process_id}_wrk  AS

WITH base AS (
  SELECT
    a.effective_dttm,
    CAST(SPLIT(a.policy_member_id, '-')[0] AS INT) AS policy_id,
    a.policy_person_sales_channel_name AS sales_channel_name,
    a.policy_person_sales_channel_code AS sales_channel_code
  FROM {ml_catalog}.{ml_schema}.RFC_policy_member_saleschannel a
  WHERE a.policy_person_sales_channel_name IS NOT NULL
),

filtered AS (
  SELECT /*+ BROADCAST(b) */
    b.policy_id,
    b.effective_dttm,
    base.sales_channel_name,
    base.sales_channel_code
  FROM base
  INNER JOIN global_temp.rfc_score_entity_policy b
    ON base.policy_id = b.policy_id
   AND DATE(base.effective_dttm) = DATE(b.effective_dttm)
),

aggregated AS (
  SELECT
    effective_dttm,
    policy_id,
    FIRST(sales_channel_name, TRUE) AS sales_channel_name,
    FIRST(sales_channel_code, TRUE) AS sales_channel_code
  FROM filtered
  GROUP BY effective_dttm, policy_id
)

SELECT
  a.policy_id,
  a.effective_dttm,
  b.sales_channel_name,
  b.sales_channel_code
FROM global_temp.rfc_score_entity_policy a
LEFT JOIN aggregated b
  ON a.policy_id = b.policy_id
 AND TO_DATE(a.effective_dttm) = TO_DATE(b.effective_dttm)
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Hugo Inbound Interactions @ policy level

# COMMAND ----------

# DBTITLE 1,Hugo Inbound Interactions
print(f"{ml_catalog}.{ml_schema}.rfc_score_policy_hugo_interactions_{batch_process_id}_wrk")

# COMMAND ----------

# DBTITLE 1,New
# Hugo Inbound Interactions @ policy level

spark.sql(f"""
CREATE OR REPLACE TABLE  {ml_catalog}.{ml_schema}.rfc_score_policy_hugo_interactions_{batch_process_id}_wrk  AS
WITH tab_1 AS (
  SELECT DISTINCT
        person_id,
        policy_id,
        policy_start_dt as START_DATE,
        policy_end_dt as END_DATE
    FROM {lakehouse_catalog}.slv_customer.hi_insured_person
    WHERE edp_is_current = true
      AND edp_record_type <> 'D'
      AND is_ceased_ind = 0
),

tab_2 AS (
  SELECT DISTINCT
    t1.effective_dttm,
    t2.policy_id,
    t1.person_id,

    COALESCE(t1.person_call_customer_service_cnt_1_month, 0) AS call_customer_service_cnt_1_month,
    COALESCE(t1.person_call_customer_service_cnt_3_month, 0) AS call_customer_service_cnt_3_month,
    COALESCE(t1.person_call_customer_service_cnt_6_month, 0) AS call_customer_service_cnt_6_month,
    COALESCE(t1.person_call_customer_service_cnt_9_month, 0) AS call_customer_service_cnt_9_month,
    COALESCE(t1.person_call_customer_service_cnt_12_month, 0) AS call_customer_service_cnt_12_month,

    COALESCE(t1.person_call_cover_review_cnt_1_month, 0) AS call_cover_review_cnt_1_month,
    COALESCE(t1.person_call_cover_review_cnt_3_month, 0) AS call_cover_review_cnt_3_month,
    COALESCE(t1.person_call_cover_review_cnt_6_month, 0) AS call_cover_review_cnt_6_month,
    COALESCE(t1.person_call_cover_review_cnt_9_month, 0) AS call_cover_review_cnt_9_month,
    COALESCE(t1.person_call_cover_review_cnt_12_month, 0) AS call_cover_review_cnt_12_month,

    COALESCE(t1.person_call_retention_cnt_1_month, 0) AS call_retention_cnt_1_month,
    COALESCE(t1.person_call_retention_cnt_3_month, 0) AS call_retention_cnt_3_month,
    COALESCE(t1.person_call_retention_cnt_6_month, 0) AS call_retention_cnt_6_month,
    COALESCE(t1.person_call_retention_cnt_9_month, 0) AS call_retention_cnt_9_month,
    COALESCE(t1.person_call_retention_cnt_12_month, 0) AS call_retention_cnt_12_month,

    COALESCE(t1.person_call_sales_cnt_1_month, 0) AS call_sales_cnt_1_month,
    COALESCE(t1.person_call_sales_cnt_3_month, 0) AS call_sales_cnt_3_month,
    COALESCE(t1.person_call_sales_cnt_6_month, 0) AS call_sales_cnt_6_month,
    COALESCE(t1.person_call_sales_cnt_9_month, 0) AS call_sales_cnt_9_month,
    COALESCE(t1.person_call_sales_cnt_12_month, 0) AS call_sales_cnt_12_month,

    COALESCE(t1.person_call_other_cnt_1_month, 0) AS call_other_cnt_1_month,
    COALESCE(t1.person_call_other_cnt_3_month, 0) AS call_other_cnt_3_month,
    COALESCE(t1.person_call_other_cnt_6_month, 0) AS call_other_cnt_6_month,
    COALESCE(t1.person_call_other_cnt_9_month, 0) AS call_other_cnt_9_month,
    COALESCE(t1.person_call_other_cnt_12_month, 0) AS call_other_cnt_12_month,

    COALESCE(t1.person_messaging_cnt_1_month, 0) AS messaging_cnt_1_month,
    COALESCE(t1.person_messaging_cnt_3_month, 0) AS messaging_cnt_3_month,
    COALESCE(t1.person_messaging_cnt_6_month, 0) AS messaging_cnt_6_month,
    COALESCE(t1.person_messaging_cnt_9_month, 0) AS messaging_cnt_9_month,
    COALESCE(t1.person_messaging_cnt_12_month, 0) AS messaging_cnt_12_month,

    COALESCE(t1.person_email_cnt_1_month, 0) AS email_cnt_1_month,
    COALESCE(t1.person_email_cnt_3_month, 0) AS email_cnt_3_month,
    COALESCE(t1.person_email_cnt_6_month, 0) AS email_cnt_6_month,
    COALESCE(t1.person_email_cnt_9_month, 0) AS email_cnt_9_month,
    COALESCE(t1.person_email_cnt_12_month, 0) AS email_cnt_12_month,

    COALESCE(t1.person_retail_visit_cnt_1_month, 0) AS retail_visit_cnt_1_month,
    COALESCE(t1.person_retail_visit_cnt_3_month, 0) AS retail_visit_cnt_3_month,
    COALESCE(t1.person_retail_visit_cnt_6_month, 0) AS retail_visit_cnt_6_month,
    COALESCE(t1.person_retail_visit_cnt_9_month, 0) AS retail_visit_cnt_9_month,
    COALESCE(t1.person_retail_visit_cnt_12_month, 0) AS retail_visit_cnt_12_month,

    COALESCE(t1.person_mybupa_login_cnt_1_month, 0) AS mybupa_login_cnt_1_month,
    COALESCE(t1.person_mybupa_login_cnt_3_month, 0) AS mybupa_login_cnt_3_month,
    COALESCE(t1.person_mybupa_login_cnt_6_month, 0) AS mybupa_login_cnt_6_month,
    COALESCE(t1.person_mybupa_login_cnt_9_month, 0) AS mybupa_login_cnt_9_month,
    COALESCE(t1.person_mybupa_login_cnt_12_month, 0) AS mybupa_login_cnt_12_month,

    COALESCE(t1.person_web_cnt_1_month, 0) AS web_cnt_1_month,
    COALESCE(t1.person_web_cnt_3_month, 0) AS web_cnt_3_month,
    COALESCE(t1.person_web_cnt_6_month, 0) AS web_cnt_6_month,
    COALESCE(t1.person_web_cnt_9_month, 0) AS web_cnt_9_month,
    COALESCE(t1.person_web_cnt_12_month, 0) AS web_cnt_12_month

  FROM {ml_catalog}.{ml_schema}.rfc_person_hugoinboundinteractions t1

  LEFT JOIN tab_1 t2
    ON t1.person_id = t2.person_id
    AND TO_DATE(t2.START_DATE) <= TO_DATE(t1.effective_dttm)
    AND (TO_DATE(t2.END_DATE) >= TO_DATE(t1.effective_dttm)  OR t2.END_DATE IS NULL )
),

agg AS (
  SELECT DISTINCT
    a.effective_dttm,
    a.policy_id,

    SUM(a.call_customer_service_cnt_1_month) AS call_customer_service_cnt_1_month,
    SUM(a.call_customer_service_cnt_3_month) AS call_customer_service_cnt_3_month,
    SUM(a.call_customer_service_cnt_6_month) AS call_customer_service_cnt_6_month,
    SUM(a.call_customer_service_cnt_9_month) AS call_customer_service_cnt_9_month,
    SUM(a.call_customer_service_cnt_12_month) AS call_customer_service_cnt_12_month,

    SUM(a.call_cover_review_cnt_1_month) AS call_cover_review_cnt_1_month,
    SUM(a.call_cover_review_cnt_3_month) AS call_cover_review_cnt_3_month,
    SUM(a.call_cover_review_cnt_6_month) AS call_cover_review_cnt_6_month,
    SUM(a.call_cover_review_cnt_9_month) AS call_cover_review_cnt_9_month,
    SUM(a.call_cover_review_cnt_12_month) AS call_cover_review_cnt_12_month,

    SUM(a.call_retention_cnt_1_month) AS call_retention_cnt_1_month,
    SUM(a.call_retention_cnt_3_month) AS call_retention_cnt_3_month,
    SUM(a.call_retention_cnt_6_month) AS call_retention_cnt_6_month,
    SUM(a.call_retention_cnt_9_month) AS call_retention_cnt_9_month,
    SUM(a.call_retention_cnt_12_month) AS call_retention_cnt_12_month,

    SUM(a.call_sales_cnt_1_month) AS call_sales_cnt_1_month,
    SUM(a.call_sales_cnt_3_month) AS call_sales_cnt_3_month,
    SUM(a.call_sales_cnt_6_month) AS call_sales_cnt_6_month,
    SUM(a.call_sales_cnt_9_month) AS call_sales_cnt_9_month,
    SUM(a.call_sales_cnt_12_month) AS call_sales_cnt_12_month,

    SUM(a.call_other_cnt_1_month) AS call_other_cnt_1_month,
    SUM(a.call_other_cnt_3_month) AS call_other_cnt_3_month,
    SUM(a.call_other_cnt_6_month) AS call_other_cnt_6_month,
    SUM(a.call_other_cnt_9_month) AS call_other_cnt_9_month,
    SUM(a.call_other_cnt_12_month) AS call_other_cnt_12_month,

    SUM(a.messaging_cnt_1_month) AS messaging_cnt_1_month,
    SUM(a.messaging_cnt_3_month) AS messaging_cnt_3_month,
    SUM(a.messaging_cnt_6_month) AS messaging_cnt_6_month,
    SUM(a.messaging_cnt_9_month) AS messaging_cnt_9_month,
    SUM(a.messaging_cnt_12_month) AS messaging_cnt_12_month,

    SUM(a.email_cnt_1_month) AS email_cnt_1_month,
    SUM(a.email_cnt_3_month) AS email_cnt_3_month,
    SUM(a.email_cnt_6_month) AS email_cnt_6_month,
    SUM(a.email_cnt_9_month) AS email_cnt_9_month,
    SUM(a.email_cnt_12_month) AS email_cnt_12_month,

    SUM(a.retail_visit_cnt_1_month) AS retail_visit_cnt_1_month,
    SUM(a.retail_visit_cnt_3_month) AS retail_visit_cnt_3_month,
    SUM(a.retail_visit_cnt_6_month) AS retail_visit_cnt_6_month,
    SUM(a.retail_visit_cnt_9_month) AS retail_visit_cnt_9_month,
    SUM(a.retail_visit_cnt_12_month) AS retail_visit_cnt_12_month,

    SUM(a.mybupa_login_cnt_1_month) AS mybupa_login_cnt_1_month,
    SUM(a.mybupa_login_cnt_3_month) AS mybupa_login_cnt_3_month,
    SUM(a.mybupa_login_cnt_6_month) AS mybupa_login_cnt_6_month,
    SUM(a.mybupa_login_cnt_9_month) AS mybupa_login_cnt_9_month,
    SUM(a.mybupa_login_cnt_12_month) AS mybupa_login_cnt_12_month,

    SUM(a.web_cnt_1_month) AS web_cnt_1_month,
    SUM(a.web_cnt_3_month) AS web_cnt_3_month,
    SUM(a.web_cnt_6_month) AS web_cnt_6_month,
    SUM(a.web_cnt_9_month) AS web_cnt_9_month,
    SUM(a.web_cnt_12_month) AS web_cnt_12_month

  FROM tab_2 a

  INNER JOIN global_temp.rfc_score_entity_policy b
    ON TO_DATE(a.effective_dttm) = TO_DATE(b.effective_dttm)
    AND a.policy_id = b.policy_id
    WHERE a.policy_id IS NOT NULL

  GROUP BY
    a.effective_dttm,
    a.policy_id
),

ranked AS (
  SELECT
    *,
    ROW_NUMBER() OVER (
      PARTITION BY effective_dttm, policy_id
      ORDER BY effective_dttm DESC
    ) AS rn
  FROM agg
),

final_rank AS (
  SELECT *
  FROM ranked
  WHERE rn = 1
)

SELECT
  a.policy_id,
  a.effective_dttm,
  b.* EXCEPT (policy_id, effective_dttm, rn)
FROM global_temp.rfc_score_entity_policy a

LEFT JOIN final_rank b
  ON a.policy_id = b.policy_id
  AND TO_DATE(a.effective_dttm) = TO_DATE(b.effective_dttm)
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ### SEIFA @ policy level

# COMMAND ----------

# DBTITLE 1,Seifa
print(f"{ml_catalog}.{ml_schema}.rfc_score_policy_seifa_{batch_process_id}_wrk")

# COMMAND ----------

# DBTITLE 1,New
spark.sql(f"""
          CREATE OR REPLACE TABLE  {ml_catalog}.{ml_schema}.rfc_score_policy_seifa_{batch_process_id}_wrk  AS

with tab_1 as (
  select distinct
    a.effective_dttm,
    CAST(a.policy_person_membership_details_member_no as INT) as policy_id,
    a.policy_person_membership_details_person_id,
    a.policy_person_membership_details_membership_status,
    a.policy_person_membership_details_is_ceased,
    a.policy_person_membership_details_relationship,
    to_date(a.policy_person_membership_details_start_date, 'yyyyMMdd') as policy_person_membership_details_start_date,
    to_date(a.policy_person_membership_details_end_date, 'yyyyMMdd') as policy_person_membership_details_end_date
  from {ml_catalog}.{ml_schema}.rfc_policy_member_personmembershipdetails a
  inner join global_temp.rfc_score_entity_policy b
  on to_date(a.effective_dttm) = to_date(b.effective_dttm)
  and CAST(a.policy_person_membership_details_member_no as INT) = b.policy_id
  where a.policy_person_membership_details_is_ceased = 'N'
    and a.policy_person_membership_details_relationship = 'Contributor'
    and (
      (a.effective_dttm between to_date(a.policy_person_membership_details_start_date, 'yyyyMMdd') and to_date(a.policy_person_membership_details_end_date, 'yyyyMMdd'))
      or (a.effective_dttm >= to_date(a.policy_person_membership_details_start_date, 'yyyyMMdd') and to_date(a.policy_person_membership_details_end_date, 'yyyyMMdd') is null)
    )
),
joined as (
  select distinct
    t1.effective_dttm,
    t2.policy_id,
    t1.person_id,
    t2.policy_person_membership_details_relationship,
    t1.person_location_state,
    t1.person_irsd_score_2021 as irsd_score_2021,
    t1.person_irsd_decile_2021 as irsd_decile_2021,
    t1.person_irsad_score_2021 as irsad_score_2021,
    t1.person_irsad_decile_2021 as irsad_decile_2021,
    t1.person_ier_score_2021 as ier_score_2021,
    t1.person_ier_decile_2021 as ier_decile_2021,
    t1.person_ieo_score_2021 as ieo_score_2021,
    t1.person_ieo_decile_2021 as ieo_decile_2021
  from {ml_catalog}.{ml_schema}.RFC_person_seifasa1sa2  t1
  inner join tab_1 t2
  on t1.person_id = t2.policy_person_membership_details_person_id
    and to_date(t1.effective_dttm) = to_date(t2.effective_dttm)
  where t1.person_location_state is not null
),
final as (
  select *,
    row_number() over (partition by effective_dttm, policy_id order by policy_id) as rn
  from joined
),
final_rank as (
select * from final
where rn = 1
)
select
  a.policy_id,
  a.effective_dttm,
  b.* EXCEPT (policy_id, effective_dttm, rn)
from global_temp.rfc_score_entity_policy a
  left join final_rank b
    on a.policy_id = b.policy_id
    and TO_DATE(a.effective_dttm) = TO_DATE(b.effective_dttm)
""")


# COMMAND ----------

# MAGIC %md
# MAGIC # New RFC features to roll up
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC ### Complaints @ policy level
# MAGIC

# COMMAND ----------

print(f"{ml_catalog}.{ml_schema}.rfc_score_policy_complaints_{batch_process_id}_wrk")

# COMMAND ----------

# DBTITLE 1,proposed
# NOTE: The source table has been created for testing purpose only
# USE bdp4_prod_ml_build.hi_customer_right_fit_cover_data.rfc_person_complaintsfeatures

spark.sql(f"""create or replace table {ml_catalog}.{ml_schema}.rfc_score_policy_complaints_{batch_process_id}_wrk as
with tab_1 as (
  SELECT DISTINCT
        person_id,
        policy_id,
        policy_start_dt as START_DATE,
        policy_end_dt as END_DATE
    FROM {lakehouse_catalog}.slv_customer.hi_insured_person
    WHERE edp_is_current = true
      AND edp_record_type <> 'D'
      AND is_ceased_ind = 0
),
tab_2 as (
  select distinct
    t1.effective_dttm,
    t2.policy_id,
    -- t1.person_id,
    -- cast(SPLIT(policy_member_id, '-')[0] as int) AS policy_id,
    t1.person_id,

    -- Overall complaint counts by time window
        -- Overall complaint counts by time window
    coalesce(t1.person_complaint_7d, 0)                          AS complaint_cnt_7d,
    coalesce(t1.person_complaint_1m, 0)                          AS complaint_cnt_1m,
    coalesce(t1.person_complaint_3m, 0)                          AS complaint_cnt_3m,
    coalesce(t1.person_complaint_6m, 0)                          AS complaint_cnt_6m,
    coalesce(t1.person_complaint_12m, 0)                         AS complaint_cnt_12m,
    coalesce(t1.person_complaint_24m, 0)                         AS complaint_cnt_24m,
    coalesce(t1.person_complaint_5y, 0)                          AS complaint_cnt_5y,

    -- Escalated & active
    coalesce(t1.person_complaint_escalated_12m, 0)               AS complaint_escalated_cnt_12m,
    coalesce(t1.person_complaint_active_12m, 0)                  AS complaint_active_cnt_12m,

    -- Benefit
    coalesce(t1.person_complaint_benefit_12m, 0)                 AS complaint_benefit_cnt_12m,
    coalesce(t1.person_complaint_benefit_escalated_12m, 0)       AS complaint_benefit_escalated_cnt_12m,
    coalesce(t1.person_complaint_benefit_5y, 0)                  AS complaint_benefit_cnt_5y,

    -- Payments
    coalesce(t1.person_complaint_payments_12m, 0)                AS complaint_payments_cnt_12m,
    coalesce(t1.person_complaint_payments_escalated_12m, 0)      AS complaint_payments_escalated_cnt_12m,
    coalesce(t1.person_complaint_payments_5y, 0)                 AS complaint_payments_cnt_5y,

    -- Communication
    coalesce(t1.person_complaint_communication_12m, 0)           AS complaint_communication_cnt_12m,
    coalesce(t1.person_complaint_communication_escalated_12m, 0) AS complaint_communication_escalated_cnt_12m,
    coalesce(t1.person_complaint_communication_5y, 0)            AS complaint_communication_cnt_5y,

    -- Membership
    coalesce(t1.person_complaint_membership_12m, 0)              AS complaint_membership_cnt_12m,
    coalesce(t1.person_complaint_membership_escalated_12m, 0)    AS complaint_membership_escalated_cnt_12m,
    coalesce(t1.person_complaint_membership_5y, 0)               AS complaint_membership_cnt_5y,

    -- Provider
    coalesce(t1.person_complaint_provider_12m, 0)                AS complaint_provider_cnt_12m,
    coalesce(t1.person_complaint_provider_escalated_12m, 0)      AS complaint_provider_escalated_cnt_12m,
    coalesce(t1.person_complaint_provider_5y, 0)                 AS complaint_provider_cnt_5y,

    -- Reward
    coalesce(t1.person_complaint_reward_12m, 0)                  AS complaint_reward_cnt_12m,
    coalesce(t1.person_complaint_reward_escalated_12m, 0)        AS complaint_reward_escalated_cnt_12m,
    coalesce(t1.person_complaint_reward_5y, 0)                   AS complaint_reward_cnt_5y,

    -- Service
    coalesce(t1.person_complaint_service_12m, 0)                 AS complaint_service_cnt_12m,
    coalesce(t1.person_complaint_service_escalated_12m, 0)       AS complaint_service_escalated_cnt_12m,
    coalesce(t1.person_complaint_service_5y, 0)                  AS complaint_service_cnt_5y,

    -- Other
    coalesce(t1.person_complaint_other_12m, 0)                   AS complaint_other_cnt_12m,
    coalesce(t1.person_complaint_other_escalated_12m, 0)         AS complaint_other_escalated_cnt_12m,
    coalesce(t1.person_complaint_other_5y, 0)                    AS complaint_other_cnt_5y,

    -- Binary flags
    coalesce(t1.person_latest_complaintescalated, 0)             AS complaint_latest_escalated_flag,
    coalesce(t1.person_latest_isresolved, 0)                     AS complaint_latest_isresolved_flag


FROM  {ml_catalog}.{ml_schema}.rfc_person_complaintsfeatures t1
  left join tab_1 t2
  on t1.person_id = t2.person_id
  and to_date(t2.START_DATE) <= to_date(t1.effective_dttm)
  and (to_date(t2.END_DATE) >= to_date(t1.effective_dttm) or t2.END_DATE is null)
),
agg as (
select distinct a.effective_dttm,
  a.policy_id,

    -- Overall complaint counts
    sum(a.complaint_cnt_7d)                          AS complaint_cnt_7d,
    sum(a.complaint_cnt_1m)                          AS complaint_cnt_1m,
    sum(a.complaint_cnt_3m)                          AS complaint_cnt_3m,
    sum(a.complaint_cnt_6m)                          AS complaint_cnt_6m,
    sum(a.complaint_cnt_12m)                         AS complaint_cnt_12m,
    sum(a.complaint_cnt_24m)                         AS complaint_cnt_24m,
    sum(a.complaint_cnt_5y)                          AS complaint_cnt_5y,

    -- Escalated & active
    sum(a.complaint_escalated_cnt_12m)               AS complaint_escalated_cnt_12m,
    sum(a.complaint_active_cnt_12m)                  AS complaint_active_cnt_12m,

    -- Benefit
    sum(a.complaint_benefit_cnt_12m)                 AS complaint_benefit_cnt_12m,
    sum(a.complaint_benefit_escalated_cnt_12m)       AS complaint_benefit_escalated_cnt_12m,
    sum(a.complaint_benefit_cnt_5y)                  AS complaint_benefit_cnt_5y,

    -- Payments
    sum(a.complaint_payments_cnt_12m)                AS complaint_payments_cnt_12m,
    sum(a.complaint_payments_escalated_cnt_12m)      AS complaint_payments_escalated_cnt_12m,
    sum(a.complaint_payments_cnt_5y)                 AS complaint_payments_cnt_5y,

    -- Communication
    sum(a.complaint_communication_cnt_12m)           AS complaint_communication_cnt_12m,
    sum(a.complaint_communication_escalated_cnt_12m) AS complaint_communication_escalated_cnt_12m,
    sum(a.complaint_communication_cnt_5y)            AS complaint_communication_cnt_5y,

    -- Membership
    sum(a.complaint_membership_cnt_12m)              AS complaint_membership_cnt_12m,
    sum(a.complaint_membership_escalated_cnt_12m)    AS complaint_membership_escalated_cnt_12m,
    sum(a.complaint_membership_cnt_5y)               AS complaint_membership_cnt_5y,

    -- Provider
    sum(a.complaint_provider_cnt_12m)                AS complaint_provider_cnt_12m,
    sum(a.complaint_provider_escalated_cnt_12m)      AS complaint_provider_escalated_cnt_12m,
    sum(a.complaint_provider_cnt_5y)                 AS complaint_provider_cnt_5y,

    -- Reward
    sum(a.complaint_reward_cnt_12m)                  AS complaint_reward_cnt_12m,
    sum(a.complaint_reward_escalated_cnt_12m)        AS complaint_reward_escalated_cnt_12m,
    sum(a.complaint_reward_cnt_5y)                   AS complaint_reward_cnt_5y,

    -- Service
    sum(a.complaint_service_cnt_12m)                 AS complaint_service_cnt_12m,
    sum(a.complaint_service_escalated_cnt_12m)       AS complaint_service_escalated_cnt_12m,
    sum(a.complaint_service_cnt_5y)                  AS complaint_service_cnt_5y,

    -- Other
    sum(a.complaint_other_cnt_12m)                   AS complaint_other_cnt_12m,
    sum(a.complaint_other_escalated_cnt_12m)         AS complaint_other_escalated_cnt_12m,
    sum(a.complaint_other_cnt_5y)                    AS complaint_other_cnt_5y,

    -- Binary flags (max preserves 1/0 nature)
    max(a.complaint_latest_escalated_flag)           AS complaint_latest_escalated_flag,
    max(a.complaint_latest_isresolved_flag)          AS complaint_latest_isresolved_flag

from tab_2 a
inner join  global_temp.rfc_score_entity_policy  b -- table from model grain prod_hist
on to_date(a.effective_dttm) = to_date(b.effective_dttm)
and a.policy_id = b.policy_id
where a.policy_id is not null
group by a.effective_dttm, a.policy_id
),
ranked as (
  select *,
    row_number() over (partition by effective_dttm, policy_id order by effective_dttm desc) as rn
  from agg
),
final_rank as (
select * from ranked
where rn = 1
)
select
  a.policy_id,
  a.effective_dttm,
  b.* EXCEPT (policy_id, effective_dttm, rn)
from global_temp.rfc_score_entity_policy a --JOIN BACK TO SPINE
  left join final_rank b
on a.policy_id = b.policy_id
and TO_DATE(a.effective_dttm) = TO_DATE(b.effective_dttm)
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ### BLR @ policy level

# COMMAND ----------

print(f"{ml_catalog}.{ml_schema}.rfc_score_policy_bupa_liferewards_{batch_process_id}_wrk")

# COMMAND ----------

# DBTITLE 1,Proposed
spark.sql(f"""
CREATE OR REPLACE TABLE  {ml_catalog}.{ml_schema}.rfc_score_policy_bupa_liferewards_{batch_process_id}_wrk  AS
-- CREATE OR REPLACE temp view  rfc_blr_feature AS
WITH tab_1 AS (
        SELECT DISTINCT
        person_id,
        policy_id,
        policy_start_dt as START_DATE,
        policy_end_dt as END_DATE
    FROM {lakehouse_catalog}.slv_customer.hi_insured_person
    WHERE edp_is_current = true
      AND edp_record_type <> 'D'
      AND is_ceased_ind = 0
),

tab_2 AS (
  SELECT DISTINCT
    t1.effective_dttm,
    t2.policy_id,
    t1.person_id,

    -- =========================================================
    -- BASIC BLR FEATURES
    -- =========================================================

    t1.person_first_login_date AS first_login_date,

    COALESCE(t1.person_blr_lifetime_tenure_days, 0) AS blr_lifetime_tenure_days,
    COALESCE(t1.person_blr_opt_out_flag, 0) AS blr_opt_out_flag,
    COALESCE(t1.person_blr_days_to_first_purchase, 0) AS blr_days_to_first_purchase,
    COALESCE(t1.person_blr_days_since_latest_use, 0) AS blr_days_since_latest_use,


    -- =========================================================
    -- 1 MONTH
    -- =========================================================

    COALESCE(t1.person_order_count_1m, 0)      AS order_count_1m,
    COALESCE(t1.person_order_qty_1m, 0)        AS order_qty_1m,
    COALESCE(t1.person_order_face_value_1m, 0) AS order_face_value_1m,
    COALESCE(t1.person_order_total_paid_1m, 0) AS order_total_paid_1m,


    -- =========================================================
    -- 3 MONTH
    -- =========================================================

    COALESCE(t1.person_order_count_3m, 0)      AS order_count_3m,
    COALESCE(t1.person_order_qty_3m, 0)        AS order_qty_3m,
    COALESCE(t1.person_order_face_value_3m, 0) AS order_face_value_3m,
    COALESCE(t1.person_order_total_paid_3m, 0) AS order_total_paid_3m,

    -- =========================================================
    -- 6 MONTH
    -- =========================================================

    COALESCE(t1.person_order_count_6m, 0)      AS order_count_6m,
    COALESCE(t1.person_order_qty_6m, 0)        AS order_qty_6m,
    COALESCE(t1.person_order_face_value_6m, 0) AS order_face_value_6m,
    COALESCE(t1.person_order_total_paid_6m, 0) AS order_total_paid_6m,

    -- =========================================================
    -- 12 MONTH
    -- =========================================================

    COALESCE(t1.person_order_count_12m, 0)      AS order_count_12m,
    COALESCE(t1.person_order_qty_12m, 0)        AS order_qty_12m,
    COALESCE(t1.person_order_face_value_12m, 0) AS order_face_value_12m,
    COALESCE(t1.person_order_total_paid_12m, 0) AS order_total_paid_12m,
    -- =========================================================
    -- 24 MONTH
    -- =========================================================

    COALESCE(t1.person_order_count_24m, 0)      AS order_count_24m,
    COALESCE(t1.person_order_qty_24m, 0)        AS order_qty_24m,
    COALESCE(t1.person_order_face_value_24m, 0) AS order_face_value_24m,
    COALESCE(t1.person_order_total_paid_24m, 0) AS order_total_paid_24m,

    -- =========================================================
    -- LIFETIME
    -- =========================================================

    COALESCE(t1.person_order_count_lifetime, 0)      AS order_count_lifetime,
    COALESCE(t1.person_order_qty_lifetime, 0)        AS order_qty_lifetime,
    COALESCE(t1.person_order_face_value_lifetime, 0) AS order_face_value_lifetime,
    COALESCE(t1.person_order_total_paid_lifetime, 0) AS order_total_paid_lifetime,

    -- =========================================================
    -- LIFETIME PER MONTH
    -- =========================================================
    COALESCE(t1.person_order_count_lifetime_per_month, 0)      AS order_count_lifetime_per_month,
    COALESCE(t1.person_order_qty_lifetime_per_month, 0)        AS order_qty_lifetime_per_month,
    COALESCE(t1.person_order_face_value_lifetime_per_month, 0) AS order_face_value_lifetime_per_month,
    COALESCE(t1.person_order_total_paid_lifetime_per_month, 0) AS order_total_paid_lifetime_per_month,

    -- =========================================================
    -- RECENT ORDER
    -- Keep dates/text NULL.
    -- Numeric attributes can be zero-filled.
    -- =========================================================

    t1.person_recent_event_date                   AS recent_event_date,
    t1.person_recent_order_item                   AS recent_order_item,
    COALESCE(t1.person_recent_quantity, 0)        AS recent_quantity,
    COALESCE(t1.person_recent_total_face_value, 0) AS recent_total_face_value,
    COALESCE(t1.person_recent_total_paid, 0)       AS recent_total_paid,
    -- =========================================================
    -- TOP 1 - 24 MONTH
    -- =========================================================

    t1.person_top1_24m_last_order_date                   AS top1_24m_last_order_date,
    t1.person_top1_24m_order_item                        AS top1_24m_order_item,
    COALESCE(t1.person_top1_24m_quantity, 0)             AS top1_24m_quantity,
    COALESCE(t1.person_top1_24m_total_face_value, 0)     AS top1_24m_total_face_value,
    COALESCE(t1.person_top1_24m_total_paid, 0)           AS top1_24m_total_paid,

    -- =========================================================
    -- TOP 2 - 24 MONTH
    -- =========================================================

    t1.person_top2_24m_last_order_date                   AS top2_24m_last_order_date,
    t1.person_top2_24m_order_item                        AS top2_24m_order_item,
    COALESCE(t1.person_top2_24m_quantity, 0)             AS top2_24m_quantity,
    COALESCE(t1.person_top2_24m_total_face_value, 0)     AS top2_24m_total_face_value,
    COALESCE(t1.person_top2_24m_total_paid, 0)           AS top2_24m_total_paid,

    -- =========================================================
    -- TOP 3 - 24 MONTH
    -- =========================================================

    t1.person_top3_24m_last_order_date                   AS top3_24m_last_order_date,
    t1.person_top3_24m_order_item                        AS top3_24m_order_item,
    COALESCE(t1.person_top3_24m_quantity, 0)             AS top3_24m_quantity,
    COALESCE(t1.person_top3_24m_total_face_value, 0)     AS top3_24m_total_face_value,
    COALESCE(t1.person_top3_24m_total_paid, 0)           AS top3_24m_total_paid,
    -- =========================================================
    -- TOP 1 - LIFETIME
    -- =========================================================

    t1.person_top1_lifetime_last_order_date                   AS top1_lifetime_last_order_date,
    t1.person_top1_lifetime_order_item                        AS top1_lifetime_order_item,
    COALESCE(t1.person_top1_lifetime_quantity, 0)             AS top1_lifetime_quantity,
    COALESCE(t1.person_top1_lifetime_total_face_value, 0)     AS top1_lifetime_total_face_value,
    COALESCE(t1.person_top1_lifetime_total_paid, 0)           AS top1_lifetime_total_paid,

    -- =========================================================
    -- TOP 2 - LIFETIME
    -- =========================================================
    t1.person_top2_lifetime_last_order_date                   AS top2_lifetime_last_order_date,
    t1.person_top2_lifetime_order_item                        AS top2_lifetime_order_item,
    COALESCE(t1.person_top2_lifetime_quantity, 0)             AS top2_lifetime_quantity,
    COALESCE(t1.person_top2_lifetime_total_face_value, 0)     AS top2_lifetime_total_face_value,
    COALESCE(t1.person_top2_lifetime_total_paid, 0)           AS top2_lifetime_total_paid,
    -- =========================================================
    -- TOP 3 - LIFETIME
    -- =========================================================

    t1.person_top3_lifetime_last_order_date                   AS top3_lifetime_last_order_date,
    t1.person_top3_lifetime_order_item                        AS top3_lifetime_order_item,
    COALESCE(t1.person_top3_lifetime_quantity, 0)             AS top3_lifetime_quantity,
    COALESCE(t1.person_top3_lifetime_total_face_value, 0)     AS top3_lifetime_total_face_value,
    COALESCE(t1.person_top3_lifetime_total_paid, 0)           AS top3_lifetime_total_paid

  FROM {ml_catalog}.{ml_schema}.rfc_person_bupaliferewards t1
    LEFT JOIN tab_1 t2
    ON t1.person_id = t2.person_id
    AND TO_DATE(t2.START_DATE) <= TO_DATE(t1.effective_dttm)
    AND (TO_DATE(t2.END_DATE) >= TO_DATE(t1.effective_dttm)  OR t2.END_DATE IS NULL )
),

tab_3 AS (
  SELECT
    effective_dttm,
    policy_id,

       -- First login date
    MIN(first_login_date)                    AS blr_first_login_date,
    -- Lifetime tenure
    MIN(blr_lifetime_tenure_days)            AS blr_lifetime_tenure_days_min,
    MAX(blr_lifetime_tenure_days)            AS blr_lifetime_tenure_days_max,
    AVG(blr_lifetime_tenure_days)            AS blr_lifetime_tenure_days_avg,
    SUM(blr_lifetime_tenure_days)            AS blr_lifetime_tenure_days_sum,
    -- Opt-out flag
    MIN(blr_opt_out_flag)                    AS blr_opt_out_flag_min,
    MAX(blr_opt_out_flag)                    AS blr_opt_out_flag_max,
    -- Days to first purchase
    MIN(blr_days_to_first_purchase)          AS blr_days_to_first_purchase_min,
    MAX(blr_days_to_first_purchase)          AS blr_days_to_first_purchase_max,
    -- Days since latest use
    MIN(blr_days_since_latest_use)           AS blr_days_since_latest_use_min,
    MAX(blr_days_since_latest_use)           AS blr_days_since_latest_use_max,

        -- =========================================================
    -- 1 MONTH
    -- =========================================================

    MIN(order_count_1m) AS order_count_1m_min,
    MAX(order_count_1m) AS order_count_1m_max,
    SUM(order_count_1m) AS order_count_1m_sum,

    MIN(order_qty_1m) AS order_qty_1m_min,
    MAX(order_qty_1m) AS order_qty_1m_max,
    SUM(order_qty_1m) AS order_qty_1m_sum,

    MIN(order_face_value_1m) AS order_face_value_1m_min,
    MAX(order_face_value_1m) AS order_face_value_1m_max,
    SUM(order_face_value_1m) AS order_face_value_1m_sum,

    MIN(order_total_paid_1m) AS order_total_paid_1m_min,
    MAX(order_total_paid_1m) AS order_total_paid_1m_max,
    SUM(order_total_paid_1m) AS order_total_paid_1m_sum,


    -- =========================================================
    -- 3 MONTH
    -- =========================================================

    MIN(order_count_3m) AS order_count_3m_min,
    MAX(order_count_3m) AS order_count_3m_max,
    SUM(order_count_3m) AS order_count_3m_sum,

    MIN(order_qty_3m) AS order_qty_3m_min,
    MAX(order_qty_3m) AS order_qty_3m_max,
    SUM(order_qty_3m) AS order_qty_3m_sum,

    MIN(order_face_value_3m) AS order_face_value_3m_min,
    MAX(order_face_value_3m) AS order_face_value_3m_max,
    SUM(order_face_value_3m) AS order_face_value_3m_sum,

    MIN(order_total_paid_3m) AS order_total_paid_3m_min,
    MAX(order_total_paid_3m) AS order_total_paid_3m_max,
    SUM(order_total_paid_3m) AS order_total_paid_3m_sum,


    -- =========================================================
    -- 6 MONTH
    -- =========================================================

    MIN(order_count_6m) AS order_count_6m_min,
    MAX(order_count_6m) AS order_count_6m_max,
    SUM(order_count_6m) AS order_count_6m_sum,

    MIN(order_qty_6m) AS order_qty_6m_min,
    MAX(order_qty_6m) AS order_qty_6m_max,
    SUM(order_qty_6m) AS order_qty_6m_sum,

    MIN(order_face_value_6m) AS order_face_value_6m_min,
    MAX(order_face_value_6m) AS order_face_value_6m_max,
    SUM(order_face_value_6m) AS order_face_value_6m_sum,

    MIN(order_total_paid_6m) AS order_total_paid_6m_min,
    MAX(order_total_paid_6m) AS order_total_paid_6m_max,
    SUM(order_total_paid_6m) AS order_total_paid_6m_sum,


    -- =========================================================
    -- 12 MONTH
    -- =========================================================

    MIN(order_count_12m) AS order_count_12m_min,
    MAX(order_count_12m) AS order_count_12m_max,
    SUM(order_count_12m) AS order_count_12m_sum,

    MIN(order_qty_12m) AS order_qty_12m_min,
    MAX(order_qty_12m) AS order_qty_12m_max,
    SUM(order_qty_12m) AS order_qty_12m_sum,

    MIN(order_face_value_12m) AS order_face_value_12m_min,
    MAX(order_face_value_12m) AS order_face_value_12m_max,
    SUM(order_face_value_12m) AS order_face_value_12m_sum,

    MIN(order_total_paid_12m) AS order_total_paid_12m_min,
    MAX(order_total_paid_12m) AS order_total_paid_12m_max,
    SUM(order_total_paid_12m) AS order_total_paid_12m_sum,


    -- =========================================================
    -- 24 MONTH
    -- =========================================================

    MIN(order_count_24m) AS order_count_24m_min,
    MAX(order_count_24m) AS order_count_24m_max,
    SUM(order_count_24m) AS order_count_24m_sum,

    MIN(order_qty_24m) AS order_qty_24m_min,
    MAX(order_qty_24m) AS order_qty_24m_max,
    SUM(order_qty_24m) AS order_qty_24m_sum,

    MIN(order_face_value_24m) AS order_face_value_24m_min,
    MAX(order_face_value_24m) AS order_face_value_24m_max,
    SUM(order_face_value_24m) AS order_face_value_24m_sum,

    MIN(order_total_paid_24m) AS order_total_paid_24m_min,
    MAX(order_total_paid_24m) AS order_total_paid_24m_max,
    SUM(order_total_paid_24m) AS order_total_paid_24m_sum,


    -- =========================================================
    -- LIFETIME
    -- =========================================================

    MIN(order_count_lifetime) AS order_count_lifetime_min,
    MAX(order_count_lifetime) AS order_count_lifetime_max,
    SUM(order_count_lifetime) AS order_count_lifetime_sum,

    MIN(order_qty_lifetime) AS order_qty_lifetime_min,
    MAX(order_qty_lifetime) AS order_qty_lifetime_max,
    SUM(order_qty_lifetime) AS order_qty_lifetime_sum,

    MIN(order_face_value_lifetime) AS order_face_value_lifetime_min,
    MAX(order_face_value_lifetime) AS order_face_value_lifetime_max,
    SUM(order_face_value_lifetime) AS order_face_value_lifetime_sum,

    MIN(order_total_paid_lifetime) AS order_total_paid_lifetime_min,
    MAX(order_total_paid_lifetime) AS order_total_paid_lifetime_max,
    SUM(order_total_paid_lifetime) AS order_total_paid_lifetime_sum,


    -- =========================================================
    -- LIFETIME PER MONTH
    -- =========================================================
    MIN(order_count_lifetime_per_month)            AS order_count_lifetime_per_month_min,
    MAX(order_count_lifetime_per_month)            AS order_count_lifetime_per_month_max,
    SUM(order_count_lifetime_per_month)            AS order_count_lifetime_per_month_sum,
    MIN(order_qty_lifetime_per_month)              AS order_qty_lifetime_per_month_min,
    MAX(order_qty_lifetime_per_month)              AS order_qty_lifetime_per_month_max,
    SUM(order_qty_lifetime_per_month)              AS order_qty_lifetime_per_month_sum,
    MIN(order_face_value_lifetime_per_month)       AS order_face_value_lifetime_per_month_min,
    MAX(order_face_value_lifetime_per_month)       AS order_face_value_lifetime_per_month_max,
    SUM(order_face_value_lifetime_per_month)       AS order_face_value_lifetime_per_month_sum,
    MIN(order_total_paid_lifetime_per_month)       AS order_total_paid_lifetime_per_month_min,
    MAX(order_total_paid_lifetime_per_month)       AS order_total_paid_lifetime_per_month_max,
    SUM(order_total_paid_lifetime_per_month)       AS order_total_paid_lifetime_per_month_sum

  FROM tab_2
  WHERE policy_id IS NOT NULL
  GROUP BY
    effective_dttm,
    policy_id
),
recent_order_ranked AS (
  SELECT
    effective_dttm,
    policy_id,
    recent_event_date,
    recent_order_item,
    recent_quantity,
    recent_total_face_value,
    recent_total_paid,

    ROW_NUMBER() OVER (      PARTITION BY effective_dttm, policy_id      ORDER BY recent_event_date DESC NULLS LAST,
        recent_total_paid DESC,
        person_id
    ) AS rn

  FROM tab_2
  WHERE policy_id IS NOT NULL
),

recent_order_rollup AS (
  SELECT
    effective_dttm,
    policy_id,
    recent_event_date        AS blr_recent_event_date,
    recent_order_item        AS blr_recent_order_item,
    recent_quantity          AS blr_recent_quantity,
    recent_total_face_value  AS blr_recent_total_face_value,
    recent_total_paid        AS blr_recent_total_paid
  FROM recent_order_ranked
  WHERE rn = 1
),

-- =========================================================
-- TOP 1 - 24 MONTH
-- =========================================================

top1_24m_ranked AS (
  SELECT
    effective_dttm,
    policy_id,
    top1_24m_last_order_date,
    top1_24m_order_item,
    top1_24m_quantity,
    top1_24m_total_face_value,
    top1_24m_total_paid,

    ROW_NUMBER() OVER (
      PARTITION BY effective_dttm, policy_id
      ORDER BY
        top1_24m_last_order_date DESC NULLS LAST,
        top1_24m_total_paid DESC,
        person_id
    ) AS rn

  FROM tab_2
  WHERE policy_id IS NOT NULL
),

top1_24m_rollup AS (
  SELECT
    effective_dttm,
    policy_id,
    top1_24m_last_order_date,
    top1_24m_order_item,
    top1_24m_quantity,
    top1_24m_total_face_value,
    top1_24m_total_paid
  FROM top1_24m_ranked
  WHERE rn = 1
),


-- =========================================================
-- TOP 2 - 24 MONTH
-- =========================================================

top2_24m_ranked AS (
  SELECT
    effective_dttm,
    policy_id,
    top2_24m_last_order_date,
    top2_24m_order_item,
    top2_24m_quantity,
    top2_24m_total_face_value,
    top2_24m_total_paid,

    ROW_NUMBER() OVER (
      PARTITION BY effective_dttm, policy_id
      ORDER BY
        top2_24m_last_order_date DESC NULLS LAST,
        top2_24m_total_paid DESC,
        person_id
    ) AS rn

  FROM tab_2
  WHERE policy_id IS NOT NULL
),

top2_24m_rollup AS (
  SELECT
    effective_dttm,
    policy_id,
    top2_24m_last_order_date,
    top2_24m_order_item,
    top2_24m_quantity,
    top2_24m_total_face_value,
    top2_24m_total_paid
  FROM top2_24m_ranked
  WHERE rn = 1
),


-- =========================================================
-- TOP 3 - 24 MONTH
-- =========================================================

top3_24m_ranked AS (
  SELECT
    effective_dttm,
    policy_id,
    top3_24m_last_order_date,
    top3_24m_order_item,
    top3_24m_quantity,
    top3_24m_total_face_value,
    top3_24m_total_paid,

    ROW_NUMBER() OVER (
      PARTITION BY effective_dttm, policy_id
      ORDER BY
        top3_24m_last_order_date DESC NULLS LAST,
        top3_24m_total_paid DESC,
        person_id
    ) AS rn

  FROM tab_2
  WHERE policy_id IS NOT NULL
),

top3_24m_rollup AS (
  SELECT
    effective_dttm,
    policy_id,
    top3_24m_last_order_date,
    top3_24m_order_item,
    top3_24m_quantity,
    top3_24m_total_face_value,
    top3_24m_total_paid
  FROM top3_24m_ranked
  WHERE rn = 1
),
-- =========================================================
-- TOP 1 - LIFETIME
-- =========================================================

top1_lifetime_ranked AS (
  SELECT
    effective_dttm,
    policy_id,
    top1_lifetime_last_order_date,
    top1_lifetime_order_item,
    top1_lifetime_quantity,
    top1_lifetime_total_face_value,
    top1_lifetime_total_paid,

    ROW_NUMBER() OVER (
      PARTITION BY effective_dttm, policy_id
      ORDER BY
        top1_lifetime_last_order_date DESC NULLS LAST,
        top1_lifetime_total_paid DESC,
        person_id
    ) AS rn

  FROM tab_2
  WHERE policy_id IS NOT NULL
),

top1_lifetime_rollup AS (
  SELECT
    effective_dttm,
    policy_id,
    top1_lifetime_last_order_date,
    top1_lifetime_order_item,
    top1_lifetime_quantity,
    top1_lifetime_total_face_value,
    top1_lifetime_total_paid
  FROM top1_lifetime_ranked
  WHERE rn = 1
),


-- =========================================================
-- TOP 2 - LIFETIME
-- =========================================================

top2_lifetime_ranked AS (
  SELECT
    effective_dttm,
    policy_id,
    top2_lifetime_last_order_date,
    top2_lifetime_order_item,
    top2_lifetime_quantity,
    top2_lifetime_total_face_value,
    top2_lifetime_total_paid,

    ROW_NUMBER() OVER (
      PARTITION BY effective_dttm, policy_id
      ORDER BY
        top2_lifetime_last_order_date DESC NULLS LAST,
        top2_lifetime_total_paid DESC,
        person_id
    ) AS rn

  FROM tab_2
  WHERE policy_id IS NOT NULL
),

top2_lifetime_rollup AS (
  SELECT
    effective_dttm,
    policy_id,
    top2_lifetime_last_order_date,
    top2_lifetime_order_item,
    top2_lifetime_quantity,
    top2_lifetime_total_face_value,
    top2_lifetime_total_paid
  FROM top2_lifetime_ranked
  WHERE rn = 1
),


-- =========================================================
-- TOP 3 - LIFETIME
-- =========================================================

top3_lifetime_ranked AS (
  SELECT
    effective_dttm,
    policy_id,
    top3_lifetime_last_order_date,
    top3_lifetime_order_item,
    top3_lifetime_quantity,
    top3_lifetime_total_face_value,
    top3_lifetime_total_paid,

    ROW_NUMBER() OVER (
      PARTITION BY effective_dttm, policy_id
      ORDER BY
        top3_lifetime_last_order_date DESC NULLS LAST,
        top3_lifetime_total_paid DESC,
        person_id
    ) AS rn

  FROM tab_2
  WHERE policy_id IS NOT NULL
),

top3_lifetime_rollup AS (
  SELECT
    effective_dttm,
    policy_id,
    top3_lifetime_last_order_date,
    top3_lifetime_order_item,
    top3_lifetime_quantity,
    top3_lifetime_total_face_value,
    top3_lifetime_total_paid
  FROM top3_lifetime_ranked
  WHERE rn = 1
),

final AS (
  SELECT
    t3.*,

    -- =========================================================
    -- RECENT ORDER
    -- =========================================================
    r.blr_recent_event_date,
    r.blr_recent_order_item,
    r.blr_recent_quantity,
    r.blr_recent_total_face_value,
    r.blr_recent_total_paid,

    -- =========================================================
    -- TOP 1 - 24 MONTH
    -- =========================================================
    t1_24.top1_24m_last_order_date,
    t1_24.top1_24m_order_item,
    t1_24.top1_24m_quantity,
    t1_24.top1_24m_total_face_value,
    t1_24.top1_24m_total_paid,

    -- =========================================================
    -- TOP 2 - 24 MONTH
    -- =========================================================
    t2_24.top2_24m_last_order_date,
    t2_24.top2_24m_order_item,
    t2_24.top2_24m_quantity,
    t2_24.top2_24m_total_face_value,
    t2_24.top2_24m_total_paid,

    -- =========================================================
    -- TOP 3 - 24 MONTH
    -- =========================================================
    t3_24.top3_24m_last_order_date,
    t3_24.top3_24m_order_item,
    t3_24.top3_24m_quantity,
    t3_24.top3_24m_total_face_value,
    t3_24.top3_24m_total_paid,

    -- =========================================================
    -- TOP 1 - LIFETIME
    -- =========================================================
    t1_lt.top1_lifetime_last_order_date,
    t1_lt.top1_lifetime_order_item,
    t1_lt.top1_lifetime_quantity,
    t1_lt.top1_lifetime_total_face_value,
    t1_lt.top1_lifetime_total_paid,

    -- =========================================================
    -- TOP 2 - LIFETIME
    -- =========================================================
    t2_lt.top2_lifetime_last_order_date,
    t2_lt.top2_lifetime_order_item,
    t2_lt.top2_lifetime_quantity,
    t2_lt.top2_lifetime_total_face_value,
    t2_lt.top2_lifetime_total_paid,

    -- =========================================================
    -- TOP 3 - LIFETIME
    -- =========================================================
    t3_lt.top3_lifetime_last_order_date,
    t3_lt.top3_lifetime_order_item,
    t3_lt.top3_lifetime_quantity,
    t3_lt.top3_lifetime_total_face_value,
    t3_lt.top3_lifetime_total_paid

  FROM tab_3 t3
  LEFT JOIN recent_order_rollup r
    ON  t3.effective_dttm = r.effective_dttm
    AND t3.policy_id = r.policy_id
  LEFT JOIN top1_24m_rollup t1_24
    ON  t3.effective_dttm = t1_24.effective_dttm
    AND t3.policy_id = t1_24.policy_id
  LEFT JOIN top2_24m_rollup t2_24
    ON  t3.effective_dttm = t2_24.effective_dttm
    AND t3.policy_id = t2_24.policy_id
  LEFT JOIN top3_24m_rollup t3_24
    ON  t3.effective_dttm = t3_24.effective_dttm
    AND t3.policy_id = t3_24.policy_id
  LEFT JOIN top1_lifetime_rollup t1_lt
    ON  t3.effective_dttm = t1_lt.effective_dttm
    AND t3.policy_id = t1_lt.policy_id
  LEFT JOIN top2_lifetime_rollup t2_lt
    ON  t3.effective_dttm = t2_lt.effective_dttm
    AND t3.policy_id = t2_lt.policy_id
  LEFT JOIN top3_lifetime_rollup t3_lt
    ON  t3.effective_dttm = t3_lt.effective_dttm
    AND t3.policy_id = t3_lt.policy_id
)
SELECT
  a.policy_id,
  a.effective_dttm,
  b.* EXCEPT (policy_id, effective_dttm)
from global_temp.rfc_score_entity_policy a left join final b
on a.policy_id = b.policy_id
and TO_DATE(a.effective_dttm) = TO_DATE(b.effective_dttm)
""")


# COMMAND ----------

# DBTITLE 1,PK for new rollup features
###Create primary key for newly created feature tables

# to be completed upon final taable names decided

import textwrap

tables = [
    f"rfc_score_policy_age_{batch_process_id}_wrk",
    f"rfc_score_policy_lhc_{batch_process_id}_wrk",
    f"rfc_score_policy_sales_channel_{batch_process_id}_wrk",
    f"rfc_score_policy_hugo_interactions_{batch_process_id}_wrk",
    f"rfc_score_policy_seifa_{batch_process_id}_wrk",

    f"rfc_score_policy_bupa_liferewards_{batch_process_id}_wrk",
    f"rfc_score_policy_complaints_{batch_process_id}_wrk"

]
table_names = [f"{ml_catalog}.{ml_schema}.{t}" for t in tables]

sql_template = textwrap.dedent("""
    ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {pk_name};
    ALTER TABLE {table} ALTER COLUMN policy_id SET NOT NULL;
    ALTER TABLE {table} ALTER COLUMN effective_dttm SET NOT NULL;
    ALTER TABLE {table} ADD CONSTRAINT {pk_name} PRIMARY KEY (policy_id, effective_dttm TIMESERIES) NOT ENFORCED;
""")

# COMMAND ----------

def apply_constraints(table):
    pk_name = table.split('.')[-1] + "_pk"
    sql_commands = sql_template.format(table=table, pk_name=pk_name)
    for stmt in sql_commands.strip().split(";"):
        if stmt.strip():
            spark.sql(stmt)

for table in table_names:
    apply_constraints(table)

# COMMAND ----------

# MAGIC %md
# MAGIC # Featue Lookup - Prepare Driving table

# COMMAND ----------

# DBTITLE 1,New
# CHANGE V2 (portability): FeatureLookups hard-coded bdp4_prod_ml_build.hi_customer_right_fit_cover_data while the work
# tables used the ml_catalog / ml_schema widgets. All lookups now use the widgets (defaults are identical, so no change by default).


feature_lookups_policy = [
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.RFC_policy_membershiporgprofile",
        feature_names=[
            'policy_org_type',
            'policy_org_sub_type',
            'policy_org_from_date',
            'policy_org_to_date',
            'policy_org_is_active',
            'policy_org_is_pending',
            'policy_org_days_til_end',
            'policy_org_retention_offer',
            'policy_org_comparator',
            'policy_org_discount_per'
        ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
# rfc_v2_policy_inboundcalls
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_inboundcalls",
        feature_names=[
    'policy_latest_call_date',
    'policy_latest_call_last_leg',
    'policy_latest_call_talk_duration',
    'policy_latest_call_hold_duration',
    'policy_latest_call_nps_answered_ind',
    'policy_latest_call_nps_promoter_ind',
    'policy_latest_call_nps_detractor_ind',
    'policy_latest_call_speed_of_answer',
    'policy_latest_call_app_tag',
    'policy_latest_call_total_legs',
    'policy_latest_customer_sentiment',
    'policy_latest_agent_sentiment',
    'policy_total_calls_1m',
    'policy_total_calls_3m',
    'policy_total_calls_6m',
    'policy_total_calls_12m',
    'policy_total_legs_1m',
    'policy_total_legs_3m',
    'policy_total_legs_6m',
    'policy_total_legs_12m',
    'policy_total_speed_of_answer_per_call_1m',
    'policy_total_speed_of_answer_per_call_3m',
    'policy_total_speed_of_answer_per_call_6m',
    'policy_total_speed_of_answer_per_call_12m',
    'policy_total_talk_time_per_call_1m',
    'policy_total_talk_time_per_call_3m',
    'policy_total_talk_time_per_call_6m',
    'policy_total_talk_time_per_call_12m',
    'policy_total_hold_time_per_call_1m',
    'policy_total_hold_time_per_call_3m',
    'policy_total_hold_time_per_call_6m',
    'policy_total_hold_time_per_call_12m',
    'policy_max_total_legs_in_a_call_1m',
    'policy_max_total_legs_in_a_call_3m',
    'policy_max_total_legs_in_a_call_6m',
    'policy_max_total_legs_in_a_call_12m',
    'policy_call_leg_count_sales_1m',
    'policy_call_leg_count_sales_3m',
    'policy_call_leg_count_sales_6m',
    'policy_call_leg_count_sales_12m',
    'policy_call_leg_count_retention_1m',
    'policy_call_leg_count_retention_3m',
    'policy_call_leg_count_retention_6m',
    'policy_call_leg_count_retention_12m',
    'policy_call_leg_count_cover_review_1m',
    'policy_call_leg_count_cover_review_3m',
    'policy_call_leg_count_cover_review_6m',
    'policy_call_leg_count_cover_review_12m',
    'policy_call_leg_count_customer_service_1m',
    'policy_call_leg_count_customer_service_3m',
    'policy_call_leg_count_customer_service_6m',
    'policy_call_leg_count_customer_service_12m',
    'policy_call_leg_count_other_1m',
    'policy_call_leg_count_other_3m',
    'policy_call_leg_count_other_6m',
    'policy_call_leg_count_other_12m',
    'policy_call_leg_talk_time_sales_1m',
    'policy_call_leg_talk_time_sales_3m',
    'policy_call_leg_talk_time_sales_6m',
    'policy_call_leg_talk_time_sales_12m',
    'policy_call_leg_talk_time_retention_1m',
    'policy_call_leg_talk_time_retention_3m',
    'policy_call_leg_talk_time_retention_6m',
    'policy_call_leg_talk_time_retention_12m',
    'policy_call_leg_talk_time_cover_review_1m',
    'policy_call_leg_talk_time_cover_review_3m',
    'policy_call_leg_talk_time_cover_review_6m',
    'policy_call_leg_talk_time_cover_review_12m',
    'policy_call_leg_talk_time_customer_service_1m',
    'policy_call_leg_talk_time_customer_service_3m',
    'policy_call_leg_talk_time_customer_service_6m',
    'policy_call_leg_talk_time_customer_service_12m',
    'policy_call_leg_talk_time_other_1m',
    'policy_call_leg_talk_time_other_3m',
    'policy_call_leg_talk_time_other_6m',
    'policy_call_leg_talk_time_other_12m',
    'policy_call_leg_hold_time_sales_1m',
    'policy_call_leg_hold_time_sales_3m',
    'policy_call_leg_hold_time_sales_6m',
    'policy_call_leg_hold_time_sales_12m',
    'policy_call_leg_hold_time_retention_1m',
    'policy_call_leg_hold_time_retention_3m',
    'policy_call_leg_hold_time_retention_6m',
    'policy_call_leg_hold_time_retention_12m',
    'policy_call_leg_hold_time_cover_review_1m',
    'policy_call_leg_hold_time_cover_review_3m',
    'policy_call_leg_hold_time_cover_review_6m',
    'policy_call_leg_hold_time_cover_review_12m',
    'policy_call_leg_hold_time_customer_service_1m',
    'policy_call_leg_hold_time_customer_service_3m',
    'policy_call_leg_hold_time_customer_service_6m',
    'policy_call_leg_hold_time_customer_service_12m',
    'policy_call_leg_hold_time_other_1m',
    'policy_call_leg_hold_time_other_3m',
    'policy_call_leg_hold_time_other_6m',
    'policy_call_leg_hold_time_other_12m',
    'policy_max_customer_sentiment_1m',
    'policy_max_customer_sentiment_3m',
    'policy_max_customer_sentiment_6m',
    'policy_max_customer_sentiment_12m',
    'policy_min_customer_sentiment_1m',
    'policy_min_customer_sentiment_3m',
    'policy_min_customer_sentiment_6m',
    'policy_min_customer_sentiment_12m',
    'policy_avg_customer_sentiment_1m',
    'policy_avg_customer_sentiment_3m',
    'policy_avg_customer_sentiment_6m',
    'policy_avg_customer_sentiment_12m',
    'policy_max_agent_sentiment_1m',
    'policy_max_agent_sentiment_3m',
    'policy_max_agent_sentiment_6m',
    'policy_max_agent_sentiment_12m',
    'policy_min_agent_sentiment_1m',
    'policy_min_agent_sentiment_3m',
    'policy_min_agent_sentiment_6m',
    'policy_min_agent_sentiment_12m',
    'policy_avg_agent_sentiment_1m',
    'policy_avg_agent_sentiment_3m',
    'policy_avg_agent_sentiment_6m',
    'policy_avg_agent_sentiment_12m',
    'policy_calls_gt_2_legs_1m',
    'policy_calls_gt_2_legs_3m',
    'policy_calls_gt_2_legs_6m',
    'policy_calls_gt_2_legs_12m',
    'policy_total_abandoned_calls',
    'policy_abandoned_calls_1m',
    'policy_abandoned_calls_3m',
    'policy_abandoned_calls_6m',
    'policy_abandoned_calls_12m'
    ],
    lookup_key="policy_id",
    timestamp_lookup_key="effective_dttm"
    ),
# RFC_policy_countadultsdependents
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.RFC_policy_countadultsdependents",
        feature_names=[
        'policy_count_of_adults',
        'policy_count_of_dependents',
        'policy_count_of_dependents_over_18',
        'policy_count_of_persons_covered',
        'policy_count_of_dependents_0_to_5'
        ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    # rfc_policy_coverchangefeatures
     FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_coverchangefeatures",
        feature_names=[
        "policy_latest_coverchange_date",
        "policy_latest_coverchange_days_since",
        "policy_latest_coverchange_7days",
        "policy_latest_coverchange_30days",
        "policy_latest_coverchange_6mths",
        "policy_latest_coverchange_1yr",
        "policy_latest_coverchange_2yr",
        "policy_latest_coverchange_dtls",
        "policy_package_name_prev",
        "policy_package_code_prev",
        "policy_hospital_product_id_prev",
        "policy_ancillary_product_id_prev",
        "policy_national_pharm_product_id_prev",
        ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),

    # rfc_policy_hicoverattributes
    # NOTE: policy_hospital_product_id AND policy_family_type excluded from this lookup
    # and taken from product_premium ****
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_hicoverattributes",
        feature_names=[
        'policy_package_code',
        'policy_package_name',
        # 'policy_hospital_product_id',
        'policy_ancillary_product_id',
        'policy_national_pharmacy_product_id',
        # 'policy_family_type',
        'policy_fund_number',
        'policy_overseas_type',
        'policy_hosp_prod_desc',
        'policy_is_hosp_prod_rank',
        'policy_is_hosp_prod_tier',
        'policy_is_hosp_prod_market_seg',
        'policy_is_hosp_prod_excess_amt',
        'policy_is_hosp_prod_copay',
        'policy_is_hosp_prod_corp',
        'policy_is_hosp_prod_off_sale',
        'policy_is_hosp_prod_gap_bonus',
        'policy_is_ancl_prod_desc',
        'policy_is_ancl_prod_rank',
        'policy_is_ancl_prod_tier',
        'policy_is_ancl_prod_market_seg',
        'policy_is_ancl_prod_corp',
        'policy_is_ancl_prod_off_sale',
        'policy_is_ancl_prod_srv_sel',
        'policy_is_ancl_prod_gap_free',
        'policy_is_mbr_type_cvr_type',
        'policy_blua_oda_claim_limit_cy'
        ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),

    # rfc_policy_hicoverpremium
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_hicoverpremium",
        feature_names=[
        'policy_premium_paid_py_q4',
        'policy_premium_paid_cy_q1',
        'policy_premium_paid_cy_q2',
        'policy_premium_paid_cy_q3',
        'policy_premium_paid_cy',
        'policy_premium_paid_py'
        ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),

    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_lifestagesegment",
        feature_names=[
        'policy_lifestage_segment',
        'policy_lifestage_sub_segment',
        'policy_lifestage_segment_group'
        ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
# med claims
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_med_claims",
        feature_names=[
        'policy_total_prev_med_episodes_12_month',
        'policy_total_prev_med_episodes_24_month',
        'policy_total_prev_med_episodes_36_month',
        'policy_total_prev_med_episodes_60_month',
        'policy_total_prev_med_benefit_12_month',
        'policy_total_prev_med_benefit_24_month',
        'policy_total_prev_med_benefit_36_month',
        'policy_total_prev_med_benefit_60_month',
        'policy_max_prev_med_benefit_12_month',
        'policy_max_prev_med_benefit_24_month',
        'policy_max_prev_med_benefit_36_month',
        'policy_max_prev_med_benefit_60_month',
        'policy_min_prev_med_benefit_12_month',
        'policy_min_prev_med_benefit_24_month',
        'policy_min_prev_med_benefit_36_month',
        'policy_min_prev_med_benefit_60_month',
        'policy_avg_prev_med_benefit_12_month',
        'policy_avg_prev_med_benefit_24_month',
        'policy_avg_prev_med_benefit_36_month',
        'policy_avg_prev_med_benefit_60_month',
        'policy_total_prev_med_service_12_month',
        'policy_total_prev_med_service_24_month',
        'policy_total_prev_med_service_36_month',
        'policy_total_prev_med_service_60_month',
        'policy_max_prev_med_service_12_month',
        'policy_max_prev_med_service_24_month',
        'policy_max_prev_med_service_36_month',
        'policy_max_prev_med_service_60_month',
        'policy_min_prev_med_service_12_month',
        'policy_min_prev_med_service_24_month',
        'policy_min_prev_med_service_36_month',
        'policy_min_prev_med_service_60_month',
        'policy_avg_prev_med_service_12_month',
        'policy_avg_prev_med_service_24_month',
        'policy_avg_prev_med_service_36_month',
        'policy_avg_prev_med_service_60_month',
        'policy_total_prev_med_outofpocket_12_month',
        'policy_total_prev_med_outofpocket_24_month',
        'policy_total_prev_med_outofpocket_36_month',
        'policy_total_prev_med_outofpocket_60_month',
        'policy_max_prev_med_outofpocket_12_month',
        'policy_max_prev_med_outofpocket_24_month',
        'policy_max_prev_med_outofpocket_36_month',
        'policy_max_prev_med_outofpocket_60_month',
        'policy_min_prev_med_outofpocket_12_month',
        'policy_min_prev_med_outofpocket_24_month',
        'policy_min_prev_med_outofpocket_36_month',
        'policy_min_prev_med_outofpocket_60_month',
        'policy_avg_prev_med_outofpocket_12_month',
        'policy_avg_prev_med_outofpocket_24_month',
        'policy_avg_prev_med_outofpocket_36_month',
        'policy_avg_prev_med_outofpocket_60_month',
        'policy_med_benefit_trend_12_month_vs_24_month',
        'policy_med_outofpocket_trend_12_month_vs_24_month',
        'policy_med_episodes_trend_12_month_vs_24_month',
        'policy_med_avg_benefit_per_episode_6_month',
        'policy_med_avg_benefit_per_episode_12_month',
        'policy_med_avg_benefit_per_episode_24_month',
        'policy_med_avg_benefit_per_episode_36_month',
        'policy_med_avg_services_per_episode_6_month',
        'policy_med_avg_services_per_episode_12_month',
        'policy_med_avg_services_per_episode_24_month',
        'policy_med_avg_services_per_episode_36_month',
        'policy_med_avg_outofpocket_per_episode_6_month',
        'policy_med_avg_outofpocket_per_episode_12_month',
        'policy_med_avg_outofpocket_per_episode_24_month',
        'policy_med_avg_outofpocket_per_episode_36_month',
        'policy_med_outofpocket_to_spend_ratio_6_month',
        'policy_med_outofpocket_to_spend_ratio_12_month',
        'policy_med_outofpocket_to_spend_ratio_24_month',
        'policy_med_outofpocket_to_spend_ratio_36_month',
        'policy_med_outofpocket_to_benefit_ratio_6_month',
        'policy_med_outofpocket_to_benefit_ratio_12_month',
        'policy_med_outofpocket_to_benefit_ratio_24_month',
        'policy_med_outofpocket_to_benefit_ratio_36_month'
        ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),

# rfc_policy_memberfinancialstatus
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_memberfinancialstatus",
        feature_names=[
        'policy_member_financial_status'
        ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),

    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_paymentdetails",
        feature_names=[
        'policy_date_paid_to',
        'policy_last_payment_date',
        'policy_payment_arrangement',
        'policy_is_future_dd_payment',
        'policy_is_scheduled_payment',
        'policy_is_ddd_in_past_3_months'
        ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),

    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_payments",
        feature_names=[
        'policy_latest_payment_method',
        'policy_no_of_direct_debit_dishonours_1m_recoverable',
        'policy_no_of_direct_debit_dishonours_3m_recoverable',
        'policy_no_of_direct_debit_dishonours_6m_recoverable',
        'policy_no_of_direct_debit_dishonours_12m_recoverable',
        'policy_no_of_direct_debit_dishonours_1m_unrecoverable',
        'policy_no_of_direct_debit_dishonours_3m_unrecoverable',
        'policy_no_of_direct_debit_dishonours_6m_unrecoverable',
        'policy_no_of_direct_debit_dishonours_12m_unrecoverable',
        'policy_latest_dishonour_date'
        ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),

    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_ancclaims",
        feature_names=[
        'policy_num_prev_anc_claims_12_month',
        'policy_total_prev_anc_benefit_3_month',
        'policy_total_prev_anc_benefit_6_month',
        'policy_total_prev_anc_benefit_12_month',
        'policy_total_prev_anc_benefit_24_month',
        'policy_max_prev_anc_benefit_3_month',
        'policy_max_prev_anc_benefit_6_month',
        'policy_max_prev_anc_benefit_12_month',
        'policy_max_prev_anc_benefit_24_month',
        'policy_min_prev_anc_benefit_3_month',
        'policy_min_prev_anc_benefit_6_month',
        'policy_min_prev_anc_benefit_12_month',
        'policy_min_prev_anc_benefit_24_month',
        'policy_avg_prev_anc_benefit_3_month',
        'policy_avg_prev_anc_benefit_6_month',
        'policy_avg_prev_anc_benefit_12_month',
        'policy_avg_prev_anc_benefit_24_month',
        'policy_total_prev_anc_service_3_month',
        'policy_total_prev_anc_service_6_month',
        'policy_total_prev_anc_service_12_month',
        'policy_total_prev_anc_service_24_month',
        'policy_max_prev_anc_service_3_month',
        'policy_max_prev_anc_service_6_month',
        'policy_max_prev_anc_service_12_month',
        'policy_max_prev_anc_service_24_month',
        'policy_min_prev_anc_service_3_month',
        'policy_min_prev_anc_service_6_month',
        'policy_min_prev_anc_service_12_month',
        'policy_min_prev_anc_service_24_month',
        'policy_avg_prev_anc_service_3_month',
        'policy_avg_prev_anc_service_6_month',
        'policy_avg_prev_anc_service_12_month',
        'policy_avg_prev_anc_service_24_month',
        'policy_total_prev_anc_outofpocket_3_month',
        'policy_total_prev_anc_outofpocket_6_month',
        'policy_total_prev_anc_outofpocket_12_month',
        'policy_total_prev_anc_outofpocket_24_month',
        'policy_max_prev_anc_outofpocket_3_month',
        'policy_max_prev_anc_outofpocket_6_month',
        'policy_max_prev_anc_outofpocket_12_month',
        'policy_max_prev_anc_outofpocket_24_month',
        'policy_min_prev_anc_outofpocket_3_month',
        'policy_min_prev_anc_outofpocket_6_month',
        'policy_min_prev_anc_outofpocket_12_month',
        'policy_min_prev_anc_outofpocket_24_month',
        'policy_avg_prev_anc_outofpocket_3_month',
        'policy_avg_prev_anc_outofpocket_6_month',
        'policy_avg_prev_anc_outofpocket_12_month',
        'policy_avg_prev_anc_outofpocket_24_month',
        'policy_anc_benefit_trend_6_month_vs_12_month',
        'policy_anc_outofpocket_trend_6_month_vs_12_month',
        'policy_anc_avg_benefit_per_claim_3_month',
        'policy_anc_avg_benefit_per_claim_6_month',
        'policy_anc_avg_benefit_per_claim_12_month',
        'policy_anc_avg_benefit_per_claim_24_month',
        'policy_anc_avg_services_per_claim_3_month',
        'policy_anc_avg_services_per_claim_6_month',
        'policy_anc_avg_services_per_claim_12_month',
        'policy_anc_avg_services_per_claim_24_month',
        'policy_anc_avg_outofpocket_per_claim_3_month',
        'policy_anc_avg_outofpocket_per_claim_6_month',
        'policy_anc_avg_outofpocket_per_claim_12_month',
        'policy_anc_avg_outofpocket_per_claim_24_month',
        'policy_anc_outofpocket_to_spend_ratio_3_month',
        'policy_anc_outofpocket_to_spend_ratio_6_month',
        'policy_anc_outofpocket_to_spend_ratio_12_month',
        'policy_anc_outofpocket_to_spend_ratio_24_month',
        'policy_anc_outofpocket_to_benefit_ratio_3_month',
        'policy_anc_outofpocket_to_benefit_ratio_6_month',
        'policy_anc_outofpocket_to_benefit_ratio_12_month',
        'policy_anc_outofpocket_to_benefit_ratio_24_month'
        ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),

# rfc_policy_hos_claims
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_hos_claims",
        feature_names=[
        'policy_num_prev_hos_claims_12_month',
        'policy_num_prev_hos_claims_24_month',
        'policy_num_prev_hos_claims_36_month',
        'policy_num_prev_hos_claims_60_month',
        'policy_total_prev_hos_benefit_12_month',
        'policy_total_prev_hos_benefit_24_month',
        'policy_total_prev_hos_benefit_36_month',
        'policy_total_prev_hos_benefit_60_month',
        'policy_max_prev_hos_benefit_12_month',
        'policy_max_prev_hos_benefit_24_month',
        'policy_max_prev_hos_benefit_36_month',
        'policy_max_prev_hos_benefit_60_month',
        'policy_min_prev_hos_benefit_12_month',
        'policy_min_prev_hos_benefit_24_month',
        'policy_min_prev_hos_benefit_36_month',
        'policy_min_prev_hos_benefit_60_month',
        'policy_avg_prev_hos_benefit_12_month',
        'policy_avg_prev_hos_benefit_24_month',
        'policy_avg_prev_hos_benefit_36_month',
        'policy_avg_prev_hos_benefit_60_month',
        'policy_total_prev_hos_days_12_month',
        'policy_total_prev_hos_days_24_month',
        'policy_total_prev_hos_days_36_month',
        'policy_total_prev_hos_days_60_month',
        'policy_max_prev_hos_days_12_month',
        'policy_max_prev_hos_days_24_month',
        'policy_max_prev_hos_days_36_month',
        'policy_max_prev_hos_days_60_month',
        'policy_min_prev_hos_days_12_month',
        'policy_min_prev_hos_days_24_month',
        'policy_min_prev_hos_days_36_month',
        'policy_min_prev_hos_days_60_month',
        'policy_avg_prev_hos_days_12_month',
        'policy_avg_prev_hos_days_24_month',
        'policy_avg_prev_hos_days_36_month',
        'policy_avg_prev_hos_days_60_month',
        'policy_total_prev_hos_outofpocket_12_month',
        'policy_total_prev_hos_outofpocket_24_month',
        'policy_total_prev_hos_outofpocket_36_month',
        'policy_total_prev_hos_outofpocket_60_month',
        'policy_max_prev_hos_outofpocket_12_month',
        'policy_max_prev_hos_outofpocket_24_month',
        'policy_max_prev_hos_outofpocket_36_month',
        'policy_max_prev_hos_outofpocket_60_month',
        'policy_min_prev_hos_outofpocket_12_month',
        'policy_min_prev_hos_outofpocket_24_month',
        'policy_min_prev_hos_outofpocket_36_month',
        'policy_min_prev_hos_outofpocket_60_month',
        'policy_avg_prev_hos_outofpocket_12_month',
        'policy_avg_prev_hos_outofpocket_24_month',
        'policy_avg_prev_hos_outofpocket_36_month',
        'policy_avg_prev_hos_outofpocket_60_month',
        'policy_hos_benefit_trend_12_month_vs_24_month',
        'policy_hos_outofpocket_trend_12_month_vs_24_month',
        'policy_hos_days_trend_12_month_vs_24_month',
        'policy_hos_avg_benefit_per_claim_6_month',
        'policy_hos_avg_benefit_per_claim_12_month',
        'policy_hos_avg_benefit_per_claim_24_month',
        'policy_hos_avg_benefit_per_claim_36_month',
        'policy_hos_avg_days_per_claim_6_month',
        'policy_hos_avg_days_per_claim_12_month',
        'policy_hos_avg_days_per_claim_24_month',
        'policy_hos_avg_days_per_claim_36_month',
        'policy_hos_avg_outofpocket_per_claim_6_month',
        'policy_hos_avg_outofpocket_per_claim_12_month',
        'policy_hos_avg_outofpocket_per_claim_24_month',
        'policy_hos_avg_outofpocket_per_claim_36_month',
        'policy_hos_outofpocket_to_spend_ratio_6_month',
        'policy_hos_outofpocket_to_spend_ratio_12_month',
        'policy_hos_outofpocket_to_spend_ratio_24_month',
        'policy_hos_outofpocket_to_spend_ratio_36_month',
        'policy_hos_outofpocket_to_benefit_ratio_6_month',
        'policy_hos_outofpocket_to_benefit_ratio_12_month',
        'policy_hos_outofpocket_to_benefit_ratio_24_month',
        'policy_hos_outofpocket_to_benefit_ratio_36_month'
         ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),

# roll up features ----------

# lhc
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_score_policy_lhc_{batch_process_id}_wrk",
        feature_names=[
        'lhc_persons_cnt',
        'min_lhc_person_age',
        'max_lhc_person_age',
        'avg_lhc_person_age',
        'min_lhc_person',
        'max_lhc_person',
        'avg_lhc_person',
        'min_policy_person_lhc_person_expiry_date',
        'max_policy_person_lhc_person_expiry_date',
        'policy_person_lhc_membership_expiry_date',
        'days_to_min_lhc_person_expiry_date',
        'days_to_max_lhc_person_expiry_date',
        'days_to_lhc_membership_expiry_date'
        ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),

# age
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_score_policy_age_{batch_process_id}_wrk",
        feature_names=[
        'contributor_age',
        'min_age',
        'max_age',
        'without_contributor_adult_age_max',
        'without_contributor_adult_age_min',
        'avg_age',
        'adult_age_min',
        'adult_age_max',
        'female_child_age_max',
        'female_adult_age_max',
        'female_adult_age_min',
        'female_child_age_min',
        'male_child_age_max',
        'male_adult_age_max',
        'male_adult_age_min',
        'male_child_age_min',
        'child_age_min',
        'child_age_max',
        'female_adult_cnt'
        ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),

# sales channel
FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_score_policy_sales_channel_{batch_process_id}_wrk",
        feature_names=[
        'sales_channel_name',
        'sales_channel_code'

        ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),

# HUGO interactions
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_score_policy_hugo_interactions_{batch_process_id}_wrk",
        feature_names=[
        'call_customer_service_cnt_1_month',
        'call_customer_service_cnt_3_month',
        'call_customer_service_cnt_6_month',
        'call_customer_service_cnt_9_month',
        'call_customer_service_cnt_12_month',
        'call_cover_review_cnt_1_month',
        'call_cover_review_cnt_3_month',
        'call_cover_review_cnt_6_month',
        'call_cover_review_cnt_9_month',
        'call_cover_review_cnt_12_month',
        'call_retention_cnt_1_month',
        'call_retention_cnt_3_month',
        'call_retention_cnt_6_month',
        'call_retention_cnt_9_month',
        'call_retention_cnt_12_month',
        'call_sales_cnt_1_month',
        'call_sales_cnt_3_month',
        'call_sales_cnt_6_month',
        'call_sales_cnt_9_month',
        'call_sales_cnt_12_month',
        'call_other_cnt_1_month',
        'call_other_cnt_3_month',
        'call_other_cnt_6_month',
        'call_other_cnt_9_month',
        'call_other_cnt_12_month',
        'messaging_cnt_1_month',
        'messaging_cnt_3_month',
        'messaging_cnt_6_month',
        'messaging_cnt_9_month',
        'messaging_cnt_12_month',
        'email_cnt_1_month',
        'email_cnt_3_month',
        'email_cnt_6_month',
        'email_cnt_9_month',
        'email_cnt_12_month',
        'retail_visit_cnt_1_month',
        'retail_visit_cnt_3_month',
        'retail_visit_cnt_6_month',
        'retail_visit_cnt_9_month',
        'retail_visit_cnt_12_month',
        'mybupa_login_cnt_1_month',
        'mybupa_login_cnt_3_month',
        'mybupa_login_cnt_6_month',
        'mybupa_login_cnt_9_month',
        'mybupa_login_cnt_12_month',
        'web_cnt_1_month',
        'web_cnt_3_month',
        'web_cnt_6_month',
        'web_cnt_9_month',
        'web_cnt_12_month'
    ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),

# SEIFA
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_score_policy_seifa_{batch_process_id}_wrk",
        feature_names=[
        'policy_person_membership_details_relationship',
        'person_location_state',
        'irsd_score_2021',
        'irsd_decile_2021',
        'irsad_score_2021',
        'irsad_decile_2021',
        'ier_score_2021',
        'ier_decile_2021',
        'ieo_score_2021',
        'ieo_decile_2021'
        ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),

# Life Rewards
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_score_policy_bupa_liferewards_{batch_process_id}_wrk",
        feature_names=[
        'blr_first_login_date',
        'blr_lifetime_tenure_days_min',
        'blr_lifetime_tenure_days_max',
        'blr_lifetime_tenure_days_avg',
        'blr_lifetime_tenure_days_sum',
        'blr_opt_out_flag_min',
        'blr_opt_out_flag_max',
        'blr_days_to_first_purchase_min',
        'blr_days_to_first_purchase_max',
        'blr_days_since_latest_use_min',
        'blr_days_since_latest_use_max',
        'order_count_1m_min',
        'order_count_1m_max',
        'order_count_1m_sum',
        'order_qty_1m_min',
        'order_qty_1m_max',
        'order_qty_1m_sum',
        'order_face_value_1m_min',
        'order_face_value_1m_max',
        'order_face_value_1m_sum',
        'order_total_paid_1m_min',
        'order_total_paid_1m_max',
        'order_total_paid_1m_sum',
        'order_count_3m_min',
        'order_count_3m_max',
        'order_count_3m_sum',
        'order_qty_3m_min',
        'order_qty_3m_max',
        'order_qty_3m_sum',
        'order_face_value_3m_min',
        'order_face_value_3m_max',
        'order_face_value_3m_sum',
        'order_total_paid_3m_min',
        'order_total_paid_3m_max',
        'order_total_paid_3m_sum',
        'order_count_6m_min',
        'order_count_6m_max',
        'order_count_6m_sum',
        'order_qty_6m_min',
        'order_qty_6m_max',
        'order_qty_6m_sum',
        'order_face_value_6m_min',
        'order_face_value_6m_max',
        'order_face_value_6m_sum',
        'order_total_paid_6m_min',
        'order_total_paid_6m_max',
        'order_total_paid_6m_sum',
        'order_count_12m_min',
        'order_count_12m_max',
        'order_count_12m_sum',
        'order_qty_12m_min',
        'order_qty_12m_max',
        'order_qty_12m_sum',
        'order_face_value_12m_min',
        'order_face_value_12m_max',
        'order_face_value_12m_sum',
        'order_total_paid_12m_min',
        'order_total_paid_12m_max',
        'order_total_paid_12m_sum',
        'order_count_24m_min',
        'order_count_24m_max',
        'order_count_24m_sum',
        'order_qty_24m_min',
        'order_qty_24m_max',
        'order_qty_24m_sum',
        'order_face_value_24m_min',
        'order_face_value_24m_max',
        'order_face_value_24m_sum',
        'order_total_paid_24m_min',
        'order_total_paid_24m_max',
        'order_total_paid_24m_sum',
        'order_count_lifetime_min',
        'order_count_lifetime_max',
        'order_count_lifetime_sum',
        'order_qty_lifetime_min',
        'order_qty_lifetime_max',
        'order_qty_lifetime_sum',
        'order_face_value_lifetime_min',
        'order_face_value_lifetime_max',
        'order_face_value_lifetime_sum',
        'order_total_paid_lifetime_min',
        'order_total_paid_lifetime_max',
        'order_total_paid_lifetime_sum',
        'order_count_lifetime_per_month_min',
        'order_count_lifetime_per_month_max',
        'order_count_lifetime_per_month_sum',
        'order_qty_lifetime_per_month_min',
        'order_qty_lifetime_per_month_max',
        'order_qty_lifetime_per_month_sum',
        'order_face_value_lifetime_per_month_min',
        'order_face_value_lifetime_per_month_max',
        'order_face_value_lifetime_per_month_sum',
        'order_total_paid_lifetime_per_month_min',
        'order_total_paid_lifetime_per_month_max',
        'order_total_paid_lifetime_per_month_sum',
        'blr_recent_event_date',
        'blr_recent_order_item',
        'blr_recent_quantity',
        'blr_recent_total_face_value',
        'blr_recent_total_paid',
        'top1_24m_last_order_date',
        'top1_24m_order_item',
        'top1_24m_quantity',
        'top1_24m_total_face_value',
        'top1_24m_total_paid',
        'top2_24m_last_order_date',
        'top2_24m_order_item',
        'top2_24m_quantity',
        'top2_24m_total_face_value',
        'top2_24m_total_paid',
        'top3_24m_last_order_date',
        'top3_24m_order_item',
        'top3_24m_quantity',
        'top3_24m_total_face_value',
        'top3_24m_total_paid',
        'top1_lifetime_last_order_date',
        'top1_lifetime_order_item',
        'top1_lifetime_quantity',
        'top1_lifetime_total_face_value',
        'top1_lifetime_total_paid',
        'top2_lifetime_last_order_date',
        'top2_lifetime_order_item',
        'top2_lifetime_quantity',
        'top2_lifetime_total_face_value',
        'top2_lifetime_total_paid',
        'top3_lifetime_last_order_date',
        'top3_lifetime_order_item',
        'top3_lifetime_quantity',
        'top3_lifetime_total_face_value',
        'top3_lifetime_total_paid'
        ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
        ),
    # Complaints
    FeatureLookup(
        table_name=f"{ml_catalog}.{ml_schema}.rfc_score_policy_complaints_{batch_process_id}_wrk",
        feature_names=[
        'complaint_cnt_7d',
        'complaint_cnt_1m',
        'complaint_cnt_3m',
        'complaint_cnt_6m',
        'complaint_cnt_12m',
        'complaint_cnt_24m',
        'complaint_cnt_5y',
        'complaint_escalated_cnt_12m',
        'complaint_active_cnt_12m',
        'complaint_benefit_cnt_12m',
        'complaint_benefit_escalated_cnt_12m',
        'complaint_benefit_cnt_5y',
        'complaint_payments_cnt_12m',
        'complaint_payments_escalated_cnt_12m',
        'complaint_payments_cnt_5y',
        'complaint_communication_cnt_12m',
        'complaint_communication_escalated_cnt_12m',
        'complaint_communication_cnt_5y',
        'complaint_membership_cnt_12m',
        'complaint_membership_escalated_cnt_12m',
        'complaint_membership_cnt_5y',
        'complaint_provider_cnt_12m',
        'complaint_provider_escalated_cnt_12m',
        'complaint_provider_cnt_5y',
        'complaint_reward_cnt_12m',
        'complaint_reward_escalated_cnt_12m',
        'complaint_reward_cnt_5y',
        'complaint_service_cnt_12m',
        'complaint_service_escalated_cnt_12m',
        'complaint_service_cnt_5y',
        'complaint_other_cnt_12m',
        'complaint_other_escalated_cnt_12m',
        'complaint_other_cnt_5y',
        'complaint_latest_escalated_flag',
        'complaint_latest_isresolved_flag'
         ],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
    # suspension activity
    FeatureLookup(
        table_name=f"{lakehouse_catalog}.{fs_schema}.policy_suspensionactivity",
        feature_names=[
        'policy_is_hi_suspension_fh_start_date',
        'policy_is_hi_suspension_fh_end_date'],
        lookup_key="policy_id",
        timestamp_lookup_key="effective_dttm"
    ),
]


# COMMAND ----------

# DBTITLE 1,Prod
# CHANGE V2 (perf): the 23 product/premium columns (pp_map) are now carried on the SPINE instead of being joined onto the
# ~700-column feature matrix afterwards. V1 shuffled the whole wide table for that join and re-ran it (plus the entity build)
# again for the duplicate-check count(). create_training_set keeps extra spine columns, so no later join is needed.
pp_map = [  # (entity column, training column, type)
  ("Business_Effective_Dttm",      "policy_business_effective_date",         "date"),
  ("Business_Expiry_Dttm",         "policy_business_expiry_date",            "date"),
  ("Policy_Start_Dt",              "policy_start_dt",                        "date"),
  ("Policy_End_Dt",                "policy_end_dt",                          "date"),
  ("Policy_Status_Cd",             "policy_status_cd",                       "string"),
  ("Portfolio_Dsc",                "policy_portfolio_dsc",                   "string"),
  ("Package_Dsc",                  "policy_package_dsc",                     "string"),
  ("Hospital_Product_Id",          "policy_hospital_product_id",             "int"),
  ("Hospital_Product_Rank",        "policy_hospital_product_rank",           "int"),
  ("Extras_Product_Id",            "policy_extras_product_id",               "int"),
  ("Extras_Product_Rank",          "policy_extras_product_rank",             "int"),
  ("Pharmacy_Product_Id",          "policy_pharmacy_product_id",             "int"),
  ("Pharmacy_Product_Rank",        "policy_pharmacy_product_rank",           "int"),
  ("Ambulance_Product_Id",         "policy_ambulance_product_id",            "string"),
  ("Ambulance_Product_Rank",       "policy_ambulance_product_rank",          "string"),
  ("Cover_Type",                   "policy_cover_type",                      "string"),
  ("Fund_No",                      "policy_fund_no",                         "string"),
  ("Package_Cd",                   "policy_package_cd",                      "string"),
  ("Family_Type",                  "policy_family_type",                     "string"),
  ("Family_Type_Code",             "policy_family_type_code",                "string"),
  ("Prem_Business_Effective_Dttm", "policy_premium_business_effective_dttm", "timestamp"),
  ("Prem_Business_Expiry_Dttm",    "policy_premium_business_expiry_dttm",    "timestamp"),
  ("Annual_Base_Rate_Amt",         "policy_annual_base_rate_amt",            "decimal(11,2)"),
]

spine_df = entity_policy_member_rfc_df.select(
    "policy_id",
    "effective_dttm",
    *[F.col(src).cast(typ).alias(tgt) for src, tgt, typ in pp_map]
)

training_set = client.create_training_set(
    df=spine_df,
    feature_lookups=feature_lookups_policy,
    lookback_window=timedelta(days=3),
    label=None
)


# COMMAND ----------

# DBTITLE 1,Materialise point-in-time scoring features
# Retain the RFC three-day lookback and checkpoint the wide join once.
pit_table = f"{ml_catalog}.{ml_schema}.rfc_scoring_features_{batch_process_id}_point_in_time_wrk"

(
    training_set
    .load_df()
    .write
    .format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(pit_table)
)

features_df = spark.table(pit_table)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Add interest rates, tenure and derived policy features

# COMMAND ----------

print(f"Number of columns in features_df: {len(features_df.columns)}")

# COMMAND ----------

# DBTITLE 1,Cash Rate
from pyspark.sql.functions import col, lit, to_date, when, floor, datediff, row_number
from pyspark.sql.window import Window

# Resolve rates at the same timestamp as the policy feature lookup.
entity_date_df = spark.range(1).select(
    to_date(lit(as_of_date)).alias("as_of_date"),
    to_timestamp(lit(yesterday)).alias("effective_dttm"),
)

# 2. Join with financial_interest_rate_money_market (cash rate)
# spark.table(f"{lakehouse_catalog}.brz_rdm.financial_interest_rate_money_market")
# {lakehouse_catalog}.brz_rdm.financial_lending_rate_housing

cash_rate_df = (
    spark.table(f"{lakehouse_catalog}.brz_rdm.financial_interest_rate_money_market")
    .filter((col("edp_is_current") == True) & (col("edp_record_type") != "D") & col("FIRMMCRTD").isNotNull())
)
window_spec_cr = Window.partitionBy("as_of_date").orderBy(col("Series_ID").desc())

cash_rate_join_df = (
    entity_date_df
    .join(cash_rate_df, cash_rate_df.Series_ID <= entity_date_df.as_of_date, "left")
    .withColumn("rn", row_number().over(window_spec_cr))
    .filter(col("rn") == 1)
    .select("effective_dttm", col("FIRMMCRTD").alias("cash_rate_target"))
)

# CHANGE V2 (perf): broadcast the 12-row result. A shuffle join on only 12 distinct keys funnels the whole wide table into <=12 skewed partitions.
features_df = features_df.join(F.broadcast(cash_rate_join_df), "effective_dttm", "left")

# 3. Join with housing lending rate
# {lakehouse_catalog}.brz_rdm.financial_lending_rate_housing
# bdp4_prod_lh
housing_rate_df = (
    spark.table(f"{lakehouse_catalog}.brz_rdm.financial_lending_rate_housing")
    .filter((col("edp_is_current") == True) & (col("edp_record_type") != "D"))
)
window_spec_hr = Window.partitionBy("as_of_date").orderBy(col("Series_ID").desc())

housing_rate_join_df = (
    housing_rate_df
    .join(entity_date_df, housing_rate_df.Series_ID <= entity_date_df.as_of_date, "inner")
    .withColumn("rn", row_number().over(window_spec_hr))
    .filter(col("rn") == 1)
    .select("effective_dttm", col("FLRHOOTL").alias("housing_lending_rate"))
)

# CHANGE V2 (perf): broadcast the 12-row result (see cash rate join above).
features_df = features_df.join(F.broadcast(housing_rate_join_df), "effective_dttm", "left")

# 4. Apply casting and business rules
features_df = (
    features_df
    .withColumn("policy_hospital_product_id", col("policy_hospital_product_id").cast("int"))
    .withColumn("policy_hospital_product_rank", col("policy_hospital_product_rank").cast("int"))
    .withColumn("policy_extras_product_id", col("policy_extras_product_id").cast("int"))
    .withColumn("policy_extras_product_rank", col("policy_extras_product_rank").cast("int"))
    .withColumn("policy_pharmacy_product_id", col("policy_pharmacy_product_id").cast("int"))
    .withColumn("policy_pharmacy_product_rank", col("policy_pharmacy_product_rank").cast("int"))
    .withColumn("state",
        when(col("person_location_state").isNull() | (col("person_location_state") == "OT"), "NSW")
        .when(col("person_location_state") == "ACT", "NSW")
        .otherwise(col("person_location_state"))
    )
    .withColumn("policy_family_type",
        when(col("policy_family_type").isNull(), "Single").otherwise(col("policy_family_type"))
    )
)


# COMMAND ----------

# DBTITLE 1,Tenure Derive

# 5. Add tenure and derived columns

tenure_days = datediff(to_date(col("effective_dttm")), to_date(col("policy_start_dt")))
tenure_years = floor(tenure_days / 365)
tenure_months = floor(tenure_days / 30.42)

propensity_df = (
  features_df
  .withColumn("TENURE_DAYS", tenure_days)
  .withColumn("TENURE_YEARS", tenure_years)
  .withColumn("TENURE_MONTHS", tenure_months)

  .withColumn("Ancl_group_CorporateAncillaryOffsale",
              when((col("policy_is_ancl_prod_off_sale") == "Y") & (col("policy_is_ancl_prod_corp") == "Y"), lit("Y"))
              )
  .withColumn("Ancl_group_CorporateAncillaryOnsale",
              when(col("policy_is_ancl_prod_off_sale").isNull() & (col("policy_is_ancl_prod_corp") == "Y"), lit("Y"))
              )
  .withColumn("Ancl_group_NoAncillary",
              when(col("policy_ancillary_product_id").isNull(), lit("Y"))
              )
  .withColumn("Ancl_group_RetailAncillaryOffsale",
              when((col("policy_is_ancl_prod_off_sale") == "Y") & col("policy_is_ancl_prod_corp").isNull(), lit("Y"))
              )
  .withColumn("Ancl_group_RetailAncillaryOnsale",
              when(col("policy_is_ancl_prod_off_sale").isNull() & col("policy_is_ancl_prod_corp").isNull(), lit("Y"))
              )
  .withColumn("Hosp_group_CorporateHospitalOffsale",
              when((col("policy_is_hosp_prod_off_sale") == "Y") & (col("policy_is_hosp_prod_corp") == "Y"), lit("Y"))
              )
  .withColumn("Hosp_group_CorporateHospitalOnsale",
              when(col("policy_is_hosp_prod_off_sale").isNull() & (col("policy_is_hosp_prod_corp") == "Y"), lit("Y"))
              )
  .withColumn("Hosp_group_NoHospital",
              when(col("policy_hospital_product_id").isNull(), lit("Y"))
              )
  .withColumn("Hosp_group_OverseasHospitalOnsale",
              when(col("policy_is_hosp_prod_off_sale").isNull() & (col("policy_overseas_type") == "Y"), lit("Y"))
              )
  .withColumn("Hosp_group_RetailHospitalOffsale",
              when((col("policy_is_hosp_prod_off_sale") == "Y") & col("policy_is_hosp_prod_corp").isNull(), lit("Y"))
              )
  .withColumn("Hosp_group_RetailHospitalOnsale",
              when(col("policy_is_hosp_prod_off_sale").isNull() & col("policy_is_hosp_prod_corp").isNull(), lit("Y"))
              )
  .withColumn("MEMBERSHIP_STATUS_SUSPENDED",
              when(col("policy_member_financial_status") == "S", lit("Y"))
              )

    # New suspension duration columns
  .withColumn("DAYS_FinSusp",
              datediff(to_date(col("policy_is_hi_suspension_fh_end_date"), "yyyyMMdd"), to_date(col("policy_is_hi_suspension_fh_start_date"), "yyyyMMdd"))
              )
  .withColumn("NUM_DAYS_Since_Latest_FinSusp",
              datediff(to_date(col("effective_dttm")), to_date(col("policy_is_hi_suspension_fh_start_date"), "yyyyMMdd"))
              )
  # Switcher derived features
# REVIEW NOTE (not changed): months_to_rate_rise / months_to_end_of_fy use the month of policy_start_dt, whereas the _v2 versions
# below use effective_dttm. Please confirm which is intended - this was left as-is because it would change feature values.
.withColumn("months_to_rate_rise",
            when(F.month(col("policy_start_dt")) == 4, lit(0))
            .when(F.month(col("policy_start_dt")) < 4, 4 - F.month(col("policy_start_dt")))
            .otherwise(12 - F.month(col("policy_start_dt")) + 4)
            )
.withColumn("months_to_end_of_fy",
            when(F.month(col("policy_start_dt")) == 6, lit(0))
            .when(F.month(col("policy_start_dt")) < 6, 6 - F.month(col("policy_start_dt")))
            .otherwise(12 - F.month(col("policy_start_dt")) + 6)
            )
  .withColumn("tenure_le_1y",
              when(col("TENURE_MONTHS") <= 12, lit(1)).otherwise(lit(0))
              )
  .withColumn("policy_status_active",
             when(F.lower(F.col("policy_status_cd")) == "active", lit(1)).otherwise(lit(0))
              )
  .withColumn("has_child_under_1yr",
            when(col("child_age_min") < 1, lit(1)).otherwise(lit(0))
            )
  .withColumn("non_contributor_turning_30_within_1yr",
            when(
                (col("without_contributor_adult_age_min") <= 29) &
                (col("without_contributor_adult_age_max") >= 29),
                lit(1)
            ).otherwise(lit(0))
            )
  .withColumn("months_to_rate_rise_v2", F.when((F.month(F.col('effective_dttm'))>=1) & (F.month(F.col('effective_dttm'))<=4), F.round(F.months_between(F.make_date(F.year(F.col('effective_dttm')),F.lit(4),F.lit(30)), F.to_date(F.col("effective_dttm"))), 1)).otherwise(F.round(F.months_between(F.make_date(F.year(F.col('effective_dttm'))+1,F.lit(4),F.lit(30)), F.to_date(F.col("effective_dttm"))), 1)))
  .withColumn("months_to_EOF_v2", F.when((F.month(F.col('effective_dttm'))>=1) & (F.month(F.col('effective_dttm'))<=6), F.round(F.months_between(F.make_date(F.year(F.col('effective_dttm')),F.lit(6),F.lit(30)), F.to_date(F.col("effective_dttm"))), 1)).otherwise(F.round(F.months_between(F.make_date(F.year(F.col('effective_dttm'))+1,F.lit(6),F.lit(30)), F.to_date(F.col("effective_dttm"))), 1)))

)

# COMMAND ----------

# DBTITLE 1,Prepare one scoring record per policy and effective timestamp
# Align with Switcher's output grain. Preserve RFC names and feature types.
scoring_df = propensity_df.dropDuplicates(["policy_id", "effective_dttm"])

# COMMAND ----------

# DBTITLE 1,Publish the scoring input through BupaML
"""Write the scoring inputs with the batch metadata used by score_model_rfc.

Inputs:
    Policy features for one snapshot and the resolved BupaML batch.
Outputs:
    Scoring input table and an operational record count for the written batch.
"""
resolved_user_prefix = "" if user_prefix is None or user_prefix == "" else user_prefix + "_"
input_table_name = f"{resolved_user_prefix}{model_meta.cleaned_model_name}_score_input"
full_input_table_name = f"{model_meta.catalog}.{model_meta.data_schema}.{input_table_name}"
print(f"Writing to {full_input_table_name}")

written_table = write_input_table(
    bupamodel=model_meta,
    df=scoring_df,
    input_table_name=input_table_name,
    batch_process_dttm=str(batch_process_dttm),
    catalog=model_meta.catalog,
    batch_process_id=batch_process_id,
    deidentified=False,
    add_encrypted_id=False,
    id_column="policy_id"
)


# Measure the written batch without recomputing the scoring features.
scoring_row_count = (
    spark.table(full_input_table_name)
    .where(col("batch_process_id") == batch_process_id)
    .count()
)
log_metrics(
    model_name=model_meta.model_name,
    metric_name=logging_prefix + "scoring_df_record_count",
    metric_value=scoring_row_count,
    batch_process_id=batch_process_id,
)
print("Scoring input table", full_input_table_name)
print("Batch process ID", batch_process_id)
print("Persisted policies", scoring_row_count)
