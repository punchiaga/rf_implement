"""Prepare monthly RFC policy snapshots for the downstream policy manifest job.

The population is unsampled. The approved split job selects one snapshot per
policy for Stage 1 while calibration retains all eligible monthly observations.
"""

from __future__ import annotations

import calendar
import json
import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any
from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.functions import (
    col,
    lit,
    to_date,
    when,
    floor,
    datediff,
    to_timestamp,
    row_number,
)
from pyspark.sql.window import Window

ROLLUPS = (
    "lhc",
    "age",
    "sales_channel",
    "hugo_interactions",
    "seifa",
    "complaints",
    "bupa_liferewards",
)
DEFAULTS = {
    "ml_catalog": "bdp4_prod_ml_build",
    "ml_schema": "hi_customer_right_fit_cover_data",
    "lakehouse_catalog": "bdp4_prod_lh",
    "fs_schema": "ml_hi_feature_store",
    "config_location": "../../config",
    "model_name": "hi_right_fit_cover",
    "user_prefix": "",
    "batch_process_id": "",
    "batch_process_dttm": "",
    "train_start_date": "2025-01-01",
    "num_of_months": 12,
    "snapshot_overrides": {"2025-06-30": "2025-06-29"},
    "policy_statuses": ["active", "suspended"],
    "financial_statuses": ["A", "G"],
    "apply_tenure_exclusion": False,
    "min_tenure_months": 0,
    "target_lag_days": 3,
    "label_window_days": 90,
    "lookback_days": 3,
    "exclude_migration_1_hospital": True,
    "exclude_migration_2_extras": False,
    "sprinklr_cutoff": "2024-12-31",
    "outcomes_available_through": "2026-04-03",
    "preflight_only": True,
    "allow_output_overwrite": False,
}


def _parse(key: str, value: Any) -> Any:
    """Parse a job setting using the type of its documented default.

    Args:
        key: Supported RFC preparation setting.
        value: Widget text or native metadata value.
    Returns:
        Validated scalar, list or snapshot substitution mapping.
    """
    default = DEFAULTS[key]
    if isinstance(value, str):
        value = value.strip()
        if not isinstance(default, str):
            value = json.loads(value.lower() if isinstance(default, bool) else value)
    if type(value) is not type(default):
        raise ValueError(f"Unexpected value for {key}: {value!r}")
    return value


def snapshot_dates(settings: dict) -> tuple[str, ...]:
    """Resolve chronological month ends with explicit source outage substitutions.

    Args:
        settings: Parsed preparation settings.
    Returns:
        One ISO date per month in the requested study period.
    """
    start = date.fromisoformat(settings["train_start_date"])
    n = settings["num_of_months"]
    if start.day != 1 or not 1 <= n <= 60:
        raise ValueError("Use the first day of a month and 1 to 60 months.")
    result = []
    for i in range(n):
        year, month = divmod(start.year * 12 + start.month - 1 + i, 12)
        month += 1
        end = date(year, month, calendar.monthrange(year, month)[1]).isoformat()
        actual = date.fromisoformat(settings["snapshot_overrides"].get(end, end))
        if (actual.year, actual.month) != (year, month):
            raise ValueError(f"Snapshot override must remain in {end[:7]}.")
        result.append(actual.isoformat())
    return tuple(result)


@dataclass(frozen=True)
class PrepConfig:
    """Resolved input settings, source batch timestamp and output names."""

    values: dict
    stamp: datetime
    dates: tuple[str, ...]

    @property
    def prefix(self) -> str:
        """Return the isolated RFC prefix shared by intermediate and final tables."""
        prefix = self.values["user_prefix"].rstrip("_")
        return f"{prefix}_rfc" if prefix else "rfc"

    @property
    def output(self) -> str:
        """Return the fully qualified RFC monthly table for the current batch."""
        return f"{self.values['ml_catalog']}.{self.values['ml_schema']}.{self.prefix}_training_{self.values['batch_process_id']}"

    def work(self, kind: str) -> str:
        """Resolve a batch-owned work table from its logical key.

        Args:
            kind: Entity, policy rollup, feature checkpoint or event table key.
        Returns:
            Fully qualified Delta table name.
        """
        c = self.values
        tail = "_point_in_time" if kind == "training_features" else ""
        return f"{c['ml_catalog']}.{c['ml_schema']}.{self.prefix}_{kind}_{c['batch_process_id']}{tail}_wrk"


def resolve_config(widgets: Any) -> tuple[Any, PrepConfig]:
    """Resolve BupaML metadata and widget overrides once per execution.

    Args:
        widgets: Databricks widget interface. Supplied job parameters take precedence.
    Returns:
        BupaModel and validated batch settings. No tables are changed.
    """
    from BupaML import BupaModel
    from BupaML.ml.utils import generate_batch_process_dttm

    existing = widgets.getAll()
    identity = {
        k: existing.get(k, DEFAULTS[k]).strip()
        for k in ("ml_catalog", "config_location", "model_name")
    }
    if identity["model_name"] != "hi_right_fit_cover":
        raise ValueError("Use the RFC metadata name hi_right_fit_cover.")
    model = BupaModel(
        config_location=identity["config_location"],
        model_name=identity["model_name"],
        catalog=identity["ml_catalog"],
    )
    extras = (model.model_extra_args or {}).get("prep", {})
    defaults = {
        **DEFAULTS,
        "ml_schema": model.data_schema or DEFAULTS["ml_schema"],
        **extras,
        **identity,
    }
    values = {}
    for key in DEFAULTS:
        default = defaults[key]
        if key not in existing:
            if type(default) is bool:
                widgets.dropdown(key, str(default).lower(), ["true", "false"])
            else:
                widgets.text(
                    key, default if isinstance(default, str) else json.dumps(default)
                )
        values[key] = _parse(key, existing.get(key, default))
    stamp = generate_batch_process_dttm(
        values["batch_process_dttm"], return_tz="datetime"
    )
    values["batch_process_id"] = values["batch_process_id"] or stamp.strftime(
        "%Y%m%d%H%M%S"
    )
    for key in (
        "ml_catalog",
        "ml_schema",
        "lakehouse_catalog",
        "fs_schema",
        "user_prefix",
    ):
        if key == "user_prefix" and not values[key]:
            continue
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", values[key]):
            raise ValueError(f"Invalid identifier for {key}.")
    if not re.fullmatch(r"[A-Za-z0-9_]+", values["batch_process_id"]):
        raise ValueError("Invalid batch_process_id.")
    for key in ("policy_statuses", "financial_statuses"):
        if not values[key] or any(
            not re.fullmatch("[A-Za-z0-9_ -]+", v) for v in values[key]
        ):
            raise ValueError(f"Invalid {key}.")
    if (
        min(values["min_tenure_months"], values["target_lag_days"]) < 0
        or min(values["label_window_days"], values["lookback_days"]) < 1
    ):
        raise ValueError("Check tenure, label window, lag and feature lookback.")
    values["sprinklr_cutoff"] = date.fromisoformat(
        values["sprinklr_cutoff"]
    ).isoformat()
    dates = snapshot_dates(values)
    maturity = date.fromisoformat(dates[-1]) + timedelta(
        days=values["target_lag_days"] + values["label_window_days"]
    )
    if maturity > date.fromisoformat(values["outcomes_available_through"]):
        raise ValueError(
            f"Confirm complete source events through {maturity} before labelling this batch."
        )
    return model, PrepConfig(values, stamp, dates)


def _write_delta(frame: DataFrame, table: str, overwrite: bool) -> None:
    """Create a Delta table or explicitly replace its existing batch.

    Args:
        frame: Distributed records to materialise.
        table: Batch-scoped destination.
        overwrite: Explicit rebuild flag.
    """
    writer = frame.write.format("delta")
    if overwrite:
        writer = writer.mode("overwrite").option("overwriteSchema", "true")
    writer.saveAsTable(table)


def _audit(frame: DataFrame, dates: tuple[str, ...], labelled: bool) -> dict:
    """Check policy uniqueness, snapshot coverage and label validity in one aggregation.

    Args:
        frame: Entity or labelled data at policy and snapshot grain.
        dates: Required snapshot dates.
        labelled: Whether to reconcile the target and positive count.
    Returns:
        Compact per-date row and event totals for publication and monitoring.
    """
    measures = [
        F.count("*").alias("rows"),
        F.countDistinct("policy_id").alias("policies"),
    ]
    if labelled:
        measures.extend(
            [
                F.count(when(col("target").isin(0, 1), 1)).alias("valid"),
                F.sum("target").alias("positives"),
            ]
        )
    rows = (
        frame.groupBy(to_date("effective_dttm").alias("snapshot"))
        .agg(*measures)
        .collect()
    )
    if {str(r.snapshot) for r in rows} != set(dates):
        raise ValueError("Missing or unexpected snapshot dates. Check source coverage.")
    for r in rows:
        if r.rows != r.policies or (labelled and r.rows != r.valid):
            raise ValueError(f"Invalid policy keys or labels at {r.snapshot}.")
    return {str(r.snapshot): r.asDict() for r in rows}


class RFCTrainingPreparation:
    """Coordinate one batch of policy features and prospective cover review outcomes."""

    def __init__(
        self, spark: SparkSession, model: Any, cfg: PrepConfig, logger: logging.Logger
    ):
        """Bind the active session and BupaML identity to this batch.

        Args:
            spark: Databricks Spark session.
            model: Configured RFC BupaModel.
            cfg: Settings resolved once by the notebook.
            logger: BupaML framework logger.
        """
        self.spark, self.model, self.cfg, self.logger = spark, model, cfg, logger
        self.c = cfg.values
        self.view = f"{cfg.prefix}_{self.c['batch_process_id']}_entity"
        self.rollups = {k: cfg.work("train_policy_" + k) for k in ROLLUPS}
        self.destinations = [
            cfg.work("entity_policy"),
            *self.rollups.values(),
            cfg.work("training_features"),
            cfg.work("target_events"),
            cfg.output,
        ]

    def preflight(self) -> None:
        """Inspect source schemas and existing batch outputs without modifying any tables."""
        if self.spark.conf.get("spark.sql.session.timeZone") not in (
            "UTC",
            "Etc/UTC",
            "Z",
            "+00:00",
        ):
            raise ValueError(
                "Run preparation in UTC to preserve the 23:59 snapshot date."
            )
        c = self.c
        ml_catalog, ml_schema, lakehouse_catalog, fs_schema = (
            c[k] for k in ("ml_catalog", "ml_schema", "lakehouse_catalog", "fs_schema")
        )
        required_source_tables = {
            f"{lakehouse_catalog}.gld_policy_vw.dim_hi_policy_product_hist": {
                "Policy_Id",
                "Business_Effective_Dttm",
                "Business_Expiry_Dttm",
                "Policy_Start_Dt",
                "Policy_End_Dt",
                "Policy_Status_Cd",
                "Portfolio_Dsc",
                "Package_Cd",
                "Family_Type",
                "Fund_No",
                "Package_Dsc",
                "Cover_Type",
                "Hospital_Product_Id",
                "Hospital_Product_Rank",
                "Extras_Product_Id",
                "Extras_Product_Rank",
                "Pharmacy_Product_Id",
                "Pharmacy_Product_Rank",
                "Ambulance_Product_Id",
                "Ambulance_Product_Rank",
            },
            f"{lakehouse_catalog}.{fs_schema}.policy_memberfinancialstatus": {
                "policy_id",
                "effective_dttm",
                "policy_member_financial_status",
            },
            f"{lakehouse_catalog}.slv_product.hi_package_standard_base_rate": {
                "Fund_No",
                "Package_Cd",
                "Family_Type_Cd",
                "Business_Effective_Dttm",
                "Business_Expiry_Dttm",
                "Annual_Base_Rate_Amt",
                "edp_is_current",
                "edp_record_type",
            },
            f"{lakehouse_catalog}.slv_customer.hi_insured_person": {
                "person_id",
                "policy_id",
                "policy_start_dt",
                "policy_end_dt",
                "edp_is_current",
                "edp_record_type",
                "is_ceased_ind",
            },
            f"{lakehouse_catalog}.brz_rdm.financial_interest_rate_money_market": {
                "Series_ID",
                "FIRMMCRTD",
                "edp_is_current",
                "edp_record_type",
            },
            f"{lakehouse_catalog}.brz_rdm.financial_lending_rate_housing": {
                "Series_ID",
                "FLRHOOTL",
                "edp_is_current",
                "edp_record_type",
            },
            f"{lakehouse_catalog}.brz_hugo.customer_info_category": {
                "CATEGORY_ID",
                "CATEGORY",
                "edp_is_current",
                "edp_record_type",
            },
            f"{lakehouse_catalog}.brz_hugo.customer_info": {
                "POLICY_ID",
                "CREATE_DATE",
                "CATEGORY_ID",
                "SESSION_ID",
                "edp_is_current",
                "edp_record_type",
            },
            f"{lakehouse_catalog}.brz_hugo.hugo_session_log": {
                "SESSION_ID",
                "CONTACT_METHOD",
                "INITIATED_BY",
                "edp_is_current",
                "edp_record_type",
            },
            f"{lakehouse_catalog}.brz_sprinklr.case_extract": {
                "Customer_Membership_ID",
                "Assign_To_Team",
                "Creation_Time",
                "Case_Number",
                "edp_is_current",
                "edp_record_type",
            },
            f"{lakehouse_catalog}.{fs_schema}.policy_coverchangefeaturesfuture": {
                "policy_id",
                "effective_dttm",
                "policy_future_coverchange_date",
                "policy_future_coverchange_dtls",
            },
        }
        required_feature_tables = [
            f"{ml_catalog}.{ml_schema}.RFC_policy_member_membershiplifetimehealthcover",
            f"{ml_catalog}.{ml_schema}.rfc_policy_member_personalattributes",
            f"{ml_catalog}.{ml_schema}.RFC_policy_member_saleschannel",
            f"{ml_catalog}.{ml_schema}.rfc_person_hugoinboundinteractions",
            f"{ml_catalog}.{ml_schema}.rfc_policy_member_personmembershipdetails",
            f"{ml_catalog}.{ml_schema}.RFC_person_seifasa1sa2",
            f"{ml_catalog}.{ml_schema}.rfc_person_complaintsfeatures",
            f"{ml_catalog}.{ml_schema}.rfc_person_bupaliferewards",
        ]
        for name in required_feature_tables:
            required_source_tables[name] = {"effective_dttm"}
        # Check external feature projections before any expensive entity writes.
        for spec in self._lookup_specs():
            if spec["table_name"] not in self.rollups.values():
                required_source_tables[spec["table_name"]] = {
                    spec["lookup_key"],
                    spec["timestamp_lookup_key"],
                    *spec["feature_names"],
                }
        future = required_source_tables[
            f"{lakehouse_catalog}.{fs_schema}.policy_coverchangefeaturesfuture"
        ]
        if c["exclude_migration_1_hospital"]:
            future.add("policy_hospital_product_id_future")
        if c["exclude_migration_2_extras"]:
            future.add("policy_ancillary_product_id_future")
        for name, columns in required_source_tables.items():
            actual = {x.lower() for x in self.spark.table(name).columns}
            missing = {x for x in columns if x.lower() not in actual}
            if missing:
                raise ValueError(f"{name} missing columns {sorted(missing)}")
        existing = [
            name for name in self.destinations if self.spark.catalog.tableExists(name)
        ]
        if existing and not c["allow_output_overwrite"] and not c["preflight_only"]:
            raise FileExistsError(
                f"Choose a fresh batch or explicitly enable rebuild: {existing}"
            )
        self.logger.info(
            f"Sources checked={len(required_source_tables)} | destination={self.cfg.output} | existing={existing}"
        )

    def _snapshot(self, effective_date: str) -> DataFrame:
        """Select eligible policy products and matching premiums for one as-of date.

        Args:
            effective_date: ISO date from the resolved monthly calendar.
        Returns:
            One eligible product record per policy, with premium provenance.
        """
        config = self.c
        spark = self.spark
        lakehouse_catalog, fs_schema = config["lakehouse_catalog"], config["fs_schema"]
        # The V2 rule retains null portfolios for ambulance-only cover.
        policy_hist_df = (
            spark.table(f"{lakehouse_catalog}.gld_policy_vw.dim_hi_policy_product_hist")
            .filter(
                F.col("Business_Effective_Dttm")
                < F.date_add(F.lit(effective_date).cast("date"), 1)
            )
            .filter(F.col("Business_Expiry_Dttm") >= F.lit(effective_date).cast("date"))
            .filter(col("Policy_Status_Cd").isin(config["policy_statuses"]))
            .filter(
                "(Portfolio_Dsc  NOT LIKE 'International %' OR Portfolio_Dsc IS NULL)"
            )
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
                "Package_Cd",
            )
        )

        fin_status_df = (
            spark.table(f"{lakehouse_catalog}.{fs_schema}.policy_memberfinancialstatus")
            .filter(
                (F.col("effective_dttm") >= F.lit(effective_date).cast("date"))
                & (
                    F.col("effective_dttm")
                    < F.date_add(F.lit(effective_date).cast("date"), 1)
                )
            )
            .filter(
                F.col("policy_member_financial_status").isin(
                    config["financial_statuses"]
                )
            )
            .select("policy_id", "policy_member_financial_status")
        )

        filtered_df = (
            policy_hist_df.alias("a")
            .join(
                fin_status_df.alias("f"),
                F.col("a.policy_id") == F.col("f.policy_id"),
                how="inner",
            )
            .select("a.*", "f.policy_member_financial_status")
        )

        if config["apply_tenure_exclusion"]:
            min_tenure_days = config["min_tenure_months"] * 30
            filtered_df = filtered_df.filter(
                F.datediff(F.lit(effective_date), F.col("Policy_Start_Dt"))
                >= min_tenure_days
            )

        base_rate_df = (
            spark.table(
                f"{lakehouse_catalog}.slv_product.hi_package_standard_base_rate"
            )
            .filter("edp_is_current = true")
            .filter("edp_record_type <> 'D'")
            .select(
                "Fund_No",
                "Package_Cd",
                "Family_Type_Cd",
                "Business_Effective_Dttm",
                "Business_Expiry_Dttm",
                "Annual_Base_Rate_Amt",
            )
        )

        joined_df = (
            filtered_df.alias("a")
            .join(
                F.broadcast(base_rate_df.alias("b")),
                (F.col("a.Fund_No") == F.col("b.Fund_No"))
                & (F.col("a.Package_Cd") == F.col("b.Package_Cd"))
                & (F.col("a.Family_Type_Code") == F.col("b.Family_Type_Cd"))
                & (
                    F.col("a.effective_date").between(
                        F.col("b.Business_Effective_Dttm"),
                        F.col("b.Business_Expiry_Dttm"),
                    )
                ),
                how="left",
            )
            .select(
                "a.*",
                "b.Annual_Base_Rate_Amt",
                F.col("b.Business_Effective_Dttm").alias(
                    "Prem_Business_Effective_Dttm"
                ),
                F.col("b.Business_Expiry_Dttm").alias("Prem_Business_Expiry_Dttm"),
            )
        )

        dedup_window = Window.partitionBy("policy_id").orderBy(
            F.col("Business_Effective_Dttm").desc(),
            F.col("Business_Expiry_Dttm").desc(),
            F.col("Prem_Business_Effective_Dttm").desc_nulls_last(),
        )
        joined_df = (
            joined_df.withColumn("_rn", F.row_number().over(dedup_window))
            .filter("_rn = 1")
            .drop("_rn")
        )

        return joined_df

    def _entities(self) -> tuple[DataFrame, dict]:
        """Checkpoint one policy snapshot at a time and expose session-local keys.

        Returns:
            Materialised policy attributes and monthly reconciliation totals.
        """
        table = self.cfg.work("entity_policy")
        for index, day in enumerate(self.cfg.dates):
            snapshot = self._snapshot(day).withColumn(
                "effective_dttm",
                to_timestamp(
                    F.concat(col("effective_date"), lit("T23:59:00.000+00:00"))
                ),
            )
            if index == 0:
                _write_delta(snapshot, table, self.c["allow_output_overwrite"])
            else:
                snapshot.write.format("delta").mode("append").saveAsTable(table)
            self.logger.info(f"Policy snapshot complete | {day}")
        entity = self.spark.table(table)
        totals = _audit(entity, self.cfg.dates, False)
        entity.select("policy_id", "effective_dttm").createOrReplaceTempView(self.view)
        return entity, totals

    def _rollup_queries(self) -> dict[str, str]:
        """Return seven policy-level queries aligned to the session's monthly keys."""
        ml_catalog, ml_schema, lakehouse_catalog = (
            self.c[k] for k in ("ml_catalog", "ml_schema", "lakehouse_catalog")
        )
        return {
            "lhc": f"""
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

            inner join  {self.view} b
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
            from {self.view} as a --only left to spine
                left join  final_lhc as  b
            on  a.policy_id = b.policy_id
            and to_date(a.effective_dttm) = to_date(b.effective_dttm)
            """,
            "age": f"""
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
              INNER JOIN {self.view} b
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
            FROM {self.view} a
            LEFT JOIN aggregated b
              ON a.policy_id = b.policy_id
              AND TO_DATE(a.effective_dttm) = TO_DATE(b.effective_dttm)
            """,
            "sales_channel": f"""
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
              INNER JOIN {self.view} b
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
            FROM {self.view} a
            LEFT JOIN aggregated b
              ON a.policy_id = b.policy_id
             AND TO_DATE(a.effective_dttm) = TO_DATE(b.effective_dttm)
            """,
            "hugo_interactions": f"""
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

              INNER JOIN {self.view} b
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
            FROM {self.view} a

            LEFT JOIN final_rank b
              ON a.policy_id = b.policy_id
              AND TO_DATE(a.effective_dttm) = TO_DATE(b.effective_dttm)
            """,
            "seifa": f"""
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
              inner join {self.view} b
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
            from {self.view} a
              left join final_rank b
                on a.policy_id = b.policy_id
                and TO_DATE(a.effective_dttm) = TO_DATE(b.effective_dttm)
            """,
            "complaints": f"""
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
            inner join  {self.view}  b -- table from model grain prod_hist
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
            from {self.view} a --JOIN BACK TO SPINE
              left join final_rank b
            on a.policy_id = b.policy_id
            and TO_DATE(a.effective_dttm) = TO_DATE(b.effective_dttm)
            """,
            "bupa_liferewards": f"""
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

                -- BASIC BLR FEATURES

                t1.person_first_login_date AS first_login_date,

                COALESCE(t1.person_blr_lifetime_tenure_days, 0) AS blr_lifetime_tenure_days,
                COALESCE(t1.person_blr_opt_out_flag, 0) AS blr_opt_out_flag,
                COALESCE(t1.person_blr_days_to_first_purchase, 0) AS blr_days_to_first_purchase,
                COALESCE(t1.person_blr_days_since_latest_use, 0) AS blr_days_since_latest_use,

                -- 1 MONTH

                COALESCE(t1.person_order_count_1m, 0)      AS order_count_1m,
                COALESCE(t1.person_order_qty_1m, 0)        AS order_qty_1m,
                COALESCE(t1.person_order_face_value_1m, 0) AS order_face_value_1m,
                COALESCE(t1.person_order_total_paid_1m, 0) AS order_total_paid_1m,

                -- 3 MONTH

                COALESCE(t1.person_order_count_3m, 0)      AS order_count_3m,
                COALESCE(t1.person_order_qty_3m, 0)        AS order_qty_3m,
                COALESCE(t1.person_order_face_value_3m, 0) AS order_face_value_3m,
                COALESCE(t1.person_order_total_paid_3m, 0) AS order_total_paid_3m,

                -- 6 MONTH

                COALESCE(t1.person_order_count_6m, 0)      AS order_count_6m,
                COALESCE(t1.person_order_qty_6m, 0)        AS order_qty_6m,
                COALESCE(t1.person_order_face_value_6m, 0) AS order_face_value_6m,
                COALESCE(t1.person_order_total_paid_6m, 0) AS order_total_paid_6m,

                -- 12 MONTH

                COALESCE(t1.person_order_count_12m, 0)      AS order_count_12m,
                COALESCE(t1.person_order_qty_12m, 0)        AS order_qty_12m,
                COALESCE(t1.person_order_face_value_12m, 0) AS order_face_value_12m,
                COALESCE(t1.person_order_total_paid_12m, 0) AS order_total_paid_12m,

                -- 24 MONTH

                COALESCE(t1.person_order_count_24m, 0)      AS order_count_24m,
                COALESCE(t1.person_order_qty_24m, 0)        AS order_qty_24m,
                COALESCE(t1.person_order_face_value_24m, 0) AS order_face_value_24m,
                COALESCE(t1.person_order_total_paid_24m, 0) AS order_total_paid_24m,

                -- LIFETIME

                COALESCE(t1.person_order_count_lifetime, 0)      AS order_count_lifetime,
                COALESCE(t1.person_order_qty_lifetime, 0)        AS order_qty_lifetime,
                COALESCE(t1.person_order_face_value_lifetime, 0) AS order_face_value_lifetime,
                COALESCE(t1.person_order_total_paid_lifetime, 0) AS order_total_paid_lifetime,

                -- LIFETIME PER MONTH

                COALESCE(t1.person_order_count_lifetime_per_month, 0)      AS order_count_lifetime_per_month,
                COALESCE(t1.person_order_qty_lifetime_per_month, 0)        AS order_qty_lifetime_per_month,
                COALESCE(t1.person_order_face_value_lifetime_per_month, 0) AS order_face_value_lifetime_per_month,
                COALESCE(t1.person_order_total_paid_lifetime_per_month, 0) AS order_total_paid_lifetime_per_month,

                -- RECENT ORDER
                -- Keep dates/text NULL.
                -- Numeric attributes can be zero-filled.

                t1.person_recent_event_date                   AS recent_event_date,
                t1.person_recent_order_item                   AS recent_order_item,
                COALESCE(t1.person_recent_quantity, 0)        AS recent_quantity,
                COALESCE(t1.person_recent_total_face_value, 0) AS recent_total_face_value,
                COALESCE(t1.person_recent_total_paid, 0)       AS recent_total_paid,

                -- TOP 1 - 24 MONTH

                t1.person_top1_24m_last_order_date                   AS top1_24m_last_order_date,
                t1.person_top1_24m_order_item                        AS top1_24m_order_item,
                COALESCE(t1.person_top1_24m_quantity, 0)             AS top1_24m_quantity,
                COALESCE(t1.person_top1_24m_total_face_value, 0)     AS top1_24m_total_face_value,
                COALESCE(t1.person_top1_24m_total_paid, 0)           AS top1_24m_total_paid,

                -- TOP 2 - 24 MONTH

                t1.person_top2_24m_last_order_date                   AS top2_24m_last_order_date,
                t1.person_top2_24m_order_item                        AS top2_24m_order_item,
                COALESCE(t1.person_top2_24m_quantity, 0)             AS top2_24m_quantity,
                COALESCE(t1.person_top2_24m_total_face_value, 0)     AS top2_24m_total_face_value,
                COALESCE(t1.person_top2_24m_total_paid, 0)           AS top2_24m_total_paid,

                -- TOP 3 - 24 MONTH

                t1.person_top3_24m_last_order_date                   AS top3_24m_last_order_date,
                t1.person_top3_24m_order_item                        AS top3_24m_order_item,
                COALESCE(t1.person_top3_24m_quantity, 0)             AS top3_24m_quantity,
                COALESCE(t1.person_top3_24m_total_face_value, 0)     AS top3_24m_total_face_value,
                COALESCE(t1.person_top3_24m_total_paid, 0)           AS top3_24m_total_paid,

                -- TOP 1 - LIFETIME

                t1.person_top1_lifetime_last_order_date                   AS top1_lifetime_last_order_date,
                t1.person_top1_lifetime_order_item                        AS top1_lifetime_order_item,
                COALESCE(t1.person_top1_lifetime_quantity, 0)             AS top1_lifetime_quantity,
                COALESCE(t1.person_top1_lifetime_total_face_value, 0)     AS top1_lifetime_total_face_value,
                COALESCE(t1.person_top1_lifetime_total_paid, 0)           AS top1_lifetime_total_paid,

                -- TOP 2 - LIFETIME

                t1.person_top2_lifetime_last_order_date                   AS top2_lifetime_last_order_date,
                t1.person_top2_lifetime_order_item                        AS top2_lifetime_order_item,
                COALESCE(t1.person_top2_lifetime_quantity, 0)             AS top2_lifetime_quantity,
                COALESCE(t1.person_top2_lifetime_total_face_value, 0)     AS top2_lifetime_total_face_value,
                COALESCE(t1.person_top2_lifetime_total_paid, 0)           AS top2_lifetime_total_paid,

                -- TOP 3 - LIFETIME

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

                -- 1 MONTH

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

                -- 3 MONTH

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

                -- 6 MONTH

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

                -- 12 MONTH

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

                -- 24 MONTH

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

                -- LIFETIME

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

                -- LIFETIME PER MONTH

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

            -- TOP 1 - 24 MONTH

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

            -- TOP 2 - 24 MONTH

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

            -- TOP 3 - 24 MONTH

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

            -- TOP 1 - LIFETIME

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

            -- TOP 2 - LIFETIME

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

            -- TOP 3 - LIFETIME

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

                -- RECENT ORDER

                r.blr_recent_event_date,
                r.blr_recent_order_item,
                r.blr_recent_quantity,
                r.blr_recent_total_face_value,
                r.blr_recent_total_paid,

                -- TOP 1 - 24 MONTH

                t1_24.top1_24m_last_order_date,
                t1_24.top1_24m_order_item,
                t1_24.top1_24m_quantity,
                t1_24.top1_24m_total_face_value,
                t1_24.top1_24m_total_paid,

                -- TOP 2 - 24 MONTH

                t2_24.top2_24m_last_order_date,
                t2_24.top2_24m_order_item,
                t2_24.top2_24m_quantity,
                t2_24.top2_24m_total_face_value,
                t2_24.top2_24m_total_paid,

                -- TOP 3 - 24 MONTH

                t3_24.top3_24m_last_order_date,
                t3_24.top3_24m_order_item,
                t3_24.top3_24m_quantity,
                t3_24.top3_24m_total_face_value,
                t3_24.top3_24m_total_paid,

                -- TOP 1 - LIFETIME

                t1_lt.top1_lifetime_last_order_date,
                t1_lt.top1_lifetime_order_item,
                t1_lt.top1_lifetime_quantity,
                t1_lt.top1_lifetime_total_face_value,
                t1_lt.top1_lifetime_total_paid,

                -- TOP 2 - LIFETIME

                t2_lt.top2_lifetime_last_order_date,
                t2_lt.top2_lifetime_order_item,
                t2_lt.top2_lifetime_quantity,
                t2_lt.top2_lifetime_total_face_value,
                t2_lt.top2_lifetime_total_paid,

                -- TOP 3 - LIFETIME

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
            from {self.view} a left join final b
            on a.policy_id = b.policy_id
            and TO_DATE(a.effective_dttm) = TO_DATE(b.effective_dttm)
            """,
        }

    def _rollup_tables(self) -> None:
        """Build time-series lookup tables and register their composite UC keys."""
        ddl = (
            "CREATE OR REPLACE TABLE"
            if self.c["allow_output_overwrite"]
            else "CREATE TABLE"
        )
        for kind, query in self._rollup_queries().items():
            table = self.rollups[kind]
            self.logger.info(f"Preparing policy rollup | {table}")
            self.spark.sql(f"{ddl} {table} USING DELTA AS {query}")
            key = table.split(".")[-1] + "_pk"
            if self.c["allow_output_overwrite"]:
                self.spark.sql(f"ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {key}")
            for field in ("policy_id", "effective_dttm"):
                self.spark.sql(f"ALTER TABLE {table} ALTER COLUMN {field} SET NOT NULL")
            self.spark.sql(
                f"ALTER TABLE {table} ADD CONSTRAINT {key} PRIMARY KEY (policy_id,effective_dttm TIMESERIES) NOT ENFORCED"
            )

    def _lookup_specs(self) -> list[dict]:
        """Return the V2 feature projections in their original point-in-time order."""

        ml_catalog, ml_schema, lakehouse_catalog, fs_schema = (
            self.c[k]
            for k in ("ml_catalog", "ml_schema", "lakehouse_catalog", "fs_schema")
        )
        feature_lookups_policy = [
            dict(
                table_name=f"{ml_catalog}.{ml_schema}.RFC_policy_membershiporgprofile",
                feature_names=[
                    "policy_org_type",
                    "policy_org_sub_type",
                    "policy_org_from_date",
                    "policy_org_to_date",
                    "policy_org_is_active",
                    "policy_org_is_pending",
                    "policy_org_days_til_end",
                    "policy_org_retention_offer",
                    "policy_org_comparator",
                    "policy_org_discount_per",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_inboundcalls",
                feature_names=[
                    "policy_latest_call_date",
                    "policy_latest_call_last_leg",
                    "policy_latest_call_talk_duration",
                    "policy_latest_call_hold_duration",
                    "policy_latest_call_nps_answered_ind",
                    "policy_latest_call_nps_promoter_ind",
                    "policy_latest_call_nps_detractor_ind",
                    "policy_latest_call_speed_of_answer",
                    "policy_latest_call_app_tag",
                    "policy_latest_call_total_legs",
                    "policy_latest_customer_sentiment",
                    "policy_latest_agent_sentiment",
                    "policy_total_calls_1m",
                    "policy_total_calls_3m",
                    "policy_total_calls_6m",
                    "policy_total_calls_12m",
                    "policy_total_legs_1m",
                    "policy_total_legs_3m",
                    "policy_total_legs_6m",
                    "policy_total_legs_12m",
                    "policy_total_speed_of_answer_per_call_1m",
                    "policy_total_speed_of_answer_per_call_3m",
                    "policy_total_speed_of_answer_per_call_6m",
                    "policy_total_speed_of_answer_per_call_12m",
                    "policy_total_talk_time_per_call_1m",
                    "policy_total_talk_time_per_call_3m",
                    "policy_total_talk_time_per_call_6m",
                    "policy_total_talk_time_per_call_12m",
                    "policy_total_hold_time_per_call_1m",
                    "policy_total_hold_time_per_call_3m",
                    "policy_total_hold_time_per_call_6m",
                    "policy_total_hold_time_per_call_12m",
                    "policy_max_total_legs_in_a_call_1m",
                    "policy_max_total_legs_in_a_call_3m",
                    "policy_max_total_legs_in_a_call_6m",
                    "policy_max_total_legs_in_a_call_12m",
                    "policy_call_leg_count_sales_1m",
                    "policy_call_leg_count_sales_3m",
                    "policy_call_leg_count_sales_6m",
                    "policy_call_leg_count_sales_12m",
                    "policy_call_leg_count_retention_1m",
                    "policy_call_leg_count_retention_3m",
                    "policy_call_leg_count_retention_6m",
                    "policy_call_leg_count_retention_12m",
                    "policy_call_leg_count_cover_review_1m",
                    "policy_call_leg_count_cover_review_3m",
                    "policy_call_leg_count_cover_review_6m",
                    "policy_call_leg_count_cover_review_12m",
                    "policy_call_leg_count_customer_service_1m",
                    "policy_call_leg_count_customer_service_3m",
                    "policy_call_leg_count_customer_service_6m",
                    "policy_call_leg_count_customer_service_12m",
                    "policy_call_leg_count_other_1m",
                    "policy_call_leg_count_other_3m",
                    "policy_call_leg_count_other_6m",
                    "policy_call_leg_count_other_12m",
                    "policy_call_leg_talk_time_sales_1m",
                    "policy_call_leg_talk_time_sales_3m",
                    "policy_call_leg_talk_time_sales_6m",
                    "policy_call_leg_talk_time_sales_12m",
                    "policy_call_leg_talk_time_retention_1m",
                    "policy_call_leg_talk_time_retention_3m",
                    "policy_call_leg_talk_time_retention_6m",
                    "policy_call_leg_talk_time_retention_12m",
                    "policy_call_leg_talk_time_cover_review_1m",
                    "policy_call_leg_talk_time_cover_review_3m",
                    "policy_call_leg_talk_time_cover_review_6m",
                    "policy_call_leg_talk_time_cover_review_12m",
                    "policy_call_leg_talk_time_customer_service_1m",
                    "policy_call_leg_talk_time_customer_service_3m",
                    "policy_call_leg_talk_time_customer_service_6m",
                    "policy_call_leg_talk_time_customer_service_12m",
                    "policy_call_leg_talk_time_other_1m",
                    "policy_call_leg_talk_time_other_3m",
                    "policy_call_leg_talk_time_other_6m",
                    "policy_call_leg_talk_time_other_12m",
                    "policy_call_leg_hold_time_sales_1m",
                    "policy_call_leg_hold_time_sales_3m",
                    "policy_call_leg_hold_time_sales_6m",
                    "policy_call_leg_hold_time_sales_12m",
                    "policy_call_leg_hold_time_retention_1m",
                    "policy_call_leg_hold_time_retention_3m",
                    "policy_call_leg_hold_time_retention_6m",
                    "policy_call_leg_hold_time_retention_12m",
                    "policy_call_leg_hold_time_cover_review_1m",
                    "policy_call_leg_hold_time_cover_review_3m",
                    "policy_call_leg_hold_time_cover_review_6m",
                    "policy_call_leg_hold_time_cover_review_12m",
                    "policy_call_leg_hold_time_customer_service_1m",
                    "policy_call_leg_hold_time_customer_service_3m",
                    "policy_call_leg_hold_time_customer_service_6m",
                    "policy_call_leg_hold_time_customer_service_12m",
                    "policy_call_leg_hold_time_other_1m",
                    "policy_call_leg_hold_time_other_3m",
                    "policy_call_leg_hold_time_other_6m",
                    "policy_call_leg_hold_time_other_12m",
                    "policy_max_customer_sentiment_1m",
                    "policy_max_customer_sentiment_3m",
                    "policy_max_customer_sentiment_6m",
                    "policy_max_customer_sentiment_12m",
                    "policy_min_customer_sentiment_1m",
                    "policy_min_customer_sentiment_3m",
                    "policy_min_customer_sentiment_6m",
                    "policy_min_customer_sentiment_12m",
                    "policy_avg_customer_sentiment_1m",
                    "policy_avg_customer_sentiment_3m",
                    "policy_avg_customer_sentiment_6m",
                    "policy_avg_customer_sentiment_12m",
                    "policy_max_agent_sentiment_1m",
                    "policy_max_agent_sentiment_3m",
                    "policy_max_agent_sentiment_6m",
                    "policy_max_agent_sentiment_12m",
                    "policy_min_agent_sentiment_1m",
                    "policy_min_agent_sentiment_3m",
                    "policy_min_agent_sentiment_6m",
                    "policy_min_agent_sentiment_12m",
                    "policy_avg_agent_sentiment_1m",
                    "policy_avg_agent_sentiment_3m",
                    "policy_avg_agent_sentiment_6m",
                    "policy_avg_agent_sentiment_12m",
                    "policy_calls_gt_2_legs_1m",
                    "policy_calls_gt_2_legs_3m",
                    "policy_calls_gt_2_legs_6m",
                    "policy_calls_gt_2_legs_12m",
                    "policy_total_abandoned_calls",
                    "policy_abandoned_calls_1m",
                    "policy_abandoned_calls_3m",
                    "policy_abandoned_calls_6m",
                    "policy_abandoned_calls_12m",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=f"{ml_catalog}.{ml_schema}.RFC_policy_countadultsdependents",
                feature_names=[
                    "policy_count_of_adults",
                    "policy_count_of_dependents",
                    "policy_count_of_dependents_over_18",
                    "policy_count_of_persons_covered",
                    "policy_count_of_dependents_0_to_5",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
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
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_hicoverattributes",
                feature_names=[
                    "policy_package_code",
                    "policy_package_name",
                    "policy_ancillary_product_id",
                    "policy_national_pharmacy_product_id",
                    "policy_fund_number",
                    "policy_overseas_type",
                    "policy_hosp_prod_desc",
                    "policy_is_hosp_prod_rank",
                    "policy_is_hosp_prod_tier",
                    "policy_is_hosp_prod_market_seg",
                    "policy_is_hosp_prod_excess_amt",
                    "policy_is_hosp_prod_copay",
                    "policy_is_hosp_prod_corp",
                    "policy_is_hosp_prod_off_sale",
                    "policy_is_hosp_prod_gap_bonus",
                    "policy_is_ancl_prod_desc",
                    "policy_is_ancl_prod_rank",
                    "policy_is_ancl_prod_tier",
                    "policy_is_ancl_prod_market_seg",
                    "policy_is_ancl_prod_corp",
                    "policy_is_ancl_prod_off_sale",
                    "policy_is_ancl_prod_srv_sel",
                    "policy_is_ancl_prod_gap_free",
                    "policy_is_mbr_type_cvr_type",
                    "policy_blua_oda_claim_limit_cy",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_hicoverpremium",
                feature_names=[
                    "policy_premium_paid_py_q4",
                    "policy_premium_paid_cy_q1",
                    "policy_premium_paid_cy_q2",
                    "policy_premium_paid_cy_q3",
                    "policy_premium_paid_cy",
                    "policy_premium_paid_py",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_lifestagesegment",
                feature_names=[
                    "policy_lifestage_segment",
                    "policy_lifestage_sub_segment",
                    "policy_lifestage_segment_group",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_med_claims",
                feature_names=[
                    "policy_total_prev_med_episodes_12_month",
                    "policy_total_prev_med_episodes_24_month",
                    "policy_total_prev_med_episodes_36_month",
                    "policy_total_prev_med_episodes_60_month",
                    "policy_total_prev_med_benefit_12_month",
                    "policy_total_prev_med_benefit_24_month",
                    "policy_total_prev_med_benefit_36_month",
                    "policy_total_prev_med_benefit_60_month",
                    "policy_max_prev_med_benefit_12_month",
                    "policy_max_prev_med_benefit_24_month",
                    "policy_max_prev_med_benefit_36_month",
                    "policy_max_prev_med_benefit_60_month",
                    "policy_min_prev_med_benefit_12_month",
                    "policy_min_prev_med_benefit_24_month",
                    "policy_min_prev_med_benefit_36_month",
                    "policy_min_prev_med_benefit_60_month",
                    "policy_avg_prev_med_benefit_12_month",
                    "policy_avg_prev_med_benefit_24_month",
                    "policy_avg_prev_med_benefit_36_month",
                    "policy_avg_prev_med_benefit_60_month",
                    "policy_total_prev_med_service_12_month",
                    "policy_total_prev_med_service_24_month",
                    "policy_total_prev_med_service_36_month",
                    "policy_total_prev_med_service_60_month",
                    "policy_max_prev_med_service_12_month",
                    "policy_max_prev_med_service_24_month",
                    "policy_max_prev_med_service_36_month",
                    "policy_max_prev_med_service_60_month",
                    "policy_min_prev_med_service_12_month",
                    "policy_min_prev_med_service_24_month",
                    "policy_min_prev_med_service_36_month",
                    "policy_min_prev_med_service_60_month",
                    "policy_avg_prev_med_service_12_month",
                    "policy_avg_prev_med_service_24_month",
                    "policy_avg_prev_med_service_36_month",
                    "policy_avg_prev_med_service_60_month",
                    "policy_total_prev_med_outofpocket_12_month",
                    "policy_total_prev_med_outofpocket_24_month",
                    "policy_total_prev_med_outofpocket_36_month",
                    "policy_total_prev_med_outofpocket_60_month",
                    "policy_max_prev_med_outofpocket_12_month",
                    "policy_max_prev_med_outofpocket_24_month",
                    "policy_max_prev_med_outofpocket_36_month",
                    "policy_max_prev_med_outofpocket_60_month",
                    "policy_min_prev_med_outofpocket_12_month",
                    "policy_min_prev_med_outofpocket_24_month",
                    "policy_min_prev_med_outofpocket_36_month",
                    "policy_min_prev_med_outofpocket_60_month",
                    "policy_avg_prev_med_outofpocket_12_month",
                    "policy_avg_prev_med_outofpocket_24_month",
                    "policy_avg_prev_med_outofpocket_36_month",
                    "policy_avg_prev_med_outofpocket_60_month",
                    "policy_med_benefit_trend_12_month_vs_24_month",
                    "policy_med_outofpocket_trend_12_month_vs_24_month",
                    "policy_med_episodes_trend_12_month_vs_24_month",
                    "policy_med_avg_benefit_per_episode_6_month",
                    "policy_med_avg_benefit_per_episode_12_month",
                    "policy_med_avg_benefit_per_episode_24_month",
                    "policy_med_avg_benefit_per_episode_36_month",
                    "policy_med_avg_services_per_episode_6_month",
                    "policy_med_avg_services_per_episode_12_month",
                    "policy_med_avg_services_per_episode_24_month",
                    "policy_med_avg_services_per_episode_36_month",
                    "policy_med_avg_outofpocket_per_episode_6_month",
                    "policy_med_avg_outofpocket_per_episode_12_month",
                    "policy_med_avg_outofpocket_per_episode_24_month",
                    "policy_med_avg_outofpocket_per_episode_36_month",
                    "policy_med_outofpocket_to_spend_ratio_6_month",
                    "policy_med_outofpocket_to_spend_ratio_12_month",
                    "policy_med_outofpocket_to_spend_ratio_24_month",
                    "policy_med_outofpocket_to_spend_ratio_36_month",
                    "policy_med_outofpocket_to_benefit_ratio_6_month",
                    "policy_med_outofpocket_to_benefit_ratio_12_month",
                    "policy_med_outofpocket_to_benefit_ratio_24_month",
                    "policy_med_outofpocket_to_benefit_ratio_36_month",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_memberfinancialstatus",
                feature_names=["policy_member_financial_status"],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_paymentdetails",
                feature_names=[
                    "policy_date_paid_to",
                    "policy_last_payment_date",
                    "policy_payment_arrangement",
                    "policy_is_future_dd_payment",
                    "policy_is_scheduled_payment",
                    "policy_is_ddd_in_past_3_months",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_payments",
                feature_names=[
                    "policy_latest_payment_method",
                    "policy_no_of_direct_debit_dishonours_1m_recoverable",
                    "policy_no_of_direct_debit_dishonours_3m_recoverable",
                    "policy_no_of_direct_debit_dishonours_6m_recoverable",
                    "policy_no_of_direct_debit_dishonours_12m_recoverable",
                    "policy_no_of_direct_debit_dishonours_1m_unrecoverable",
                    "policy_no_of_direct_debit_dishonours_3m_unrecoverable",
                    "policy_no_of_direct_debit_dishonours_6m_unrecoverable",
                    "policy_no_of_direct_debit_dishonours_12m_unrecoverable",
                    "policy_latest_dishonour_date",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_ancclaims",
                feature_names=[
                    "policy_num_prev_anc_claims_12_month",
                    "policy_total_prev_anc_benefit_3_month",
                    "policy_total_prev_anc_benefit_6_month",
                    "policy_total_prev_anc_benefit_12_month",
                    "policy_total_prev_anc_benefit_24_month",
                    "policy_max_prev_anc_benefit_3_month",
                    "policy_max_prev_anc_benefit_6_month",
                    "policy_max_prev_anc_benefit_12_month",
                    "policy_max_prev_anc_benefit_24_month",
                    "policy_min_prev_anc_benefit_3_month",
                    "policy_min_prev_anc_benefit_6_month",
                    "policy_min_prev_anc_benefit_12_month",
                    "policy_min_prev_anc_benefit_24_month",
                    "policy_avg_prev_anc_benefit_3_month",
                    "policy_avg_prev_anc_benefit_6_month",
                    "policy_avg_prev_anc_benefit_12_month",
                    "policy_avg_prev_anc_benefit_24_month",
                    "policy_total_prev_anc_service_3_month",
                    "policy_total_prev_anc_service_6_month",
                    "policy_total_prev_anc_service_12_month",
                    "policy_total_prev_anc_service_24_month",
                    "policy_max_prev_anc_service_3_month",
                    "policy_max_prev_anc_service_6_month",
                    "policy_max_prev_anc_service_12_month",
                    "policy_max_prev_anc_service_24_month",
                    "policy_min_prev_anc_service_3_month",
                    "policy_min_prev_anc_service_6_month",
                    "policy_min_prev_anc_service_12_month",
                    "policy_min_prev_anc_service_24_month",
                    "policy_avg_prev_anc_service_3_month",
                    "policy_avg_prev_anc_service_6_month",
                    "policy_avg_prev_anc_service_12_month",
                    "policy_avg_prev_anc_service_24_month",
                    "policy_total_prev_anc_outofpocket_3_month",
                    "policy_total_prev_anc_outofpocket_6_month",
                    "policy_total_prev_anc_outofpocket_12_month",
                    "policy_total_prev_anc_outofpocket_24_month",
                    "policy_max_prev_anc_outofpocket_3_month",
                    "policy_max_prev_anc_outofpocket_6_month",
                    "policy_max_prev_anc_outofpocket_12_month",
                    "policy_max_prev_anc_outofpocket_24_month",
                    "policy_min_prev_anc_outofpocket_3_month",
                    "policy_min_prev_anc_outofpocket_6_month",
                    "policy_min_prev_anc_outofpocket_12_month",
                    "policy_min_prev_anc_outofpocket_24_month",
                    "policy_avg_prev_anc_outofpocket_3_month",
                    "policy_avg_prev_anc_outofpocket_6_month",
                    "policy_avg_prev_anc_outofpocket_12_month",
                    "policy_avg_prev_anc_outofpocket_24_month",
                    "policy_anc_benefit_trend_6_month_vs_12_month",
                    "policy_anc_outofpocket_trend_6_month_vs_12_month",
                    "policy_anc_avg_benefit_per_claim_3_month",
                    "policy_anc_avg_benefit_per_claim_6_month",
                    "policy_anc_avg_benefit_per_claim_12_month",
                    "policy_anc_avg_benefit_per_claim_24_month",
                    "policy_anc_avg_services_per_claim_3_month",
                    "policy_anc_avg_services_per_claim_6_month",
                    "policy_anc_avg_services_per_claim_12_month",
                    "policy_anc_avg_services_per_claim_24_month",
                    "policy_anc_avg_outofpocket_per_claim_3_month",
                    "policy_anc_avg_outofpocket_per_claim_6_month",
                    "policy_anc_avg_outofpocket_per_claim_12_month",
                    "policy_anc_avg_outofpocket_per_claim_24_month",
                    "policy_anc_outofpocket_to_spend_ratio_3_month",
                    "policy_anc_outofpocket_to_spend_ratio_6_month",
                    "policy_anc_outofpocket_to_spend_ratio_12_month",
                    "policy_anc_outofpocket_to_spend_ratio_24_month",
                    "policy_anc_outofpocket_to_benefit_ratio_3_month",
                    "policy_anc_outofpocket_to_benefit_ratio_6_month",
                    "policy_anc_outofpocket_to_benefit_ratio_12_month",
                    "policy_anc_outofpocket_to_benefit_ratio_24_month",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=f"{ml_catalog}.{ml_schema}.rfc_policy_hos_claims",
                feature_names=[
                    "policy_num_prev_hos_claims_12_month",
                    "policy_num_prev_hos_claims_24_month",
                    "policy_num_prev_hos_claims_36_month",
                    "policy_num_prev_hos_claims_60_month",
                    "policy_total_prev_hos_benefit_12_month",
                    "policy_total_prev_hos_benefit_24_month",
                    "policy_total_prev_hos_benefit_36_month",
                    "policy_total_prev_hos_benefit_60_month",
                    "policy_max_prev_hos_benefit_12_month",
                    "policy_max_prev_hos_benefit_24_month",
                    "policy_max_prev_hos_benefit_36_month",
                    "policy_max_prev_hos_benefit_60_month",
                    "policy_min_prev_hos_benefit_12_month",
                    "policy_min_prev_hos_benefit_24_month",
                    "policy_min_prev_hos_benefit_36_month",
                    "policy_min_prev_hos_benefit_60_month",
                    "policy_avg_prev_hos_benefit_12_month",
                    "policy_avg_prev_hos_benefit_24_month",
                    "policy_avg_prev_hos_benefit_36_month",
                    "policy_avg_prev_hos_benefit_60_month",
                    "policy_total_prev_hos_days_12_month",
                    "policy_total_prev_hos_days_24_month",
                    "policy_total_prev_hos_days_36_month",
                    "policy_total_prev_hos_days_60_month",
                    "policy_max_prev_hos_days_12_month",
                    "policy_max_prev_hos_days_24_month",
                    "policy_max_prev_hos_days_36_month",
                    "policy_max_prev_hos_days_60_month",
                    "policy_min_prev_hos_days_12_month",
                    "policy_min_prev_hos_days_24_month",
                    "policy_min_prev_hos_days_36_month",
                    "policy_min_prev_hos_days_60_month",
                    "policy_avg_prev_hos_days_12_month",
                    "policy_avg_prev_hos_days_24_month",
                    "policy_avg_prev_hos_days_36_month",
                    "policy_avg_prev_hos_days_60_month",
                    "policy_total_prev_hos_outofpocket_12_month",
                    "policy_total_prev_hos_outofpocket_24_month",
                    "policy_total_prev_hos_outofpocket_36_month",
                    "policy_total_prev_hos_outofpocket_60_month",
                    "policy_max_prev_hos_outofpocket_12_month",
                    "policy_max_prev_hos_outofpocket_24_month",
                    "policy_max_prev_hos_outofpocket_36_month",
                    "policy_max_prev_hos_outofpocket_60_month",
                    "policy_min_prev_hos_outofpocket_12_month",
                    "policy_min_prev_hos_outofpocket_24_month",
                    "policy_min_prev_hos_outofpocket_36_month",
                    "policy_min_prev_hos_outofpocket_60_month",
                    "policy_avg_prev_hos_outofpocket_12_month",
                    "policy_avg_prev_hos_outofpocket_24_month",
                    "policy_avg_prev_hos_outofpocket_36_month",
                    "policy_avg_prev_hos_outofpocket_60_month",
                    "policy_hos_benefit_trend_12_month_vs_24_month",
                    "policy_hos_outofpocket_trend_12_month_vs_24_month",
                    "policy_hos_days_trend_12_month_vs_24_month",
                    "policy_hos_avg_benefit_per_claim_6_month",
                    "policy_hos_avg_benefit_per_claim_12_month",
                    "policy_hos_avg_benefit_per_claim_24_month",
                    "policy_hos_avg_benefit_per_claim_36_month",
                    "policy_hos_avg_days_per_claim_6_month",
                    "policy_hos_avg_days_per_claim_12_month",
                    "policy_hos_avg_days_per_claim_24_month",
                    "policy_hos_avg_days_per_claim_36_month",
                    "policy_hos_avg_outofpocket_per_claim_6_month",
                    "policy_hos_avg_outofpocket_per_claim_12_month",
                    "policy_hos_avg_outofpocket_per_claim_24_month",
                    "policy_hos_avg_outofpocket_per_claim_36_month",
                    "policy_hos_outofpocket_to_spend_ratio_6_month",
                    "policy_hos_outofpocket_to_spend_ratio_12_month",
                    "policy_hos_outofpocket_to_spend_ratio_24_month",
                    "policy_hos_outofpocket_to_spend_ratio_36_month",
                    "policy_hos_outofpocket_to_benefit_ratio_6_month",
                    "policy_hos_outofpocket_to_benefit_ratio_12_month",
                    "policy_hos_outofpocket_to_benefit_ratio_24_month",
                    "policy_hos_outofpocket_to_benefit_ratio_36_month",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=self.rollups["lhc"],
                feature_names=[
                    "lhc_persons_cnt",
                    "min_lhc_person_age",
                    "max_lhc_person_age",
                    "avg_lhc_person_age",
                    "min_lhc_person",
                    "max_lhc_person",
                    "avg_lhc_person",
                    "min_policy_person_lhc_person_expiry_date",
                    "max_policy_person_lhc_person_expiry_date",
                    "policy_person_lhc_membership_expiry_date",
                    "days_to_min_lhc_person_expiry_date",
                    "days_to_max_lhc_person_expiry_date",
                    "days_to_lhc_membership_expiry_date",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=self.rollups["age"],
                feature_names=[
                    "contributor_age",
                    "min_age",
                    "max_age",
                    "without_contributor_adult_age_max",
                    "without_contributor_adult_age_min",
                    "avg_age",
                    "adult_age_min",
                    "adult_age_max",
                    "female_child_age_max",
                    "female_adult_age_max",
                    "female_adult_age_min",
                    "female_child_age_min",
                    "male_child_age_max",
                    "male_adult_age_max",
                    "male_adult_age_min",
                    "male_child_age_min",
                    "child_age_min",
                    "child_age_max",
                    "female_adult_cnt",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=self.rollups["sales_channel"],
                feature_names=["sales_channel_name", "sales_channel_code"],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=self.rollups["hugo_interactions"],
                feature_names=[
                    "call_customer_service_cnt_1_month",
                    "call_customer_service_cnt_3_month",
                    "call_customer_service_cnt_6_month",
                    "call_customer_service_cnt_9_month",
                    "call_customer_service_cnt_12_month",
                    "call_cover_review_cnt_1_month",
                    "call_cover_review_cnt_3_month",
                    "call_cover_review_cnt_6_month",
                    "call_cover_review_cnt_9_month",
                    "call_cover_review_cnt_12_month",
                    "call_retention_cnt_1_month",
                    "call_retention_cnt_3_month",
                    "call_retention_cnt_6_month",
                    "call_retention_cnt_9_month",
                    "call_retention_cnt_12_month",
                    "call_sales_cnt_1_month",
                    "call_sales_cnt_3_month",
                    "call_sales_cnt_6_month",
                    "call_sales_cnt_9_month",
                    "call_sales_cnt_12_month",
                    "call_other_cnt_1_month",
                    "call_other_cnt_3_month",
                    "call_other_cnt_6_month",
                    "call_other_cnt_9_month",
                    "call_other_cnt_12_month",
                    "messaging_cnt_1_month",
                    "messaging_cnt_3_month",
                    "messaging_cnt_6_month",
                    "messaging_cnt_9_month",
                    "messaging_cnt_12_month",
                    "email_cnt_1_month",
                    "email_cnt_3_month",
                    "email_cnt_6_month",
                    "email_cnt_9_month",
                    "email_cnt_12_month",
                    "retail_visit_cnt_1_month",
                    "retail_visit_cnt_3_month",
                    "retail_visit_cnt_6_month",
                    "retail_visit_cnt_9_month",
                    "retail_visit_cnt_12_month",
                    "mybupa_login_cnt_1_month",
                    "mybupa_login_cnt_3_month",
                    "mybupa_login_cnt_6_month",
                    "mybupa_login_cnt_9_month",
                    "mybupa_login_cnt_12_month",
                    "web_cnt_1_month",
                    "web_cnt_3_month",
                    "web_cnt_6_month",
                    "web_cnt_9_month",
                    "web_cnt_12_month",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=self.rollups["seifa"],
                feature_names=[
                    "policy_person_membership_details_relationship",
                    "person_location_state",
                    "irsd_score_2021",
                    "irsd_decile_2021",
                    "irsad_score_2021",
                    "irsad_decile_2021",
                    "ier_score_2021",
                    "ier_decile_2021",
                    "ieo_score_2021",
                    "ieo_decile_2021",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=self.rollups["bupa_liferewards"],
                feature_names=[
                    "blr_first_login_date",
                    "blr_lifetime_tenure_days_min",
                    "blr_lifetime_tenure_days_max",
                    "blr_lifetime_tenure_days_avg",
                    "blr_lifetime_tenure_days_sum",
                    "blr_opt_out_flag_min",
                    "blr_opt_out_flag_max",
                    "blr_days_to_first_purchase_min",
                    "blr_days_to_first_purchase_max",
                    "blr_days_since_latest_use_min",
                    "blr_days_since_latest_use_max",
                    "order_count_1m_min",
                    "order_count_1m_max",
                    "order_count_1m_sum",
                    "order_qty_1m_min",
                    "order_qty_1m_max",
                    "order_qty_1m_sum",
                    "order_face_value_1m_min",
                    "order_face_value_1m_max",
                    "order_face_value_1m_sum",
                    "order_total_paid_1m_min",
                    "order_total_paid_1m_max",
                    "order_total_paid_1m_sum",
                    "order_count_3m_min",
                    "order_count_3m_max",
                    "order_count_3m_sum",
                    "order_qty_3m_min",
                    "order_qty_3m_max",
                    "order_qty_3m_sum",
                    "order_face_value_3m_min",
                    "order_face_value_3m_max",
                    "order_face_value_3m_sum",
                    "order_total_paid_3m_min",
                    "order_total_paid_3m_max",
                    "order_total_paid_3m_sum",
                    "order_count_6m_min",
                    "order_count_6m_max",
                    "order_count_6m_sum",
                    "order_qty_6m_min",
                    "order_qty_6m_max",
                    "order_qty_6m_sum",
                    "order_face_value_6m_min",
                    "order_face_value_6m_max",
                    "order_face_value_6m_sum",
                    "order_total_paid_6m_min",
                    "order_total_paid_6m_max",
                    "order_total_paid_6m_sum",
                    "order_count_12m_min",
                    "order_count_12m_max",
                    "order_count_12m_sum",
                    "order_qty_12m_min",
                    "order_qty_12m_max",
                    "order_qty_12m_sum",
                    "order_face_value_12m_min",
                    "order_face_value_12m_max",
                    "order_face_value_12m_sum",
                    "order_total_paid_12m_min",
                    "order_total_paid_12m_max",
                    "order_total_paid_12m_sum",
                    "order_count_24m_min",
                    "order_count_24m_max",
                    "order_count_24m_sum",
                    "order_qty_24m_min",
                    "order_qty_24m_max",
                    "order_qty_24m_sum",
                    "order_face_value_24m_min",
                    "order_face_value_24m_max",
                    "order_face_value_24m_sum",
                    "order_total_paid_24m_min",
                    "order_total_paid_24m_max",
                    "order_total_paid_24m_sum",
                    "order_count_lifetime_min",
                    "order_count_lifetime_max",
                    "order_count_lifetime_sum",
                    "order_qty_lifetime_min",
                    "order_qty_lifetime_max",
                    "order_qty_lifetime_sum",
                    "order_face_value_lifetime_min",
                    "order_face_value_lifetime_max",
                    "order_face_value_lifetime_sum",
                    "order_total_paid_lifetime_min",
                    "order_total_paid_lifetime_max",
                    "order_total_paid_lifetime_sum",
                    "order_count_lifetime_per_month_min",
                    "order_count_lifetime_per_month_max",
                    "order_count_lifetime_per_month_sum",
                    "order_qty_lifetime_per_month_min",
                    "order_qty_lifetime_per_month_max",
                    "order_qty_lifetime_per_month_sum",
                    "order_face_value_lifetime_per_month_min",
                    "order_face_value_lifetime_per_month_max",
                    "order_face_value_lifetime_per_month_sum",
                    "order_total_paid_lifetime_per_month_min",
                    "order_total_paid_lifetime_per_month_max",
                    "order_total_paid_lifetime_per_month_sum",
                    "blr_recent_event_date",
                    "blr_recent_order_item",
                    "blr_recent_quantity",
                    "blr_recent_total_face_value",
                    "blr_recent_total_paid",
                    "top1_24m_last_order_date",
                    "top1_24m_order_item",
                    "top1_24m_quantity",
                    "top1_24m_total_face_value",
                    "top1_24m_total_paid",
                    "top2_24m_last_order_date",
                    "top2_24m_order_item",
                    "top2_24m_quantity",
                    "top2_24m_total_face_value",
                    "top2_24m_total_paid",
                    "top3_24m_last_order_date",
                    "top3_24m_order_item",
                    "top3_24m_quantity",
                    "top3_24m_total_face_value",
                    "top3_24m_total_paid",
                    "top1_lifetime_last_order_date",
                    "top1_lifetime_order_item",
                    "top1_lifetime_quantity",
                    "top1_lifetime_total_face_value",
                    "top1_lifetime_total_paid",
                    "top2_lifetime_last_order_date",
                    "top2_lifetime_order_item",
                    "top2_lifetime_quantity",
                    "top2_lifetime_total_face_value",
                    "top2_lifetime_total_paid",
                    "top3_lifetime_last_order_date",
                    "top3_lifetime_order_item",
                    "top3_lifetime_quantity",
                    "top3_lifetime_total_face_value",
                    "top3_lifetime_total_paid",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=self.rollups["complaints"],
                feature_names=[
                    "complaint_cnt_7d",
                    "complaint_cnt_1m",
                    "complaint_cnt_3m",
                    "complaint_cnt_6m",
                    "complaint_cnt_12m",
                    "complaint_cnt_24m",
                    "complaint_cnt_5y",
                    "complaint_escalated_cnt_12m",
                    "complaint_active_cnt_12m",
                    "complaint_benefit_cnt_12m",
                    "complaint_benefit_escalated_cnt_12m",
                    "complaint_benefit_cnt_5y",
                    "complaint_payments_cnt_12m",
                    "complaint_payments_escalated_cnt_12m",
                    "complaint_payments_cnt_5y",
                    "complaint_communication_cnt_12m",
                    "complaint_communication_escalated_cnt_12m",
                    "complaint_communication_cnt_5y",
                    "complaint_membership_cnt_12m",
                    "complaint_membership_escalated_cnt_12m",
                    "complaint_membership_cnt_5y",
                    "complaint_provider_cnt_12m",
                    "complaint_provider_escalated_cnt_12m",
                    "complaint_provider_cnt_5y",
                    "complaint_reward_cnt_12m",
                    "complaint_reward_escalated_cnt_12m",
                    "complaint_reward_cnt_5y",
                    "complaint_service_cnt_12m",
                    "complaint_service_escalated_cnt_12m",
                    "complaint_service_cnt_5y",
                    "complaint_other_cnt_12m",
                    "complaint_other_escalated_cnt_12m",
                    "complaint_other_cnt_5y",
                    "complaint_latest_escalated_flag",
                    "complaint_latest_isresolved_flag",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
            dict(
                table_name=f"{lakehouse_catalog}.{fs_schema}.policy_suspensionactivity",
                feature_names=[
                    "policy_is_hi_suspension_fh_start_date",
                    "policy_is_hi_suspension_fh_end_date",
                ],
                lookup_key="policy_id",
                timestamp_lookup_key="effective_dttm",
            ),
        ]

        return feature_lookups_policy

    def _lookups(self) -> list:
        """Build Databricks lookups from the same projections used for preflight."""
        from databricks.feature_engineering import FeatureLookup

        return [FeatureLookup(**spec) for spec in self._lookup_specs()]

    def _point_in_time(self, entity: DataFrame) -> DataFrame:
        """Carry premiums on the entity spine and materialise dated feature lookups.

        Args:
            entity: Deduplicated monthly policy records.
        Returns:
            Delta checkpoint containing the point-in-time feature matrix.
        """
        from databricks.feature_engineering.client import FeatureEngineeringClient

        client = FeatureEngineeringClient()
        feature_lookups_policy = self._lookups()
        pp_map = [  # (entity column, training column, type)
            ("Business_Effective_Dttm", "policy_business_effective_date", "date"),
            ("Business_Expiry_Dttm", "policy_business_expiry_date", "date"),
            ("Policy_Start_Dt", "policy_start_dt", "date"),
            ("Policy_End_Dt", "policy_end_dt", "date"),
            ("Policy_Status_Cd", "policy_status_cd", "string"),
            ("Portfolio_Dsc", "policy_portfolio_dsc", "string"),
            ("Package_Dsc", "policy_package_dsc", "string"),
            ("Hospital_Product_Id", "policy_hospital_product_id", "int"),
            ("Hospital_Product_Rank", "policy_hospital_product_rank", "int"),
            ("Extras_Product_Id", "policy_extras_product_id", "int"),
            ("Extras_Product_Rank", "policy_extras_product_rank", "int"),
            ("Pharmacy_Product_Id", "policy_pharmacy_product_id", "int"),
            ("Pharmacy_Product_Rank", "policy_pharmacy_product_rank", "int"),
            ("Ambulance_Product_Id", "policy_ambulance_product_id", "string"),
            ("Ambulance_Product_Rank", "policy_ambulance_product_rank", "string"),
            ("Cover_Type", "policy_cover_type", "string"),
            ("Fund_No", "policy_fund_no", "string"),
            ("Package_Cd", "policy_package_cd", "string"),
            ("Family_Type", "policy_family_type", "string"),
            ("Family_Type_Code", "policy_family_type_code", "string"),
            (
                "Prem_Business_Effective_Dttm",
                "policy_premium_business_effective_dttm",
                "timestamp",
            ),
            (
                "Prem_Business_Expiry_Dttm",
                "policy_premium_business_expiry_dttm",
                "timestamp",
            ),
            ("Annual_Base_Rate_Amt", "policy_annual_base_rate_amt", "decimal(11,2)"),
        ]

        spine_df = entity.select(
            "policy_id",
            "effective_dttm",
            *[F.col(src).cast(typ).alias(tgt) for src, tgt, typ in pp_map],
        )

        training_set = client.create_training_set(
            df=spine_df,
            feature_lookups=feature_lookups_policy,
            lookback_window=timedelta(days=self.c["lookback_days"]),
            label=None,
        )

        table = self.cfg.work("training_features")
        _write_delta(training_set.load_df(), table, self.c["allow_output_overwrite"])
        return self.spark.table(table)

    def _derive(self, features_df: DataFrame) -> DataFrame:
        """Attach as-of interest rates and apply RFC product and tenure rules.

        Args:
            features_df: Dated policy feature matrix.
        Returns:
            Feature matrix with derived fields. Legacy rate-rise and FY fields
            use policy start month. The V2 variants use the snapshot date.
        """
        spark = self.spark
        lakehouse_catalog = self.c["lakehouse_catalog"]
        effective_dates = self.cfg.dates
        entity_date_df = (
            spark.createDataFrame([(d,) for d in effective_dates], ["effective_date"])
            .withColumn("as_of_date", F.to_date("effective_date"))
            .withColumn(
                "effective_dttm",
                to_timestamp(
                    F.concat(col("effective_date"), F.lit("T23:59:00.000+00:00"))
                ),
            )
            .select("as_of_date", "effective_dttm")
        )

        cash_rate_df = spark.table(
            f"{lakehouse_catalog}.brz_rdm.financial_interest_rate_money_market"
        ).filter(
            (col("edp_is_current") == True)
            & (col("edp_record_type") != "D")
            & col("FIRMMCRTD").isNotNull()
        )
        window_spec_cr = Window.partitionBy("as_of_date").orderBy(
            col("Series_ID").desc()
        )

        cash_rate_join_df = (
            entity_date_df.join(
                cash_rate_df,
                cash_rate_df.Series_ID <= entity_date_df.as_of_date,
                "left",
            )
            .withColumn("rn", row_number().over(window_spec_cr))
            .filter(col("rn") == 1)
            .select("effective_dttm", col("FIRMMCRTD").alias("cash_rate_target"))
        )

        features_df = features_df.join(
            F.broadcast(cash_rate_join_df), "effective_dttm", "left"
        )

        housing_rate_df = spark.table(
            f"{lakehouse_catalog}.brz_rdm.financial_lending_rate_housing"
        ).filter((col("edp_is_current") == True) & (col("edp_record_type") != "D"))
        window_spec_hr = Window.partitionBy("as_of_date").orderBy(
            col("Series_ID").desc()
        )

        housing_rate_join_df = (
            housing_rate_df.join(
                entity_date_df,
                housing_rate_df.Series_ID <= entity_date_df.as_of_date,
                "inner",
            )
            .withColumn("rn", row_number().over(window_spec_hr))
            .filter(col("rn") == 1)
            .select("effective_dttm", col("FLRHOOTL").alias("housing_lending_rate"))
        )

        features_df = features_df.join(
            F.broadcast(housing_rate_join_df), "effective_dttm", "left"
        )

        features_df = (
            features_df.withColumn(
                "policy_hospital_product_id",
                col("policy_hospital_product_id").cast("int"),
            )
            .withColumn(
                "policy_hospital_product_rank",
                col("policy_hospital_product_rank").cast("int"),
            )
            .withColumn(
                "policy_extras_product_id", col("policy_extras_product_id").cast("int")
            )
            .withColumn(
                "policy_extras_product_rank",
                col("policy_extras_product_rank").cast("int"),
            )
            .withColumn(
                "policy_pharmacy_product_id",
                col("policy_pharmacy_product_id").cast("int"),
            )
            .withColumn(
                "policy_pharmacy_product_rank",
                col("policy_pharmacy_product_rank").cast("int"),
            )
            .withColumn(
                "state",
                when(
                    col("person_location_state").isNull()
                    | (col("person_location_state") == "OT"),
                    "NSW",
                )
                .when(col("person_location_state") == "ACT", "NSW")
                .otherwise(col("person_location_state")),
            )
            .withColumn(
                "policy_family_type",
                when(col("policy_family_type").isNull(), "Single").otherwise(
                    col("policy_family_type")
                ),
            )
        )

        tenure_days = datediff(
            to_date(col("effective_dttm")), to_date(col("policy_start_dt"))
        )
        tenure_years = floor(tenure_days / 365)
        tenure_months = floor(tenure_days / 30.42)

        propensity_df = (
            features_df.withColumn("TENURE_DAYS", tenure_days)
            .withColumn("TENURE_YEARS", tenure_years)
            .withColumn("TENURE_MONTHS", tenure_months)
            .withColumn(
                "Ancl_group_CorporateAncillaryOffsale",
                when(
                    (col("policy_is_ancl_prod_off_sale") == "Y")
                    & (col("policy_is_ancl_prod_corp") == "Y"),
                    lit("Y"),
                ),
            )
            .withColumn(
                "Ancl_group_CorporateAncillaryOnsale",
                when(
                    col("policy_is_ancl_prod_off_sale").isNull()
                    & (col("policy_is_ancl_prod_corp") == "Y"),
                    lit("Y"),
                ),
            )
            .withColumn(
                "Ancl_group_NoAncillary",
                when(col("policy_ancillary_product_id").isNull(), lit("Y")),
            )
            .withColumn(
                "Ancl_group_RetailAncillaryOffsale",
                when(
                    (col("policy_is_ancl_prod_off_sale") == "Y")
                    & col("policy_is_ancl_prod_corp").isNull(),
                    lit("Y"),
                ),
            )
            .withColumn(
                "Ancl_group_RetailAncillaryOnsale",
                when(
                    col("policy_is_ancl_prod_off_sale").isNull()
                    & col("policy_is_ancl_prod_corp").isNull(),
                    lit("Y"),
                ),
            )
            .withColumn(
                "Hosp_group_CorporateHospitalOffsale",
                when(
                    (col("policy_is_hosp_prod_off_sale") == "Y")
                    & (col("policy_is_hosp_prod_corp") == "Y"),
                    lit("Y"),
                ),
            )
            .withColumn(
                "Hosp_group_CorporateHospitalOnsale",
                when(
                    col("policy_is_hosp_prod_off_sale").isNull()
                    & (col("policy_is_hosp_prod_corp") == "Y"),
                    lit("Y"),
                ),
            )
            .withColumn(
                "Hosp_group_NoHospital",
                when(col("policy_hospital_product_id").isNull(), lit("Y")),
            )
            .withColumn(
                "Hosp_group_OverseasHospitalOnsale",
                when(
                    col("policy_is_hosp_prod_off_sale").isNull()
                    & (col("policy_overseas_type") == "Y"),
                    lit("Y"),
                ),
            )
            .withColumn(
                "Hosp_group_RetailHospitalOffsale",
                when(
                    (col("policy_is_hosp_prod_off_sale") == "Y")
                    & col("policy_is_hosp_prod_corp").isNull(),
                    lit("Y"),
                ),
            )
            .withColumn(
                "Hosp_group_RetailHospitalOnsale",
                when(
                    col("policy_is_hosp_prod_off_sale").isNull()
                    & col("policy_is_hosp_prod_corp").isNull(),
                    lit("Y"),
                ),
            )
            .withColumn(
                "MEMBERSHIP_STATUS_SUSPENDED",
                when(col("policy_member_financial_status") == "S", lit("Y")),
            )
            .withColumn(
                "DAYS_FinSusp",
                datediff(
                    to_date(col("policy_is_hi_suspension_fh_end_date"), "yyyyMMdd"),
                    to_date(col("policy_is_hi_suspension_fh_start_date"), "yyyyMMdd"),
                ),
            )
            .withColumn(
                "NUM_DAYS_Since_Latest_FinSusp",
                datediff(
                    to_date(col("effective_dttm")),
                    to_date(col("policy_is_hi_suspension_fh_start_date"), "yyyyMMdd"),
                ),
            )
            .withColumn(
                "months_to_rate_rise",
                when(F.month(col("policy_start_dt")) == 4, lit(0))
                .when(
                    F.month(col("policy_start_dt")) < 4,
                    4 - F.month(col("policy_start_dt")),
                )
                .otherwise(12 - F.month(col("policy_start_dt")) + 4),
            )
            .withColumn(
                "months_to_end_of_fy",
                when(F.month(col("policy_start_dt")) == 6, lit(0))
                .when(
                    F.month(col("policy_start_dt")) < 6,
                    6 - F.month(col("policy_start_dt")),
                )
                .otherwise(12 - F.month(col("policy_start_dt")) + 6),
            )
            .withColumn(
                "tenure_le_1y",
                when(col("TENURE_MONTHS") <= 12, lit(1)).otherwise(lit(0)),
            )
            .withColumn(
                "policy_status_active",
                when(F.lower(F.col("policy_status_cd")) == "active", lit(1)).otherwise(
                    lit(0)
                ),
            )
            .withColumn(
                "has_child_under_1yr",
                when(col("child_age_min") < 1, lit(1)).otherwise(lit(0)),
            )
            .withColumn(
                "non_contributor_turning_30_within_1yr",
                when(
                    (col("without_contributor_adult_age_min") <= 29)
                    & (col("without_contributor_adult_age_max") >= 29),
                    lit(1),
                ).otherwise(lit(0)),
            )
            .withColumn(
                "months_to_rate_rise_v2",
                F.when(
                    (F.month(F.col("effective_dttm")) >= 1)
                    & (F.month(F.col("effective_dttm")) <= 4),
                    F.round(
                        F.months_between(
                            F.make_date(
                                F.year(F.col("effective_dttm")), F.lit(4), F.lit(30)
                            ),
                            F.to_date(F.col("effective_dttm")),
                        ),
                        1,
                    ),
                ).otherwise(
                    F.round(
                        F.months_between(
                            F.make_date(
                                F.year(F.col("effective_dttm")) + 1, F.lit(4), F.lit(30)
                            ),
                            F.to_date(F.col("effective_dttm")),
                        ),
                        1,
                    )
                ),
            )
            .withColumn(
                "months_to_EOF_v2",
                F.when(
                    (F.month(F.col("effective_dttm")) >= 1)
                    & (F.month(F.col("effective_dttm")) <= 6),
                    F.round(
                        F.months_between(
                            F.make_date(
                                F.year(F.col("effective_dttm")), F.lit(6), F.lit(30)
                            ),
                            F.to_date(F.col("effective_dttm")),
                        ),
                        1,
                    ),
                ).otherwise(
                    F.round(
                        F.months_between(
                            F.make_date(
                                F.year(F.col("effective_dttm")) + 1, F.lit(6), F.lit(30)
                            ),
                            F.to_date(F.col("effective_dttm")),
                        ),
                        1,
                    )
                ),
            )
        )

        return propensity_df

    def _events(self) -> None:
        """Collect five event sources with the approved migration exclusions.

        Scheduled changes retain V2's first in-range record per policy.
        The date range ends after the last snapshot's lag and label window.
        """
        config = self.c
        spark = self.spark
        lakehouse_catalog, fs_schema = config["lakehouse_catalog"], config["fs_schema"]
        effective_dates = self.cfg.dates
        target_events_start = min(effective_dates)
        latest_snapshot_dt = datetime.strptime(max(effective_dates), "%Y-%m-%d")
        window_end_dt = latest_snapshot_dt + timedelta(
            days=config["target_lag_days"] + config["label_window_days"]
        )
        target_events_end = window_end_dt.strftime("%Y-%m-%d")
        spark.sql(f"""
        CREATE OR REPLACE TEMPORARY VIEW {self.view}_target_source_1_2 AS
        WITH cover_review_categories AS (
            SELECT DISTINCT CATEGORY_ID
            FROM {lakehouse_catalog}.brz_hugo.customer_info_category
            WHERE CATEGORY = 'Cover Review'
              AND edp_is_current = TRUE
              AND edp_record_type <> 'D'
        )
        SELECT DISTINCT
            CAST(ci.POLICY_ID AS INT) AS policy_id,
            DATE(ci.CREATE_DATE) AS event_date,
            CASE
                WHEN hsl.CONTACT_METHOD = 5 THEN 'source_1_calls'
                WHEN hsl.CONTACT_METHOD = 6 THEN 'source_2_retail'
            END AS source_id
        FROM {lakehouse_catalog}.brz_hugo.customer_info ci
        INNER JOIN cover_review_categories crc
            ON ci.CATEGORY_ID = crc.CATEGORY_ID
        INNER JOIN {lakehouse_catalog}.brz_hugo.hugo_session_log hsl
            ON ci.SESSION_ID = hsl.SESSION_ID
        WHERE hsl.CONTACT_METHOD IN (5, 6)
          AND hsl.INITIATED_BY = 1
          AND hsl.edp_is_current = TRUE
          AND hsl.edp_record_type <> 'D'
          AND ci.edp_is_current = TRUE
          AND ci.edp_record_type <> 'D'
          AND ci.POLICY_ID IS NOT NULL
          AND DATE(ci.CREATE_DATE) BETWEEN '{target_events_start}' AND '{target_events_end}'
        """)
        spark.sql(f"""
        CREATE OR REPLACE TEMPORARY VIEW {self.view}_target_source_3 AS
        SELECT DISTINCT
            CAST(TRIM(Customer_Membership_ID) AS INT) AS policy_id,
            DATE(from_unixtime(Creation_Time/1000)) AS event_date,
            Case_Number AS case_number,
            'source_3_sprinklr' AS source_id
        FROM {lakehouse_catalog}.brz_sprinklr.case_extract
        WHERE edp_is_current = TRUE
          AND edp_record_type <> 'D'
          AND Customer_Membership_ID IS NOT NULL
          AND TRIM(Customer_Membership_ID) <> ''
          AND LOWER(Assign_To_Team) LIKE '%cover review%'
          AND from_unixtime(Creation_Time/1000) > '{config['sprinklr_cutoff']}'
          AND DATE(from_unixtime(Creation_Time/1000)) BETWEEN '{target_events_start}' AND '{target_events_end}'
        """)
        migration_1_filter_source4 = ""
        if config.get("exclude_migration_1_hospital", False):
            migration_1_filter_source4 = """
            -- Migration 1: bulk Corporate → Retail Hospital migration on 1 April 2025
            AND NOT (
                NOT (Hospital_Product_Id <=> prev_Hospital_Product_Id)
                AND CAST(Hospital_Product_Id AS INT) IN (565, 518, 519, 564, 115, 435, 436, 438)
                AND event_date = '2025-04-01'
            )"""

        migration_2_filter_source4 = ""
        if config.get("exclude_migration_2_extras", False):
            migration_2_filter_source4 = """
            -- Migration 2: Extras Select → New migration on 4 December 2025
            AND NOT (
                NOT (Extras_Product_Id <=> prev_Extras_Product_Id)
                AND CAST(Extras_Product_Id AS INT) IN (336, 248, 243, 302)
                AND event_date = '2025-12-04'
            )"""

        spark.sql(f"""
        CREATE OR REPLACE TEMPORARY VIEW {self.view}_target_source_4 AS
        WITH lagged_history AS (
            SELECT
                CAST(Policy_Id AS INT) AS policy_id,
                DATE(Business_Effective_Dttm) AS event_date,
                Package_Cd,
                Family_Type,
                Hospital_Product_Id,
                Extras_Product_Id,
                Pharmacy_Product_Id,
                Ambulance_Product_Id,
                Policy_Status_Cd,
                Portfolio_Dsc,
                LAG(Package_Cd) OVER (PARTITION BY Policy_Id ORDER BY Business_Effective_Dttm) AS prev_Package_Cd,
                LAG(Hospital_Product_Id) OVER (PARTITION BY Policy_Id ORDER BY Business_Effective_Dttm) AS prev_Hospital_Product_Id,
                LAG(Extras_Product_Id) OVER (PARTITION BY Policy_Id ORDER BY Business_Effective_Dttm) AS prev_Extras_Product_Id,
                LAG(Pharmacy_Product_Id) OVER (PARTITION BY Policy_Id ORDER BY Business_Effective_Dttm) AS prev_Pharmacy_Product_Id,
                LAG(Ambulance_Product_Id) OVER (PARTITION BY Policy_Id ORDER BY Business_Effective_Dttm) AS prev_Ambulance_Product_Id,
                LAG(Business_Effective_Dttm) OVER (PARTITION BY Policy_Id ORDER BY Business_Effective_Dttm) AS prev_Business_Effective_Dttm
            FROM {lakehouse_catalog}.gld_policy_vw.dim_hi_policy_product_hist
            WHERE (Portfolio_Dsc NOT LIKE 'International %' OR Portfolio_Dsc IS NULL)
              AND Policy_Status_Cd IN ('active', 'suspended')
        )
        SELECT
            policy_id,
            event_date,
            'source_4_organic' AS source_id,
            CASE WHEN NOT (Package_Cd <=> prev_Package_Cd) THEN 'Package_Cd ' ELSE '' END ||
            CASE WHEN NOT (Hospital_Product_Id <=> prev_Hospital_Product_Id) THEN 'Hospital ' ELSE '' END ||
            CASE WHEN NOT (Extras_Product_Id <=> prev_Extras_Product_Id) THEN 'Extras ' ELSE '' END ||
            CASE WHEN NOT (Pharmacy_Product_Id <=> prev_Pharmacy_Product_Id) THEN 'Pharmacy ' ELSE '' END ||
            CASE WHEN NOT (Ambulance_Product_Id <=> prev_Ambulance_Product_Id) THEN 'Ambulance ' ELSE '' END AS change_summary
        FROM lagged_history
        WHERE
            prev_Business_Effective_Dttm IS NOT NULL
            AND (
                NOT (Package_Cd <=> prev_Package_Cd)
                OR NOT (Hospital_Product_Id <=> prev_Hospital_Product_Id)
                OR NOT (Extras_Product_Id <=> prev_Extras_Product_Id)
                OR NOT (Pharmacy_Product_Id <=> prev_Pharmacy_Product_Id)
                OR NOT (Ambulance_Product_Id <=> prev_Ambulance_Product_Id)
            )
            AND event_date BETWEEN '{target_events_start}' AND '{target_events_end}'
            {migration_1_filter_source4}
            {migration_2_filter_source4}
        """)
        migration_1_filter_source5 = ""
        if config.get("exclude_migration_1_hospital", False):
            migration_1_filter_source5 = """
            -- Migration 1: bulk Corporate → Retail Hospital scheduling (Mar 11-31, 2025)
            AND NOT (
                policy_future_coverchange_dtls LIKE '%UP Hospital%'
                AND CAST(policy_hospital_product_id_future AS INT) IN (565, 518, 519, 564, 115, 435, 436, 438)
                AND DATE(effective_dttm) BETWEEN '2025-03-11' AND '2025-03-31'
            )"""

        migration_2_filter_source5 = ""
        if config.get("exclude_migration_2_extras", False):
            migration_2_filter_source5 = """
            -- Migration 2: Extras migration scheduling (Dec 3-4, 2025)
            AND NOT (
                policy_future_coverchange_dtls LIKE '%Extras%'
                AND CAST(policy_ancillary_product_id_future AS INT) IN (336, 248, 243, 302)
                AND DATE(effective_dttm) BETWEEN '2025-12-03' AND '2025-12-04'
            )"""

        spark.sql(f"""
        CREATE OR REPLACE TEMPORARY VIEW {self.view}_target_source_5 AS
        SELECT
            CAST(policy_id AS INT) AS policy_id,
            MIN(DATE(effective_dttm)) AS event_date,
            'source_5_scheduled' AS source_id
        FROM {lakehouse_catalog}.{fs_schema}.policy_coverchangefeaturesfuture
        WHERE policy_future_coverchange_date IS NOT NULL
          AND (
              policy_future_coverchange_dtls LIKE '%Hospital%'
           OR policy_future_coverchange_dtls LIKE '%Extras%'
           OR policy_future_coverchange_dtls LIKE '%Pharmacy%'
           OR policy_future_coverchange_dtls LIKE '%AO%'
          )
          AND DATE(effective_dttm) BETWEEN '{target_events_start}' AND '{target_events_end}'
          {migration_1_filter_source5}
          {migration_2_filter_source5}
        GROUP BY policy_id
        """)

        # Materialise once so feature joins do not recompute the event union.
        table = self.cfg.work("target_events")
        events = spark.sql(f"""
            SELECT policy_id,event_date,source_id FROM {self.view}_target_source_1_2
            UNION ALL SELECT policy_id,event_date,source_id FROM {self.view}_target_source_3
            UNION ALL SELECT policy_id,event_date,source_id FROM {self.view}_target_source_4
            UNION ALL SELECT policy_id,event_date,source_id FROM {self.view}_target_source_5
        """)
        _write_delta(events, table, config["allow_output_overwrite"])
        spark.table(table).createOrReplaceTempView(f"{self.view}_all_events")

    def _label(self, propensity_df: DataFrame) -> DataFrame:
        """Attach the earliest event in the open-left, closed-right outcome window.

        Args:
            propensity_df: Monthly policy features before attaching outcomes.
        Returns:
            Labelled policy snapshots with first-event date, source and delay.
        """
        spark = self.spark
        config = self.c
        target_lag = config["target_lag_days"]
        label_window = config["label_window_days"]
        spark.sql(f"""
        CREATE OR REPLACE TEMPORARY VIEW {self.view}_target_dataset AS
        WITH events_in_window AS (
            SELECT
                ep.policy_id,
                DATE(ep.effective_dttm) AS snapshot_date,
                e.event_date,
                e.source_id
            FROM {self.view} ep
            LEFT JOIN {self.view}_all_events e
                ON e.policy_id = ep.policy_id
                AND e.event_date > DATE_ADD(DATE(ep.effective_dttm), {target_lag})
                AND e.event_date <= DATE_ADD(DATE(ep.effective_dttm), {target_lag} + {label_window})
        ),
        target_attribution AS (
            SELECT
                policy_id,
                snapshot_date,
                MAX(CASE WHEN source_id IS NOT NULL THEN 1 ELSE 0 END) AS target,
                MIN(event_date) AS target_first_event_date,
                MIN_BY(source_id, STRUCT(event_date, source_id)) AS target_first_source,
                MAX(CASE WHEN source_id = 'source_1_calls'     THEN 1 ELSE 0 END) AS target_src1,
                MAX(CASE WHEN source_id = 'source_2_retail'    THEN 1 ELSE 0 END) AS target_src2,
                MAX(CASE WHEN source_id = 'source_3_sprinklr'  THEN 1 ELSE 0 END) AS target_src3,
                MAX(CASE WHEN source_id = 'source_4_organic'   THEN 1 ELSE 0 END) AS target_src4,
                MAX(CASE WHEN source_id = 'source_5_scheduled' THEN 1 ELSE 0 END) AS target_src5
            FROM events_in_window
            GROUP BY policy_id, snapshot_date
        )
        SELECT
            ta.policy_id,
            ta.snapshot_date,
            ta.target,
            ta.target_first_event_date,
            ta.target_first_source,
            CASE WHEN ta.target = 1
                 THEN DATEDIFF(ta.target_first_event_date, ta.snapshot_date)
                 ELSE NULL END AS days_from_snapshot_to_first_event,
            ta.target_src1,
            ta.target_src2,
            ta.target_src3,
            ta.target_src4,
            ta.target_src5
        FROM target_attribution ta
        """)
        target_df = spark.table(f"{self.view}_target_dataset")

        final_training_df = (
            propensity_df.alias("f")
            .join(
                target_df.alias("t"),
                (F.col("f.policy_id") == F.col("t.policy_id"))
                & (F.to_date(F.col("f.effective_dttm")) == F.col("t.snapshot_date")),
                "left",
            )
            .select(
                "f.*",
                F.coalesce(F.col("t.target"), F.lit(0)).alias("target"),
                F.col("t.target_first_event_date"),
                F.col("t.target_first_source"),
                F.col("t.days_from_snapshot_to_first_event"),
            )
        )

        return final_training_df

    def run(self) -> str | None:
        """Prepare the monthly RFC training table and log aggregate BupaML metrics.

        Returns:
            Written table name or None for a read-only preflight.
        """
        # Resolve all dependencies before changing the batch.
        self.preflight()
        if self.c["preflight_only"]:
            return None
        from BupaML.ml.metrics import log_metrics

        entity, expected = self._entities()
        self._rollup_tables()
        self.logger.info("Resolving dated policy features and product premiums")
        features = self._derive(self._point_in_time(entity))
        self.logger.info(
            "Preparing calls, retail, Sprinklr, organic and scheduled events"
        )
        self._events()
        final = self._label(features)
        # Validate the output before replacing any previously published batch.
        totals = _audit(final, self.cfg.dates, True)
        if any(totals[d]["rows"] != expected[d]["rows"] for d in expected):
            raise ValueError("Feature or label joins changed the monthly population.")
        batch = self.c["batch_process_id"]
        final = final.withColumn("batch_process_id", lit(batch)).withColumn(
            "batch_process_dttm", lit(self.cfg.stamp).cast("timestamp")
        )
        _write_delta(final, self.cfg.output, self.c["allow_output_overwrite"])
        self.logger.info(f"Monthly table committed | {self.cfg.output}")
        # Reconcile the materialised Delta row count before publishing operational metrics.
        rows = sum(r["rows"] for r in totals.values())
        if self.spark.table(self.cfg.output).count() != rows:
            raise RuntimeError(
                f"Published row count differs for {self.cfg.output}. Inspect the batch."
            )
        positives = sum(r["positives"] for r in totals.values())
        logging_prefix = "PT_"
        metrics = {
            "training_df_record_count": rows,
            "training_positive_count": positives,
            "training_target_rate": positives / rows,
            "snapshot_count": len(totals),
        }
        self.logger.info(f"RFC monthly totals | {metrics}")
        for key, value in metrics.items():
            log_metrics(
                model_name=self.model.model_name,
                metric_name=logging_prefix + key,
                metric_value=value,
                batch_process_id=batch,
            )
        return self.cfg.output
