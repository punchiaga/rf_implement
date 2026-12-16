"""Assess a frozen RFC Stage 1 model without changing its training or registration."""

from pathlib import Path
from functools import partial
import inspect
import tempfile
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
)
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from fairlearn.metrics import (
    MetricFrame,
    true_positive_rate,
    false_positive_rate,
    false_negative_rate,
    true_negative_rate,
    selection_rate,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
)

# Contributor gender is used only for assessment. The registered signature governs scoring.
FAIRNESS_ATTRIBUTES = [
    "contributor_gender",
    "contributor_age",
    "adult_age_min",
    "irsad_decile_2021",
    "ieo_decile_2021",
    "ier_decile_2021",
    "person_location_state",
    "policy_extras_product_rank",
    "policy_hospital_product_rank",
    "lifestage_segment",
    "policy_family_type",
    "policy_is_mbr_type_cvr_type",
    "policy_is_hosp_prod_market_seg",
]

# Policy identifier, observed target, and fairness attributes.
FAIRNESS_COLUMNS = [
    "policy_id",
    "target",
    *FAIRNESS_ATTRIBUTES,
]

# Exploratory selection scenarios based on predicted risk ranking.
TOP_N_PERCENTAGES = [5, 10, 20]

# Age bands used for group-level fairness comparisons.
AGE_BINS = [-np.inf, 24, 34, 44, 54, 64, 74, 84, np.inf]

AGE_LABELS = [
    "0-24",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65-74",
    "75-84",
    "85+",
]

AGE_ATTRIBUTES = [
    "contributor_age",
    "adult_age_min",
]
# Confidence level and false discovery rate for statistical comparisons.
CONFIDENCE_LEVEL = 0.95
FDR_ALPHA = 0.05

# Predefined group comparisons for targeted recall disparity analysis.
COMPARISONS = [
    ("contributor_age", "65-74", "25-34"),
    ("adult_age_min", "65-74", "25-34"),
    ("irsad_decile_2021", "1.0", "10.0"),
    ("ieo_decile_2021", "1.0", "9.0"),
    ("ieo_decile_2021", "2.0", "9.0"),
    ("person_location_state", "TAS", "WA"),
    ("contributor_gender", "Female", "Male"),
]

MIN_GROUP_SUPPORT = 200
EQUALIZED_ODDS_TOLERANCE = 0.10


def evaluate_fairness(fairness_predictions: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Reproduce the V3 Fairlearn study and preserve its exploratory comparisons.

    Args:
        fairness_predictions: Unique Test policies with Stage 1 scores and group fields.
    Returns:
        Aggregate evidence for MLflow and the in-memory selection flags for BupaML.
    """
    # Use consistent decile labels for integer, decimal and floating source fields.
    fairness_profile_df = fairness_predictions.copy()
    for col in ("irsad_decile_2021", "ieo_decile_2021", "ier_decile_2021"):
        fairness_profile_df[col] = pd.to_numeric(
            fairness_profile_df[col], errors="raise"
        ).astype(float)
    fairness_profile_df["contributor_gender"] = (
        fairness_profile_df["contributor_gender"]
        .astype("string")
        .str.strip()
        .replace("", pd.NA)
        .fillna("Unknown")
    )

    # Normalise only recognised labels. Retain all other groups for descriptive reporting.
    labels = fairness_profile_df["contributor_gender"]
    aliases = {"f": "Female", "female": "Female", "m": "Male", "male": "Male"}
    fairness_profile_df["contributor_gender"] = (
        labels.str.casefold().map(aliases).fillna(labels)
    )

    for attribute in AGE_ATTRIBUTES:
        fairness_profile_df[attribute] = pd.cut(
            pd.to_numeric(fairness_profile_df[attribute], errors="coerce"),
            bins=AGE_BINS,
            labels=AGE_LABELS,
            right=True,
        )

    population_profiles = []

    for attribute in FAIRNESS_ATTRIBUTES:

        group_counts = (
            fairness_profile_df[attribute]
            .value_counts(dropna=False)
            .rename_axis("group")
            .reset_index(name="policy_count")
        )

        group_counts.insert(0, "attribute", attribute)

        # Express each group's size as a percentage of the Test population.
        group_counts["population_pct"] = (
            group_counts["policy_count"] / len(fairness_profile_df) * 100
        )

        population_profiles.append(group_counts)

    fairness_population_summary = pd.concat(
        population_profiles,
        ignore_index=True,
    )

    outcome_profiles = []

    for attribute in FAIRNESS_ATTRIBUTES:

        group_summary = (
            fairness_profile_df.groupby(attribute, dropna=False, observed=True)[
                "target"
            ]
            .agg(
                policy_count="size",
                positive_count="sum",
                observed_rate="mean",
            )
            .reset_index()
            .rename(columns={attribute: "group"})
        )

        group_summary.insert(0, "attribute", attribute)

        # Express observed positive outcomes as a percentage of each group.
        group_summary["observed_rate_pct"] = group_summary["observed_rate"] * 100

        outcome_profiles.append(group_summary)

    fairness_outcome_summary = pd.concat(
        outcome_profiles,
        ignore_index=True,
    )

    def calculate_group_performance(
        df: pd.DataFrame,
        attribute: str,
    ) -> pd.DataFrame:
        """
        Calculate Fairlearn group-level discrimination metrics.

        Args:
            df: Group labels, binary outcomes and Stage 1 probabilities.
            attribute: Grouping column for the assessment.
        Returns:
            Per-group ROC AUC, average precision and supporting counts.
        """

        # Preserve missing-value groups.
        groups = df[attribute].astype("string").fillna("Missing")

        y_true = df["target"].to_numpy(dtype=int)
        y_score = df["probability"].to_numpy(dtype=float)

        # ROC-AUC requires both target classes.
        def safe_roc_auc(y_true, y_score):
            """Return undefined for groups containing only one label."""
            if np.unique(y_true).size < 2:
                return np.nan

            return roc_auc_score(y_true, y_score)

        # Average precision requires at least one positive outcome.
        def safe_pr_auc(y_true, y_score):
            """Return undefined when no outcomes were observed."""
            if np.sum(y_true) == 0:
                return np.nan

            return average_precision_score(y_true, y_score)

        # Calculate discrimination metrics using Fairlearn.
        metric_frame = MetricFrame(
            metrics={
                "roc_auc": safe_roc_auc,
                "pr_auc": safe_pr_auc,
            },
            y_true=y_true,
            y_pred=y_score,
            sensitive_features=groups,
        )

        by_group = metric_frame.by_group.rename_axis("group").reset_index()

        # Preserve population and positive-outcome counts.
        group_counts = (
            pd.DataFrame(
                {
                    "group": groups.to_numpy(),
                    "target": y_true,
                }
            )
            .groupby("group", dropna=False)
            .agg(
                policy_count=("target", "size"),
                positive_count=("target", "sum"),
            )
            .reset_index()
        )

        # Combine Fairlearn metrics with supporting counts.
        result = group_counts.merge(
            by_group,
            on="group",
            how="left",
            validate="one_to_one",
        )

        result.insert(0, "attribute", attribute)

        return result[
            [
                "attribute",
                "group",
                "policy_count",
                "positive_count",
                "roc_auc",
                "pr_auc",
            ]
        ]

    fairness_performance_summary = pd.concat(
        [
            calculate_group_performance(
                fairness_profile_df,
                attribute,
            )
            for attribute in FAIRNESS_ATTRIBUTES
        ],
        ignore_index=True,
    )

    # Rank once with policy ID as the deterministic tie breaker.
    fairness_selection_df = fairness_profile_df.copy()

    ranked_policy_index = fairness_selection_df.sort_values(
        by=["probability", "policy_id"],
        ascending=[False, True],
        kind="mergesort",
    ).index

    for top_pct in TOP_N_PERCENTAGES:

        selection_count = int(np.ceil(len(fairness_selection_df) * top_pct / 100))

        selection_column = f"selected_top_{top_pct}pct"

        fairness_selection_df[selection_column] = 0

        fairness_selection_df.loc[
            ranked_policy_index[:selection_count],
            selection_column,
        ] = 1

        print(f"Top {top_pct}%: " f"{selection_count:,} selected policies")

    fairness_metrics = {
        "tpr": true_positive_rate,
        "fpr": false_positive_rate,
        "precision": partial(precision_score, zero_division=np.nan),
        "recall": partial(recall_score, zero_division=np.nan),
        "f1": partial(f1_score, zero_division=np.nan),
        "fnr": false_negative_rate,
        "tnr": true_negative_rate,
        "selection_rate": selection_rate,
    }

    def calculate_group_fairness_metrics(
        df: pd.DataFrame,
        attribute: str,
        selection_column: str,
    ) -> pd.DataFrame:
        """
        Calculate Fairlearn group-level metrics and confusion-matrix counts.

        Args:
            df: Ranked policies with binary selection indicators.
            attribute: Grouping column for the assessment.
            selection_column: Binary flag for the current capacity scenario.
        Returns:
            Rates and counts with undefined rates left missing.
        """

        # Use consistent group labels, including missing values.
        groups = df[attribute].astype("string").fillna("Missing")

        y_true = df["target"].to_numpy(dtype=int)
        y_pred = df[selection_column].to_numpy(dtype=int)

        # Calculate group-level fairness metrics using Fairlearn.
        metric_frame = MetricFrame(
            metrics=fairness_metrics,
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=groups,
        )

        by_group = metric_frame.by_group.rename_axis("group").reset_index()

        # Preserve group counts required by the existing notebook.
        counts_df = pd.DataFrame(
            {
                "group": groups.to_numpy(),
                "target": y_true,
                "prediction": y_pred,
            }
        )

        counts_df["tp"] = (
            (counts_df["target"] == 1) & (counts_df["prediction"] == 1)
        ).astype(int)

        counts_df["fp"] = (
            (counts_df["target"] == 0) & (counts_df["prediction"] == 1)
        ).astype(int)

        counts_df["tn"] = (
            (counts_df["target"] == 0) & (counts_df["prediction"] == 0)
        ).astype(int)

        counts_df["fn"] = (
            (counts_df["target"] == 1) & (counts_df["prediction"] == 0)
        ).astype(int)

        group_counts = (
            counts_df.groupby("group", dropna=False)
            .agg(
                policy_count=("target", "size"),
                positive_count=("target", "sum"),
                selected_count=("prediction", "sum"),
                tp=("tp", "sum"),
                fp=("fp", "sum"),
                tn=("tn", "sum"),
                fn=("fn", "sum"),
            )
            .reset_index()
        )

        # Combine Fairlearn metrics with supporting counts.
        result = group_counts.merge(
            by_group,
            on="group",
            how="left",
            validate="one_to_one",
        )

        # Rates are undefined when their denominators are zero.
        no_positives = result["positive_count"] == 0
        no_negatives = (result["policy_count"] - result["positive_count"]) == 0
        no_selections = result["selected_count"] == 0

        result.loc[no_positives, ["tpr", "recall", "fnr"]] = np.nan
        result.loc[no_negatives, ["fpr", "tnr"]] = np.nan
        result.loc[no_selections, "precision"] = np.nan

        # Retain the fairness attribute identifier.
        result.insert(0, "attribute", attribute)

        return result

    fairness_metrics_summary = pd.concat(
        [
            calculate_group_fairness_metrics(
                fairness_selection_df,
                attribute,
                f"selected_top_{top_pct}pct",
            ).assign(top_pct=top_pct)
            for top_pct in TOP_N_PERCENTAGES
            for attribute in FAIRNESS_ATTRIBUTES
        ],
        ignore_index=True,
    )

    fairness_metrics_summary = fairness_metrics_summary[
        ["top_pct"]
        + [col for col in fairness_metrics_summary.columns if col != "top_pct"]
    ]

    def calculate_fairness_disparities(
        df: pd.DataFrame,
        attribute: str,
        top_pct: int,
        supported_only: bool = False,
    ) -> dict:
        """
        Calculate Fairlearn fairness disparities for one attribute
        and Top-N selection scenario.

        Args:
            df: Group-level metrics for the retained population.
            attribute: Grouping column to compare.
            top_pct: Percentage selected across the full cohort.
            supported_only: Restrict comparison to groups meeting minimum support.
        Returns:
            Disparities and support for one scenario and one attribute.
        """

        group_df = df.loc[(df["attribute"] == attribute) & (df["top_pct"] == top_pct)]

        # Use the same population and group definitions as Section 6.2.
        groups = fairness_selection_df[attribute].astype("string").fillna("Missing")

        y_true = fairness_selection_df["target"].to_numpy(dtype=int)

        y_pred = fairness_selection_df[f"selected_top_{top_pct}pct"].to_numpy(dtype=int)

        # Restrict Fairlearn calculations to supported groups when required.
        if supported_only:
            eligible_groups = group_df["group"].astype("string")

            mask = groups.isin(eligible_groups).to_numpy(dtype=bool)

            groups = groups.loc[mask].reset_index(drop=True)
            y_true = y_true[mask]
            y_pred = y_pred[mask]

        # Calculate maximum difference between defined group rates.
        def rate_gap(column: str) -> float:
            """Compare defined group rates only when two groups are available."""
            values = group_df[column].dropna()

            return float(values.max() - values.min()) if len(values) >= 2 else np.nan

        # Fairness comparisons require at least two groups.
        group_count = len(group_df)

        if group_count >= 2:

            # Fairlearn demographic parity.
            dp_diff = demographic_parity_difference(
                y_true=y_true,
                y_pred=y_pred,
                sensitive_features=groups,
            )

            dp_ratio = demographic_parity_ratio(
                y_true=y_true,
                y_pred=y_pred,
                sensitive_features=groups,
            )

            # Fairlearn equalized odds difference.
            eod_diff = (
                equalized_odds_difference(
                    y_true=y_true,
                    y_pred=y_pred,
                    sensitive_features=groups,
                    agg="worst_case",
                )
                if (
                    (group_df.positive_count > 0)
                    & (group_df.positive_count < group_df.policy_count)
                ).all()
                else np.nan
            )

        else:
            dp_diff = np.nan
            dp_ratio = np.nan
            eod_diff = np.nan

        return {
            "top_pct": top_pct,
            "attribute": attribute,
            "group_count": group_count,
            # Demographic parity.
            "demographic_parity_difference": float(dp_diff),
            "demographic_parity_ratio": float(dp_ratio),
            # Equalized odds components.
            "tpr_gap": rate_gap("tpr"),
            "fpr_gap": rate_gap("fpr"),
            "equality_of_odds_gap": float(eod_diff),
            # Predictive parity.
            "predictive_parity_gap": rate_gap("precision"),
            # Error-rate disparities.
            "fnr_gap": rate_gap("fnr"),
            "tnr_gap": rate_gap("tnr"),
            # MLOps minimum group support reporting.
            "min_group_support": (
                int(group_df["policy_count"].min()) if group_count > 0 else 0
            ),
        }

    fairness_disparity_summary = pd.DataFrame(
        [
            calculate_fairness_disparities(
                fairness_metrics_summary,
                attribute,
                top_pct,
            )
            for top_pct in TOP_N_PERCENTAGES
            for attribute in FAIRNESS_ATTRIBUTES
        ]
    )

    metric_columns = [
        "demographic_parity_difference",
        "demographic_parity_ratio",
        "tpr_gap",
        "fpr_gap",
        "equality_of_odds_gap",
        "predictive_parity_gap",
        "fnr_gap",
        "tnr_gap",
    ]

    undefined_metrics = fairness_disparity_summary.loc[
        fairness_disparity_summary[metric_columns].isna().any(axis=1),
        ["top_pct", "attribute", "min_group_support"] + metric_columns,
    ]

    fairness_metrics_summary["meets_min_support"] = (
        fairness_metrics_summary["policy_count"] >= MIN_GROUP_SUPPORT
    )

    supported_fairness_metrics = fairness_metrics_summary.loc[
        fairness_metrics_summary["meets_min_support"]
    ].copy()

    supported_fairness_disparities = pd.DataFrame(
        [
            calculate_fairness_disparities(
                supported_fairness_metrics,
                attribute,
                top_pct,
                supported_only=True,
            )
            for top_pct in TOP_N_PERCENTAGES
            for attribute in FAIRNESS_ATTRIBUTES
        ]
    )

    supported_fairness_disparities["sufficient_groups"] = (
        supported_fairness_disparities["group_count"] >= 2
    ) & supported_fairness_disparities["equality_of_odds_gap"].notna()

    supported_fairness_disparities["exceeds_eo_tolerance"] = (
        supported_fairness_disparities["equality_of_odds_gap"]
        > EQUALIZED_ODDS_TOLERANCE
    ).astype("boolean")

    supported_fairness_disparities.loc[
        ~supported_fairness_disparities["sufficient_groups"],
        "exceeds_eo_tolerance",
    ] = pd.NA

    def calculate_recall_difference_ci(
        tp_a: int,
        positives_a: int,
        tp_b: int,
        positives_b: int,
        confidence_level: float = 0.95,
    ) -> tuple[float, float, float]:
        """
        Calculate the recall difference and its confidence interval.

        Args:
            tp_a: True positives in the first group.
            positives_a: Total observed positives in the first group.
            tp_b: True positives in the comparison group.
            positives_b: Total observed positives in the comparison group.
            confidence_level: Confidence level for the two-sided interval.

        Returns:
            Tuple containing the recall difference, lower confidence
            bound, and upper confidence bound. Returns NaN values when
            either group has no observed positives.
        """
        if positives_a == 0 or positives_b == 0:
            return np.nan, np.nan, np.nan

        recall_a = tp_a / positives_a
        recall_b = tp_b / positives_b

        recall_difference = recall_a - recall_b

        # Standard error for the difference between two proportions.
        standard_error = np.sqrt(
            recall_a * (1 - recall_a) / positives_a
            + recall_b * (1 - recall_b) / positives_b
        )

        z_score = norm.ppf(1 - (1 - confidence_level) / 2)
        margin = z_score * standard_error

        return (
            recall_difference,
            recall_difference - margin,
            recall_difference + margin,
        )

    # Apply the same recall calculation to the original contrasts and the gender comparison.
    recall_comparison_results = []

    for top_pct in TOP_N_PERCENTAGES:
        for attribute, group_a, group_b in COMPARISONS:

            group_metrics = fairness_metrics_summary.loc[
                (fairness_metrics_summary["top_pct"] == top_pct)
                & (fairness_metrics_summary["attribute"] == attribute)
            ]

            # Match group labels consistently across numeric deciles and age bands.
            group_a_metrics = group_metrics.loc[
                group_metrics["group"].astype(str) == group_a
            ]

            group_b_metrics = group_metrics.loc[
                group_metrics["group"].astype(str) == group_b
            ]

            if attribute == "contributor_gender":
                # Missing groups carry zero support and undefined recall, never a zero recall estimate.
                absent = pd.Series(
                    dict(policy_count=0, positive_count=0, tp=0, tpr=np.nan)
                )
                a = absent if group_a_metrics.empty else group_a_metrics.iloc[0]
                b = absent if group_b_metrics.empty else group_b_metrics.iloc[0]
            elif group_a_metrics.empty or group_b_metrics.empty:
                raise ValueError(
                    f"Comparison group missing: {attribute}, " f"{group_a} vs {group_b}"
                )

            else:
                a = group_a_metrics.iloc[0]
                b = group_b_metrics.iloc[0]

            # Calculate the recall difference and confidence interval.
            difference, ci_lower, ci_upper = calculate_recall_difference_ci(
                tp_a=int(a["tp"]),
                positives_a=int(a["positive_count"]),
                tp_b=int(b["tp"]),
                positives_b=int(b["positive_count"]),
                confidence_level=CONFIDENCE_LEVEL,
            )

            recall_comparison_results.append(
                {
                    "top_pct": top_pct,
                    "attribute": attribute,
                    "group_a": group_a,
                    "group_b": group_b,
                    "support_a": int(a["policy_count"]),
                    "support_b": int(b["policy_count"]),
                    "positives_a": int(a["positive_count"]),
                    "positives_b": int(b["positive_count"]),
                    "recall_a": a["tpr"],
                    "recall_b": b["tpr"],
                    "recall_difference": difference,
                    "ci_lower": ci_lower,
                    "ci_upper": ci_upper,
                }
            )

    recall_comparison_summary = pd.DataFrame(recall_comparison_results)

    def calculate_recall_p_value(
        recall_difference: float,
        recall_a: float,
        positives_a: int,
        recall_b: float,
        positives_b: int,
    ) -> float:
        """
        Calculate a two-sided p-value for a recall difference.

        Args:
            recall_difference: Observed difference in group recall.
            recall_a: Recall of the first group.
            positives_a: Number of observed positives in the first group.
            recall_b: Recall of the comparison group.
            positives_b: Number of observed positives in the comparison group.

        Returns:
            Two-sided p-value from the normal approximation.
            Returns NaN when the standard error is undefined or zero.
        """
        if positives_a == 0 or positives_b == 0:
            return np.nan

        standard_error = np.sqrt(
            recall_a * (1 - recall_a) / positives_a
            + recall_b * (1 - recall_b) / positives_b
        )

        if standard_error == 0:
            return np.nan

        z_statistic = recall_difference / standard_error

        return float(2 * norm.sf(abs(z_statistic)))

    recall_significance_summary = recall_comparison_summary.copy()

    recall_significance_summary["p_value"] = recall_significance_summary.apply(
        lambda row: calculate_recall_p_value(
            recall_difference=row["recall_difference"],
            recall_a=row["recall_a"],
            positives_a=int(row["positives_a"]),
            recall_b=row["recall_b"],
            positives_b=int(row["positives_b"]),
        ),
        axis=1,
    )

    recall_fdr_summary = recall_significance_summary.copy()

    # Preserve the V3 correction family. The three gender tests form a separate family.
    gender = recall_fdr_summary["attribute"].eq("contributor_gender")
    recall_fdr_summary["fdr_family"] = np.where(gender, "gender", "rfc_v3")
    recall_fdr_summary["p_value_fdr"] = np.nan
    recall_fdr_summary["significant_fdr"] = pd.Series(
        pd.NA, index=recall_fdr_summary.index, dtype="boolean"
    )
    for family in (gender, ~gender):
        valid = family & recall_fdr_summary["p_value"].notna()
        if valid.any():
            rejected, adjusted, _, _ = multipletests(
                recall_fdr_summary.loc[valid, "p_value"],
                alpha=FDR_ALPHA,
                method="fdr_bh",
            )
            recall_fdr_summary.loc[valid, "p_value_fdr"] = adjusted
            recall_fdr_summary.loc[valid, "significant_fdr"] = rejected
    recall_fdr_summary["test_status"] = np.select(
        [
            recall_fdr_summary[["support_a", "support_b"]].min(axis=1).eq(0),
            recall_fdr_summary[["positives_a", "positives_b"]].min(axis=1).eq(0),
            recall_fdr_summary["p_value"].isna(),
        ],
        ["Missing group", "No positives in a group", "Undefined standard error"],
        default="Evaluated",
    )

    fairness_statistical_summary = recall_fdr_summary.copy()

    fairness_statistical_summary["recall_gap_pp"] = (
        fairness_statistical_summary["recall_difference"] * 100
    )

    fairness_statistical_summary["ci_lower_pp"] = (
        fairness_statistical_summary["ci_lower"] * 100
    )

    fairness_statistical_summary["ci_upper_pp"] = (
        fairness_statistical_summary["ci_upper"] * 100
    )

    fairness_statistical_summary = fairness_statistical_summary[
        [
            "top_pct",
            "attribute",
            "group_a",
            "group_b",
            "support_a",
            "support_b",
            "positives_a",
            "positives_b",
            "recall_a",
            "recall_b",
            "recall_gap_pp",
            "ci_lower_pp",
            "ci_upper_pp",
            "p_value",
            "fdr_family",
            "test_status",
            "p_value_fdr",
            "significant_fdr",
        ]
    ]

    statistical_findings_overview = (
        fairness_statistical_summary.groupby("top_pct")
        .agg(
            comparisons=("significant_fdr", "size"),
            significant_comparisons=("significant_fdr", "sum"),
        )
        .reset_index()
    )

    fairness_governance_summary = supported_fairness_disparities.copy()

    recall_findings = (
        fairness_statistical_summary.dropna(subset=["p_value"])
        .groupby(["top_pct", "attribute"])
        .agg(
            recall_comparisons=("significant_fdr", "size"),
            significant_recall_comparisons=("significant_fdr", "sum"),
        )
        .reset_index()
    )

    fairness_governance_summary = fairness_governance_summary.merge(
        recall_findings,
        on=["top_pct", "attribute"],
        how="left",
    )

    fairness_governance_summary = fairness_governance_summary[
        [
            "top_pct",
            "attribute",
            "group_count",
            "min_group_support",
            "sufficient_groups",
            "demographic_parity_difference",
            "demographic_parity_ratio",
            "tpr_gap",
            "fpr_gap",
            "equality_of_odds_gap",
            "predictive_parity_gap",
            "fnr_gap",
            "tnr_gap",
            "exceeds_eo_tolerance",
            "recall_comparisons",
            "significant_recall_comparisons",
        ]
    ]

    fairness_governance_overview = (
        fairness_governance_summary.groupby("top_pct")
        .agg(
            attributes_assessed=("attribute", "size"),
            attributes_exceeding_eo_tolerance=("exceeds_eo_tolerance", "sum"),
            max_equality_of_odds_gap=("equality_of_odds_gap", "max"),
            significant_recall_comparisons=("significant_recall_comparisons", "sum"),
        )
        .reset_index()
    )

    governance_findings = fairness_governance_summary[
        [
            "top_pct",
            "attribute",
            "group_count",
            "min_group_support",
            "sufficient_groups",
            "equality_of_odds_gap",
            "exceeds_eo_tolerance",
            "recall_comparisons",
            "significant_recall_comparisons",
        ]
    ].copy()

    governance_findings["eo_finding"] = np.select(
        [
            ~governance_findings["sufficient_groups"],
            governance_findings["exceeds_eo_tolerance"]
            .eq(True)
            .fillna(False)
            .to_numpy(dtype=bool),
        ],
        [
            "Insufficient group or outcome support",
            "Exceeds study reference tolerance",
        ],
        default="Within study reference tolerance",
    )

    governance_findings["statistical_finding"] = np.select(
        [
            governance_findings["recall_comparisons"].isna(),
            governance_findings["significant_recall_comparisons"]
            .gt(0)
            .fillna(False)
            .to_numpy(dtype=bool),
        ],
        [
            "No predefined recall comparison assessed",
            "FDR-significant recall difference identified",
        ],
        default="No FDR-significant recall difference identified",
    )

    # Avoid describing a missing comparison as evidence of no difference.
    unavailable = fairness_statistical_summary.loc[
        gender & fairness_statistical_summary["p_value"].isna(), "top_pct"
    ]
    governance_findings.loc[
        governance_findings["attribute"].eq("contributor_gender")
        & governance_findings["top_pct"].isin(unavailable),
        "statistical_finding",
    ] = "Gender recall comparison unavailable. See gender_statistical_findings.csv."
    governance_findings = governance_findings.sort_values(
        ["top_pct", "attribute"]
    ).reset_index(drop=True)

    # Preserve V3 class-support sensitivity and product-level diagnostics.

    df = fairness_predictions.copy()

    df = df[
        df["adult_age_min"].between(0, 24) | df["adult_age_min"].between(45, 54)
    ].copy()

    df["age_group"] = df["adult_age_min"].apply(
        lambda x: "0-24" if x <= 24 else "45-54"
    )

    comparison = (
        df.groupby("age_group")
        .agg(
            policies=("target", "size"),
            positive_count=("target", "sum"),
            observed_rate=("target", "mean"),
            mean_probability=("probability", "mean"),
            median_probability=("probability", "median"),
            p75_probability=("probability", lambda x: x.quantile(0.75)),
            p90_probability=("probability", lambda x: x.quantile(0.90)),
        )
        .reset_index()
    )

    ATTRIBUTES = [
        "policy_extras_product_rank",
        "policy_hospital_product_rank",
        "contributor_gender",
        "policy_family_type",
        "policy_is_mbr_type_cvr_type",
        "policy_is_hosp_prod_market_seg",
    ]

    df = fairness_metrics_summary.copy()
    df = df[df["attribute"].isin(ATTRIBUTES)].copy()

    df["negative_count"] = df["policy_count"] - df["positive_count"]

    results = []

    for min_support in [50, 100, 200]:
        for (top_pct, attribute), group in df.groupby(["top_pct", "attribute"]):
            eligible = group[
                (group["positive_count"] >= min_support)
                & (group["negative_count"] >= min_support)
            ]

            if len(eligible) < 2:
                continue

            tpr_gap = eligible["tpr"].max() - eligible["tpr"].min()
            fpr_gap = eligible["fpr"].max() - eligible["fpr"].min()

            results.append(
                {
                    "min_class_support": min_support,
                    "top_pct": top_pct,
                    "attribute": attribute,
                    "group_count": len(eligible),
                    "tpr_gap": tpr_gap,
                    "fpr_gap": fpr_gap,
                    "equality_of_odds_gap": max(tpr_gap, fpr_gap),
                    "exceeds_eo_tolerance": max(tpr_gap, fpr_gap) > 0.100,
                }
            )

    eo_support_comparison = (
        pd.DataFrame(results).sort_values(["attribute", "top_pct", "min_class_support"])
        if results
        else pd.DataFrame(
            columns=[
                "attribute",
                "top_pct",
                "min_class_support",
                "equality_of_odds_gap",
            ]
        )
    )

    MIN_CLASS_SUPPORT = 200
    TOP_PCT = 10

    attributes = [
        "policy_extras_product_rank",
        "policy_hospital_product_rank",
        "contributor_gender",
        "policy_family_type",
        "policy_is_mbr_type_cvr_type",
        "policy_is_hosp_prod_market_seg",
    ]

    df = fairness_metrics_summary[
        (fairness_metrics_summary["top_pct"] == TOP_PCT)
        & (fairness_metrics_summary["attribute"].isin(attributes))
    ].copy()

    df["negative_count"] = df["policy_count"] - df["positive_count"]

    df = df[
        (df["positive_count"] >= MIN_CLASS_SUPPORT)
        & (df["negative_count"] >= MIN_CLASS_SUPPORT)
    ]

    results = []

    for attribute, group in df.groupby("attribute"):
        if len(group) < 2:
            continue

        # Identify the groups defining the maximum TPR disparity.
        for label, idx in [
            ("Highest TPR", group["tpr"].idxmax()),
            ("Lowest TPR", group["tpr"].idxmin()),
        ]:
            row = group.loc[idx]

            results.append(
                {
                    "attribute": attribute,
                    "comparison": label,
                    "group": row["group"],
                    "policy_count": row["policy_count"],
                    "positive_count": row["positive_count"],
                    "observed_rate": (row["positive_count"] / row["policy_count"]),
                    "tpr": row["tpr"],
                    "fpr": row["fpr"],
                    "precision": row["precision"],
                    "selection_rate": row["selection_rate"],
                }
            )

    eo_driver_summary = pd.DataFrame(results)

    df = fairness_predictions[
        fairness_predictions["policy_family_type"].isin(["Single Parent", "Single"])
    ].copy()

    family_probability_comparison = (
        df.groupby("policy_family_type")
        .agg(
            policies=("target", "size"),
            positive_count=("target", "sum"),
            observed_rate=("target", "mean"),
            mean_probability=("probability", "mean"),
            median_probability=("probability", "median"),
            p75_probability=("probability", lambda x: x.quantile(0.75)),
            p90_probability=("probability", lambda x: x.quantile(0.90)),
        )
        .reset_index()
    )

    family_probability_comparison["calibration_gap"] = (
        family_probability_comparison["mean_probability"]
        - family_probability_comparison["observed_rate"]
    )

    df = fairness_predictions[
        fairness_predictions["policy_is_hosp_prod_market_seg"].isin(["FA", "C2"])
    ].copy()

    hospital_segment_calibration = (
        df.groupby("policy_is_hosp_prod_market_seg")
        .agg(
            policies=("target", "size"),
            positive_count=("target", "sum"),
            observed_rate=("target", "mean"),
            mean_probability=("probability", "mean"),
            median_probability=("probability", "median"),
            p75_probability=("probability", lambda x: x.quantile(0.75)),
            p90_probability=("probability", lambda x: x.quantile(0.90)),
        )
        .reset_index()
    )

    hospital_segment_calibration["calibration_gap"] = (
        hospital_segment_calibration["mean_probability"]
        - hospital_segment_calibration["observed_rate"]
    )

    GROUPS = ["Domestic Hospital, Domestic Extras", "Ambulance Only"]

    df = fairness_predictions[
        fairness_predictions["policy_is_mbr_type_cvr_type"].isin(GROUPS)
    ].copy()

    cover_type_calibration = (
        df.groupby("policy_is_mbr_type_cvr_type")
        .agg(
            policies=("target", "size"),
            positive_count=("target", "sum"),
            observed_rate=("target", "mean"),
            mean_probability=("probability", "mean"),
            median_probability=("probability", "median"),
            p75_probability=("probability", lambda x: x.quantile(0.75)),
            p90_probability=("probability", lambda x: x.quantile(0.90)),
        )
        .reset_index()
    )

    cover_type_calibration["calibration_gap"] = (
        cover_type_calibration["mean_probability"]
        - cover_type_calibration["observed_rate"]
    )

    evaluation_artifacts = {
        "population_profile": fairness_population_summary,
        "observed_outcomes": fairness_outcome_summary,
        "group_performance": fairness_performance_summary,
        "group_fairness_metrics": fairness_metrics_summary,
        "fairness_disparities": fairness_disparity_summary,
        "supported_fairness_disparities": supported_fairness_disparities,
        "statistical_findings": fairness_statistical_summary,
        "gender_statistical_findings": fairness_statistical_summary.loc[gender].copy(),
        "governance_overview": fairness_governance_overview,
        "governance_summary": fairness_governance_summary,
        "governance_findings": governance_findings,
    }

    evaluation_artifacts.update(
        undefined_metrics=undefined_metrics,
        statistical_overview=statistical_findings_overview,
        age_comparison=comparison,
        eo_support=eo_support_comparison,
        eo_drivers=eo_driver_summary,
        family_probability=family_probability_comparison,
        hospital_segment=hospital_segment_calibration,
        cover_type=cover_type_calibration,
    )
    return evaluation_artifacts, fairness_selection_df


def prepare_study(spark, model, table: str, version: str, gender_column: str) -> tuple:
    """Validate the enriched Test cohort against the registered Stage 1 split.

    Args:
        spark: Databricks Spark session.
        model: RFC BupaModel metadata.
        table: Gender-enriched Test table.
        version: Explicit uncalibrated Unity Catalog version.
        gender_column: Contributor gender field in the enriched table.
    Returns:
        Frozen predictor, aligned Spark population and reproducible study metadata.
    """
    import mlflow
    from pyspark.sql import functions as F
    from BupaML.ml.fairness import generate_fairness_report
    from BupaML.ml.fairness_visualisation import plot_all_categories

    # Fail before scoring if the installed framework cannot accept the supplied dev2 arguments.
    inspect.signature(generate_fairness_report).bind(
        results_df=None, sensitive_features=FAIRNESS_ATTRIBUTES
    )
    inspect.signature(plot_all_categories).bind(
        detailed_df=None,
        aggregate_df=None,
        min_group_size=MIN_GROUP_SUPPORT,
        output_file=None,
    )
    mlflow.set_registry_uri("databricks-uc")
    name = model.model_location + "_uncalibrated"
    registered = mlflow.tracking.MlflowClient().get_model_version(name, version)
    run = mlflow.get_run(registered.run_id)
    uri = f"models:/{name}/{version}"
    batch = run.data.tags.get("batch_process_id")
    if not batch or run.info.status != "FINISHED":
        raise ValueError("Check the Stage 1 run status and batch_process_id tag.")
    base = mlflow.artifacts.load_dict(
        f"runs:/{registered.run_id}/lineage/source_tables.json"
    )["test"]
    frozen = mlflow.pyfunc.load_model(uri)
    features = frozen.metadata.get_input_schema().input_names()
    if len(set(features)) != 140 or {
        gender_column,
        "contributor_gender",
        "target",
        "policy_id",
    }.intersection(features):
        raise ValueError(
            "Unexpected Stage 1 input contract. Check the 140 inputs and exclusions."
        )
    df = spark.table(table)
    if gender_column not in df.columns or gender_column in {
        "policy_id",
        "target",
        "effective_dttm",
    }:
        raise ValueError(
            "Set gender_column to the contributor gender field in the enriched table."
        )
    df = df.withColumn("contributor_gender", F.col(gender_column))
    # Some Test exports retain the policy prefix on the lifestage field.
    if (
        "lifestage_segment" not in df.columns
        and "policy_lifestage_segment" in df.columns
    ):
        df = df.withColumn("lifestage_segment", F.col("policy_lifestage_segment"))
    keys = ["policy_id", "effective_dttm", "target"]
    columns = list(dict.fromkeys(keys + features + FAIRNESS_ATTRIBUTES))
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing fairness Test columns: {sorted(missing)}")
    # Equal counts alone cannot detect replaced policies or changes to targets.
    original = spark.table(base).select(*keys)
    enriched = df.select(*keys)
    counts = enriched.agg(
        F.count("*"),
        F.countDistinct("policy_id"),
        F.count("effective_dttm"),
        F.count(F.when(F.col("target").isin(0, 1), 1)),
        F.countDistinct("target"),
    ).first()
    n = counts[0]
    if not 0 < n <= 1_000_000 or tuple(counts) != (n, n, n, n, 2):
        raise ValueError(
            f"Check unique Test policies, dates, binary outcomes and dev2 row limit: {counts}"
        )
    if original.exceptAll(enriched).take(1) or enriched.exceptAll(original).take(1):
        raise ValueError(
            "Gender enrichment changed the held-out policies, dates or labels."
        )
    metadata = dict(
        model_uri=uri,
        registered_name=name,
        model_version=version,
        training_run_id=registered.run_id,
        experiment_id=run.info.experiment_id,
        batch_process_id=batch,
        use_case=model.use_case_name,
        test_table=table,
        original_test_table=base,
        gender_column=gender_column,
        rows=n,
    )
    if (
        not df.select("contributor_gender")
        .filter(~F.lower(F.trim(F.col("contributor_gender"))).isin("", "unknown"))
        .take(1)
    ):
        raise ValueError(
            "No known contributor gender values. Check the enrichment join."
        )
    return frozen, df.select(*columns), metadata


def score_test(frozen, frame, expected_rows: int, batches: int = 10) -> pd.DataFrame:
    """Score the holdout in deterministic batches without fitting or modifying the model.

    Args:
        frozen: Registered Stage 1 PyFunc.
        frame: Enriched Test rows with all signature columns.
        expected_rows: Reconciled policy count.
        batches: Number of bounded driver collections.
    Returns:
        Policy, outcome, audit groups and sampling-corrected Stage 1 probability.
    """
    from pyspark.sql import functions as F
    from mlflow.types import DataType

    if batches < 1:
        raise ValueError("scoring_batches must be positive.")

    schema = frozen.metadata.get_input_schema()
    parts = []
    bucket = F.pmod(F.xxhash64("policy_id", F.lit(42)), F.lit(batches))
    for index in range(batches):
        pdf = frame.where(bucket == index).toPandas()
        if pdf.empty:
            continue
        # Convert numeric flags only in the inference copy. Preserve original group labels.
        inputs = pdf[schema.input_names()].copy()
        for spec in schema.inputs:
            if spec.type == DataType.double:
                values = inputs[spec.name]
                if not pd.api.types.is_numeric_dtype(values):
                    values = values.replace(
                        {r"^\s*[Yy]\s*$": "1", r"^\s*[Nn]\s*$": "0"}, regex=True
                    )
                inputs[spec.name] = pd.to_numeric(values, errors="raise").astype(
                    "float64"
                )
        result = pdf[FAIRNESS_COLUMNS].copy()
        result["probability"] = frozen.predict(inputs)["stage1_probability"].to_numpy(
            dtype=float
        )
        parts.append(result)
        print(f"Test batch {index+1}/{batches} | {len(result):,} policies")
    scores = pd.concat(parts, ignore_index=True)
    if (
        len(scores) != expected_rows
        or not scores.policy_id.is_unique
        or not scores.probability.between(0, 1).all()
    ):
        raise ValueError(
            "Incomplete Test predictions or invalid Stage 1 probabilities."
        )
    return scores


def write_framework_reports(selected: pd.DataFrame, meta: dict, folder: Path) -> None:
    """Produce one BupaML report per RFC capacity scenario.

    Args:
        selected: Group labels and binary flags from the V3 ranking.
        meta: Registered identity and original training batch.
        folder: Temporary MLflow staging directory for aggregate artifacts.
    """
    from BupaML.ml.fairness import generate_fairness_report
    from BupaML.ml.fairness_visualisation import plot_all_categories
    import json

    # BupaML drops any row with a missing sensitive feature. Keep missingness visible.
    data = (
        selected[FAIRNESS_ATTRIBUTES].astype("string").fillna("Missing").astype(object)
    )
    data["y_true"] = selected.target.astype(int)
    data["model_name"] = meta["registered_name"].split(".")[-1]
    for field in ["model_version", "batch_process_id", "use_case"]:
        data[field] = meta[field]
    for pct in TOP_N_PERCENTAGES:
        data["y_pred"] = selected[f"selected_top_{pct}pct"].astype(int)
        report = generate_fairness_report(
            results_df=data.copy(), sensitive_features=FAIRNESS_ATTRIBUTES
        )
        if report.metadata["samples_dropped"] or report.metadata[
            "total_samples"
        ] != len(selected):
            raise ValueError(f"BupaML cohort changed for top {pct}%.")
        dest = folder / f"top_{pct}"
        dest.mkdir(parents=True, exist_ok=True)
        report.detailed.to_csv(dest / "detailed.csv", index=False)
        report.aggregate.to_csv(dest / "aggregate.csv", index=False)
        evidence = dict(
            report.metadata,
            top_pct=pct,
            selected=int(data.y_pred.sum()),
            tie_break="policy_id ascending",
        )
        (dest / "metadata.json").write_text(
            json.dumps(evidence, default=str, indent=2), encoding="utf-8"
        )
        html = dest / f"RFC_top_{pct}_fairness.html"
        plot_all_categories(
            detailed_df=report.detailed,
            aggregate_df=report.aggregate,
            min_group_size=MIN_GROUP_SUPPORT,
            output_file=str(html),
        )
        # Keep presentation charts usable without external network access.
        from plotly.offline import get_plotlyjs
        import re

        content = html.read_text(encoding="utf-8")
        content = re.sub(
            r'<script\b[^>]*src="https://cdn\.plot\.ly/[^"]+"[^>]*>\s*</script>',
            "",
            content,
        )
        content = content.replace(
            "</head>", "<script>" + get_plotlyjs() + "</script></head>", 1
        )
        html.write_text(
            content.replace(
                "<h1>Fairness Analysis",
                f"<h1>RFC Stage 1 | Top {pct}% | Fairness Analysis",
                1,
            ),
            encoding="utf-8",
        )


fairness_metric_columns = {
    "demographic_parity_difference": "dp_diff",
    "demographic_parity_ratio": "dp_ratio",
    "tpr_gap": "fairness_eod_tpr_gap",
    "fpr_gap": "fairness_eod_fpr_gap",
    "equality_of_odds_gap": "eod_diff_builtin",
    "predictive_parity_gap": "predictive_parity_precision_gap",
    "fnr_gap": "fnr_gap",
    "tnr_gap": "tnr_gap",
    "min_group_support": "fairness_min_group_support",
}


def publish_fairness(artifacts: dict, selected: pd.DataFrame, meta: dict) -> str:
    """Log aggregate evidence to a separate run in the original training experiment.

    Args:
        artifacts: V3 summary tables without policy identifiers.
        selected: In-memory decisions used to generate the framework reports.
        meta: Lineage resolved from the registered version.
    Returns:
        Fairness evaluation run ID.
    """
    import mlflow
    import fairlearn

    if mlflow.active_run():
        raise RuntimeError("Finish the active run before publishing fairness evidence.")
    with mlflow.start_run(
        experiment_id=meta["experiment_id"], run_name="RFC_Stage1_Fairness_Evaluation"
    ) as run:
        mlflow.set_tags(
            dict(
                rfc_training_run_id=meta["training_run_id"],
                rfc_registered_model_name=meta["registered_name"],
                rfc_registered_model_version=meta["model_version"],
                rfc_fairness_framework="BupaML + Fairlearn",
                batch_process_id=meta["batch_process_id"],
            )
        )
        mlflow.log_params(
            dict(
                meta,
                selection_scenarios="5,10,20",
                min_group_support=MIN_GROUP_SUPPORT,
                eo_reference_tolerance=EQUALIZED_ODDS_TOLERANCE,
                confidence_level=CONFIDENCE_LEVEL,
                fdr_alpha=FDR_ALPHA,
                fairlearn_version=fairlearn.__version__,
                score_column="stage1_probability",
            )
        )
        mlflow.log_metric("assessment_policy_count", len(selected))
        # Retain the existing V3 metric names for cross-run comparisons.
        metrics = {}
        for row in artifacts["supported_fairness_disparities"].to_dict("records"):
            prefix = f"top_{row['top_pct']}_{row['attribute']}"
            for column, label in fairness_metric_columns.items():
                if pd.notna(row[column]):
                    metrics[f"{prefix}_{label}"] = float(row[column])
            if pd.notna(row["demographic_parity_difference"]):
                metrics[f"{prefix}_parity_selection_gap"] = float(
                    row["demographic_parity_difference"]
                )
        for row in artifacts["governance_overview"].to_dict("records"):
            for col in [
                "max_equality_of_odds_gap",
                "attributes_exceeding_eo_tolerance",
                "significant_recall_comparisons",
            ]:
                if pd.notna(row[col]):
                    key = "max_eo_gap" if col == "max_equality_of_odds_gap" else col
                    metrics[f"top_{row['top_pct']}_{key}"] = float(row[col])
        mlflow.log_metrics(metrics)
        for (pct, attr), group in artifacts["group_fairness_metrics"].groupby(
            ["top_pct", "attribute"]
        ):
            mlflow.log_table(
                group, artifact_file=f"fairness/by_group/top_{pct}_{attr}.json"
            )
        mlflow.log_table(
            artifacts["group_performance"],
            artifact_file="fairness/threshold_independent.json",
        )
        # Persist only group statistics. Policy-level decisions remain on the driver.
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name, table in artifacts.items():
                if "policy_id" in table:
                    raise ValueError(
                        "Policy identifiers must stay outside aggregate artifacts."
                    )
                table.to_csv(folder / f"{name}.csv", index=False)
            write_framework_reports(selected, meta, folder / "bupaml")
            mlflow.log_artifacts(tmp, artifact_path="fairness")
        return run.info.run_id
