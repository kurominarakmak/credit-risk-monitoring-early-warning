"""Point-in-time-safe loan-month features and forward 12-month labels."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from .layout import FEATURE_CATEGORICAL, FEATURE_NUMERIC, MACRO_FEATURE_NUMERIC, TARGET_COLUMN


def build_feature_panel(
    origination_parquet: str | Path,
    performance_parquet: str | Path,
    output_path: str | Path,
) -> dict[str, object]:
    """Create monthly features and censored forward labels without outcome leakage.

    The outcome uses the next 12 reporting periods. A row becomes usable for a
    simulated update only at the end of the 13th month after its snapshot, which
    allows for one month of reporting delay plus the full outcome horizon.
    """
    orig = pl.scan_parquet(origination_parquet)
    perf = pl.scan_parquet(performance_parquet)
    base = (
        perf.join(orig, on="loan_id", how="left", validate="m:1")
        .with_columns(
            pl.col("report_month").dt.offset_by("2mo").dt.offset_by("-1d").alias("decision_date"),
            pl.col("report_month")
            .dt.offset_by("14mo")
            .dt.offset_by("-1d")
            .alias("outcome_available_date"),
        )
    )

    lag_exprs: list[pl.Expr] = []
    for lag in range(1, 7):
        lag_exprs.extend(
            [
                pl.col("delinq_bucket")
                .shift(lag)
                .over("loan_id", order_by="report_month")
                .alias(f"_lag_dpd_{lag}"),
                pl.col("report_month")
                .shift(lag)
                .over("loan_id", order_by="report_month")
                .alias(f"_lag_month_{lag}"),
            ]
        )
    future_exprs: list[pl.Expr] = []
    for offset in range(1, 13):
        future_exprs.extend(
            [
                pl.col("report_month")
                .shift(-offset)
                .over("loan_id", order_by="report_month")
                .alias(f"_future_month_{offset}"),
                pl.col("delinq_bucket")
                .shift(-offset)
                .over("loan_id", order_by="report_month")
                .alias(f"_future_bucket_{offset}"),
                pl.col("delinq_status")
                .shift(-offset)
                .over("loan_id", order_by="report_month")
                .alias(f"_future_status_{offset}"),
                pl.col("zero_balance_code")
                .shift(-offset)
                .over("loan_id", order_by="report_month")
                .alias(f"_future_zero_{offset}"),
            ]
        )

    expected_month = {
        i: pl.col(f"_future_month_{i}") == pl.col("report_month").dt.offset_by(f"{i}mo")
        for i in range(1, 13)
    }
    expected_lag_month = {
        i: pl.col(f"_lag_month_{i}") == pl.col("report_month").dt.offset_by(f"-{i}mo")
        for i in range(1, 7)
    }

    panel = base.with_columns(lag_exprs + future_exprs).with_columns(
        pl.max_horizontal(
            [pl.when(expected_lag_month[i]).then(pl.col(f"_lag_dpd_{i}")) for i in range(1, 7)]
        )
        .fill_null(0)
        .cast(pl.Int8)
        .alias("max_delinq_bucket_prev_6m"),
        pl.sum_horizontal(
            [
                pl.when(expected_lag_month[i] & (pl.col(f"_lag_dpd_{i}") >= 1))
                .then(1)
                .otherwise(0)
                for i in range(1, 7)
            ]
        )
        .cast(pl.Int8)
        .alias("months_30plus_prev_6m"),
        pl.all_horizontal(
            [
                pl.col(f"_future_month_{i}")
                == pl.col("report_month").dt.offset_by(f"{i}mo")
                for i in range(1, 13)
            ]
        )
        .fill_null(False)
        .alias("_complete_12m_horizon"),
        pl.min_horizontal(
            [
                pl.when(
                    expected_month[i]
                    & (
                        (pl.col(f"_future_bucket_{i}") >= 3)
                        | (pl.col(f"_future_status_{i}") == "RA")
                        | pl.col(f"_future_zero_{i}").is_in(["02", "03", "09"])
                    )
                )
                .then(i)
                .otherwise(99)
                for i in range(1, 13)
            ]
        ).alias("_first_credit_event_month"),
        pl.min_horizontal(
            [
                pl.when(
                    expected_month[i]
                    & (
                        (pl.col(f"_future_bucket_{i}") >= 3)
                        | (pl.col(f"_future_status_{i}") == "RA")
                        | pl.col(f"_future_zero_{i}").is_in(["02", "03", "09"])
                    )
                )
                .then(pl.col(f"_future_month_{i}"))
                for i in range(1, 13)
            ]
        ).alias("_first_credit_event_date"),
        pl.min_horizontal(
            [
                pl.when(expected_month[i] & pl.col(f"_future_zero_{i}").is_in(["15", "16", "96"]))
                .then(i)
                .otherwise(99)
                for i in range(1, 13)
            ]
        ).alias("_first_censor_month"),
        pl.min_horizontal(
            [
                pl.when(expected_month[i] & (pl.col(f"_future_zero_{i}") == "01"))
                .then(i)
                .otherwise(99)
                for i in range(1, 13)
            ]
        ).alias("_first_payoff_month"),
    )

    event_month = pl.col("_first_credit_event_month")
    censor_month = pl.col("_first_censor_month")
    payoff_month = pl.col("_first_payoff_month")
    label = (
        pl.when((event_month <= 12) & (event_month <= censor_month) & (event_month <= payoff_month))
        .then(1)
        .when((payoff_month <= 12) & (payoff_month < event_month) & (payoff_month < censor_month))
        .then(0)
        .when((censor_month <= 12) & (censor_month < event_month))
        .then(None)
        .when(pl.col("_complete_12m_horizon"))
        .then(0)
        .otherwise(None)
        .cast(pl.Int8)
        .alias(TARGET_COLUMN)
    )

    keep = [
        "loan_id",
        "report_month",
        "decision_date",
        "outcome_available_date",
        "origination_vintage",
        "current_upb",
        "delinq_status",
        "delinq_bucket",
        "loan_age_months",
        "remaining_months",
        "current_rate",
        "actual_loss_outcome_only",
        "zero_balance_removal_upb_outcome_only",
        "disaster_delinquency_flag",
        "borrower_assistance_plan",
        "interest_bearing_upb",
        "fico_at_origination",
        "original_dti",
        "original_cltv",
        "original_ltv",
        "original_upb",
        "original_rate",
        "original_term_months",
        "mortgage_insurance_pct",
        "number_of_units",
        "number_of_borrowers",
        "first_time_homebuyer",
        "occupancy_status",
        "channel",
        "amortization_type",
        "property_state",
        "property_type",
        "loan_purpose",
        "interest_only_flag",
        "property_valuation_method",
        "zero_balance_code",
        "zero_balance_effective_month",
        "last_paid_month",
        "modification_flag",
        "max_delinq_bucket_prev_6m",
        "months_30plus_prev_6m",
    ]
    result = panel.with_columns(label).with_columns(
        pl.when(pl.col(TARGET_COLUMN) == 1)
        .then(pl.col("_first_credit_event_date"))
        .otherwise(None)
        .alias("target_event_month"),
        pl.when(pl.col(TARGET_COLUMN) == 1)
        .then(pl.col("_first_credit_event_month").cast(pl.Int8))
        .otherwise(None)
        .alias("target_event_horizon_months"),
    ).select(keep + [TARGET_COLUMN, "target_event_month", "target_event_horizon_months"])

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.sink_parquet(output, compression="zstd", maintain_order=True)
    summary = pl.scan_parquet(output).select(
        pl.len().alias("loan_month_rows"),
        pl.col(TARGET_COLUMN).is_not_null().sum().alias("mature_label_rows"),
        pl.col(TARGET_COLUMN).sum().alias("positive_labels"),
        pl.col("loan_id").n_unique().alias("unique_loans"),
        pl.col("report_month").min().alias("first_report_month"),
        pl.col("report_month").max().alias("last_report_month"),
    ).collect(engine="streaming").row(0, named=True)
    return {**summary, "panel_parquet": str(output)}


def load_feature_panel(path: str | Path) -> pl.LazyFrame:
    return pl.scan_parquet(path)


def model_sample(
    path: str | Path,
    month: int = 6,
    *,
    macro_path: str | Path | None = None,
    include_macro: bool = False,
) -> pl.DataFrame:
    """Return one June snapshot per loan-year with an observed, eligible target."""
    selected = (
        load_feature_panel(path)
        .filter(
            (pl.col("report_month").dt.month() == month)
            & pl.col(TARGET_COLUMN).is_not_null()
            & pl.col("delinq_bucket").is_between(0, 2)
            & (pl.col("current_upb") > 0)
        )
        .select(
            "loan_id",
            "report_month",
            "decision_date",
            "outcome_available_date",
            "target_event_month",
            "target_event_horizon_months",
            *FEATURE_NUMERIC,
            *FEATURE_CATEGORICAL,
            TARGET_COLUMN,
        )
    )
    if include_macro:
        if macro_path is None:
            raise ValueError("macro_path is required when include_macro=True")
        macro = pl.scan_parquet(macro_path)
        selected = (
            selected.with_columns(pl.col("report_month").dt.year().cast(pl.Int32).alias("_report_year"))
            .join(macro, left_on="_report_year", right_on="report_year", how="left", validate="m:1")
            .drop("_report_year")
        )
        selected = selected.select(
            "loan_id",
            "report_month",
            "decision_date",
            "outcome_available_date",
            "target_event_month",
            "target_event_horizon_months",
            *FEATURE_NUMERIC,
            *FEATURE_CATEGORICAL,
            *MACRO_FEATURE_NUMERIC,
            TARGET_COLUMN,
        )
    return selected.collect(engine="streaming")


def active_snapshot(
    path: str | Path,
    report_year: int,
    month: int,
    *,
    macro_path: str | Path | None = None,
    include_macro: bool = False,
) -> pl.DataFrame:
    """Return the current eligible active population without requiring mature labels."""
    snapshot_date = pl.date(pl.lit(report_year), pl.lit(month), pl.lit(1))
    selected = (
        load_feature_panel(path)
        .filter(
            (pl.col("report_month") == snapshot_date)
            & pl.col("delinq_bucket").is_between(0, 2)
            & (pl.col("current_upb") > 0)
        )
        .select(
            "loan_id",
            "report_month",
            "decision_date",
            *FEATURE_NUMERIC,
            *FEATURE_CATEGORICAL,
        )
    )
    if include_macro:
        if macro_path is None:
            raise ValueError("macro_path is required when include_macro=True")
        macro = pl.scan_parquet(macro_path)
        selected = (
            selected.with_columns(pl.col("report_month").dt.year().cast(pl.Int32).alias("_report_year"))
            .join(macro, left_on="_report_year", right_on="report_year", how="left", validate="m:1")
            .drop("_report_year")
            .select(
                "loan_id",
                "report_month",
                "decision_date",
                *FEATURE_NUMERIC,
                *FEATURE_CATEGORICAL,
                *MACRO_FEATURE_NUMERIC,
            )
        )
    return selected.collect(engine="streaming")
