"""Lazy parsers and normalized Parquet ingestion for annual SFLLD samples."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from .layout import ORIGINATION_COLUMNS, PERFORMANCE_COLUMNS


@dataclass(frozen=True)
class VintageFiles:
    year: int
    origination: Path
    performance: Path


def discover_vintages(input_dir: str | Path) -> list[VintageFiles]:
    """Find matched sample origination/performance files under a local directory."""
    root = Path(input_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Input directory does not exist: {root}")

    files: list[VintageFiles] = []
    for orig in sorted(root.rglob("sample_orig_*.txt")):
        match = re.fullmatch(r"sample_orig_(\d{4})\.txt", orig.name)
        if not match:
            continue
        year = int(match.group(1))
        perf = orig.with_name(f"sample_perf_{year}.txt")
        if not perf.is_file():
            raise FileNotFoundError(f"Missing matching performance file for {orig}")
        files.append(VintageFiles(year, orig, perf))

    if not files:
        raise FileNotFoundError(
            f"No matched sample_orig_YYYY.txt/sample_perf_YYYY.txt files found under {root}"
        )
    return files


def scan_fixed_file(path: str | Path, columns: list[str]) -> pl.LazyFrame:
    """Scan headerless pipe-delimited data as strings; type it explicitly downstream."""
    return pl.scan_csv(
        Path(path),
        separator="|",
        has_header=False,
        new_columns=columns,
        infer_schema=False,
        null_values=[""],
        quote_char=None,
        ignore_errors=False,
        truncate_ragged_lines=False,
        encoding="utf8-lossy",
    )


def _month_date(column: str) -> pl.Expr:
    raw = pl.col(column).cast(pl.String).str.strip_chars()
    year = raw.str.slice(0, 4).cast(pl.Int32, strict=False)
    month = raw.str.slice(4, 2).cast(pl.Int32, strict=False)
    return pl.when(year.is_not_null() & month.is_between(1, 12)).then(
        pl.date(year, month, pl.lit(1))
    ).otherwise(None)


def normalized_origination(path: str | Path, vintage_year: int) -> pl.LazyFrame:
    raw = scan_fixed_file(path, ORIGINATION_COLUMNS)

    def number(source: str, target: str, dtype: pl.DataType, missing: tuple[int, ...] = ()) -> pl.Expr:
        value = pl.col(source).cast(pl.Float64, strict=False)
        if missing:
            value = pl.when(value.is_in([float(item) for item in missing])).then(None).otherwise(value)
        return value.cast(dtype, strict=False).alias(target)

    return raw.select(
        pl.col("Loan Identifier").cast(pl.String).str.strip_chars().alias("loan_id"),
        number("Classic FICO®", "fico_at_origination", pl.Int16, (9999,)),
        number("VantageScore® 4.0", "vantage_score_at_origination", pl.Int16, (9999,)),
        _month_date("First Payment Date").alias("first_payment_month"),
        _month_date("Maturity Date").alias("maturity_month"),
        number("Mortgage Insurance Percentage (MI %)", "mortgage_insurance_pct", pl.Float32),
        number("Number of Units", "number_of_units", pl.Int8),
        pl.col("Occupancy Status").alias("occupancy_status"),
        number("Original Combined Loan-to-Value (CLTV)", "original_cltv", pl.Float32, (999,)),
        number("Original Debt-to-Income (DTI) Ratio", "original_dti", pl.Float32, (999,)),
        number("Original UPB", "original_upb", pl.Float64),
        number("Original Loan-to-Value (LTV)", "original_ltv", pl.Float32, (999,)),
        number("Original Interest Rate", "original_rate", pl.Float32),
        pl.col("First Time Homebuyer Indicator").alias("first_time_homebuyer"),
        pl.col("Channel").alias("channel"),
        pl.col("Amortization Type").alias("amortization_type"),
        pl.col("Property State").alias("property_state"),
        pl.col("Property Type").alias("property_type"),
        pl.col("Loan Purpose").alias("loan_purpose"),
        number("Original Loan Term", "original_term_months", pl.Int16),
        number("Number of Borrowers", "number_of_borrowers", pl.Int8),
        pl.col("Interest Only (I/O) Indicator").alias("interest_only_flag"),
        number("Property Valuation Method", "property_valuation_method", pl.Int8),
        pl.lit(vintage_year, dtype=pl.Int16).alias("origination_vintage"),
    )


def normalized_performance(path: str | Path, vintage_year: int) -> pl.LazyFrame:
    raw = scan_fixed_file(path, PERFORMANCE_COLUMNS)
    delinq = pl.col("Current Loan Delinquency Status").cast(pl.String).str.strip_chars()
    zero_code = pl.col("Zero Balance Code").cast(pl.String).str.strip_chars()

    return raw.select(
        pl.col("Loan Identifier").cast(pl.String).str.strip_chars().alias("loan_id"),
        _month_date("Period").alias("report_month"),
        pl.col("Current Actual UPB").cast(pl.Float64, strict=False).alias("current_upb"),
        delinq.alias("delinq_status"),
        delinq.str.extract(r"^([0-9]{1,2})$", 1).cast(pl.Int8, strict=False).alias("delinq_bucket"),
        pl.col("Loan Age").cast(pl.Int16, strict=False).alias("loan_age_months"),
        pl.col("Remaining Months to Legal Maturity")
        .cast(pl.Int16, strict=False)
        .alias("remaining_months"),
        pl.col("Modification Flag").alias("modification_flag"),
        pl.when(zero_code.is_not_null() & (zero_code != ""))
        .then(zero_code.str.zfill(2))
        .otherwise(None)
        .alias("zero_balance_code"),
        _month_date("Zero Balance Effective Date").alias("zero_balance_effective_month"),
        pl.col("Current Interest Rate").cast(pl.Float32, strict=False).alias("current_rate"),
        _month_date("Due Date of Last Paid Installment (DDLPI)").alias("last_paid_month"),
        pl.col("Actual Loss").cast(pl.Float64, strict=False).alias("actual_loss_outcome_only"),
        pl.col("Zero Balance Removal UPB")
        .cast(pl.Float64, strict=False)
        .alias("zero_balance_removal_upb_outcome_only"),
        pl.col("Delinquency Due to Disaster").alias("disaster_delinquency_flag"),
        pl.col("Borrower Assistance Plan").alias("borrower_assistance_plan"),
        pl.col("Current Interest Bearing UPB")
        .cast(pl.Float64, strict=False)
        .alias("interest_bearing_upb"),
        pl.lit(vintage_year, dtype=pl.Int16).alias("origination_vintage"),
    )


def ingest_to_parquet(input_dir: str | Path, output_dir: str | Path) -> dict[str, object]:
    """Validate layouts, then write normalized origination and performance Parquet."""
    from .layout import EXPECTED_ORIGINATION_FIELDS, EXPECTED_PERFORMANCE_FIELDS

    vintages = discover_vintages(input_dir)
    orig_frames: list[pl.LazyFrame] = []
    perf_frames: list[pl.LazyFrame] = []
    for item in vintages:
        orig_frames.append(normalized_origination(item.origination, item.year))
        perf_frames.append(normalized_performance(item.performance, item.year))

    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    orig_path = target / "origination.parquet"
    perf_path = target / "performance.parquet"
    pl.concat(orig_frames, how="vertical_relaxed").sink_parquet(
        orig_path, compression="zstd", maintain_order=True
    )
    pl.concat(perf_frames, how="vertical_relaxed").sink_parquet(
        perf_path, compression="zstd", maintain_order=True
    )

    return {
        "vintages": [item.year for item in vintages],
        "origination_fields_expected": EXPECTED_ORIGINATION_FIELDS,
        "performance_fields_expected": EXPECTED_PERFORMANCE_FIELDS,
        "origination_parquet": str(orig_path),
        "performance_parquet": str(perf_path),
    }
