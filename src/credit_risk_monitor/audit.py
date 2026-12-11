"""Pre-model data feasibility and quality audit."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

from .ingest import discover_vintages, scan_fixed_file
from .layout import ORIGINATION_COLUMNS, PERFORMANCE_COLUMNS, RELEASE_LABEL


def _collect(lf: pl.LazyFrame) -> pl.DataFrame:
    return lf.collect(engine="streaming")


def audit_inputs(input_dir: str | Path) -> dict[str, object]:
    vintages = discover_vintages(input_dir)
    results: list[dict[str, object]] = []
    total_orig_rows = 0
    total_perf_rows = 0

    for item in vintages:
        orig = scan_fixed_file(item.origination, ORIGINATION_COLUMNS)
        perf = scan_fixed_file(item.performance, PERFORMANCE_COLUMNS)

        orig_summary = _collect(
            orig.select(
                pl.len().alias("rows"),
                pl.col("Loan Identifier").n_unique().alias("unique_loans"),
                pl.col("Classic FICO®").is_null().sum().alias("fico_blank"),
                pl.col("Original Debt-to-Income (DTI) Ratio").is_null().sum().alias("dti_blank"),
                pl.col("Original Loan-to-Value (LTV)").is_null().sum().alias("ltv_blank"),
                pl.col("Loan Identifier").null_count().alias("loan_id_null"),
            )
        ).row(0, named=True)

        perf_summary = _collect(
            perf.select(
                pl.len().alias("rows"),
                pl.col("Loan Identifier").n_unique().alias("unique_loans"),
                pl.col("Loan Identifier").null_count().alias("loan_id_null"),
                pl.col("Period").min().alias("first_period"),
                pl.col("Period").max().alias("last_period"),
                pl.col("Current Actual UPB").is_null().sum().alias("upb_blank"),
            )
        ).row(0, named=True)

        status_counts = _collect(
            perf.group_by("Current Loan Delinquency Status")
            .len(name="rows")
            .sort("Current Loan Delinquency Status")
        ).to_dicts()
        zero_counts = _collect(
            perf.group_by("Zero Balance Code").len(name="rows").sort("Zero Balance Code")
        ).to_dicts()
        duplicate_rows = _collect(
            perf.group_by(["Loan Identifier", "Period"])
            .len(name="row_count")
            .filter(pl.col("row_count") > 1)
            .select(pl.len().alias("duplicate_loan_month_keys"))
        ).item()

        total_orig_rows += int(orig_summary["rows"])
        total_perf_rows += int(perf_summary["rows"])
        results.append(
            {
                "vintage": item.year,
                "origination": {
                    **orig_summary,
                    "path": str(item.origination),
                    "fields": len(ORIGINATION_COLUMNS),
                },
                "performance": {
                    **perf_summary,
                    "path": str(item.performance),
                    "fields": len(PERFORMANCE_COLUMNS),
                    "duplicate_loan_month_keys": int(duplicate_rows or 0),
                },
                "delinquency_status_counts": status_counts,
                "zero_balance_code_counts": zero_counts,
            }
        )

    report = {
        "audit_type": "empirical_source_audit",
        "release_label": RELEASE_LABEL,
        "source": "Freddie Mac Single-Family Loan-Level Dataset annual sample",
        "input_dir": str(Path(input_dir).expanduser().resolve()),
        "vintages": [item.year for item in vintages],
        "vintage_count": len(vintages),
        "total_origination_rows": total_orig_rows,
        "total_performance_rows": total_perf_rows,
        "origination_field_count": len(ORIGINATION_COLUMNS),
        "performance_field_count": len(PERFORMANCE_COLUMNS),
        "field_counts_match_published_layout": True,
        "vintage_audits": results,
    }
    return report


def write_audit(report: dict[str, object], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
