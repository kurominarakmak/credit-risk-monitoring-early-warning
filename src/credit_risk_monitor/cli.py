"""Command-line entry points for the local research workflow."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from .analytics import run_portfolio_analytics
from .audit import audit_inputs, write_audit
from .dashboard_data import build_dashboard_data
from .experiment import run_temporal_experiment
from .features import build_feature_panel
from .ingest import ingest_to_parquet
from .macro import download_macro_asof
from .manifest import source_manifest
from .reporting import generate_executive_report, generate_monitoring_report


def _write_json(data: dict[str, Any], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(data, indent=2, default=str, allow_nan=True) + "\n", encoding="utf-8")


def _pipeline(args: argparse.Namespace) -> dict[str, Any]:
    raw = Path(args.raw_dir).expanduser().resolve()
    work = Path(args.workspace).expanduser().resolve()
    artifacts = Path(args.artifact_dir).expanduser().resolve()
    processed = work / "processed"
    manifest = source_manifest(raw, artifacts / "source_manifest.json")
    report = audit_inputs(raw)
    write_audit(report, work / "audit_release48.json")
    ingest = ingest_to_parquet(raw, processed)
    features = build_feature_panel(
        ingest["origination_parquet"], ingest["performance_parquet"], processed / "feature_panel.parquet"
    )
    years = (
        pl.scan_parquet(processed / "feature_panel.parquet")
        .select(pl.col("report_month").dt.year().unique().sort().alias("year"))
        .collect(engine="streaming")["year"]
        .to_list()
    )
    macro = download_macro_asof(
        [date(int(year), 7, 31) for year in years], processed / "macro_asof.parquet"
    )
    analytics = run_portfolio_analytics(
        processed / "performance.parquet", processed / "origination.parquet", artifacts / "analytics"
    )
    experiment = run_temporal_experiment(
        processed / "feature_panel.parquet", processed / "macro_asof.parquet", work / "experiment"
    )
    dashboard = build_dashboard_data(
        processed / "feature_panel.parquet",
        processed / "macro_asof.parquet",
        work / "experiment",
        artifacts / "dashboard.json",
    )
    report = generate_monitoring_report(
        work / "experiment",
        artifacts / "dashboard.json",
        Path(__file__).resolve().parents[2] / "docs" / "results.md",
    )
    executive_report = generate_executive_report(
        work / "experiment",
        artifacts / "dashboard.json",
        Path(__file__).resolve().parents[2] / "docs" / "executive_report.md",
    )
    result = {
        "audit_path": str((work / "audit_release48.json").resolve()),
        "source_manifest": manifest,
        "ingest": ingest,
        "features": features,
        "macro": macro,
        "analytics": analytics,
        "experiment": {
            "selected_challenger": experiment["selected_challenger"],
            "validation_rows": experiment["sample"]["validation_rows"],
            "final_holdout_rows": experiment["sample"]["final_holdout_rows"],
        },
        "dashboard": dashboard,
        "report": report,
        "executive_report": executive_report,
    }
    _write_json(result, work / "run_manifest.json")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="credit-risk", description="Freddie Mac risk research workflow")
    commands = parser.add_subparsers(dest="command", required=True)

    audit = commands.add_parser("audit", help="Audit source files before modelling")
    audit.add_argument("--raw-dir", required=True)
    audit.add_argument("--output", required=True)

    ingest = commands.add_parser("ingest", help="Normalize raw sample files to Parquet")
    ingest.add_argument("--raw-dir", required=True)
    ingest.add_argument("--output-dir", required=True)

    features = commands.add_parser("features", help="Build the point-in-time feature and label panel")
    features.add_argument("--origination", required=True)
    features.add_argument("--performance", required=True)
    features.add_argument("--output", required=True)

    macro = commands.add_parser("macro", help="Download ALFRED macro vintages for panel years")
    macro.add_argument("--panel", required=True)
    macro.add_argument("--output", required=True)

    analytics = commands.add_parser("analytics", help="Run DuckDB portfolio monitoring SQL")
    analytics.add_argument("--performance", required=True)
    analytics.add_argument("--origination", required=True)
    analytics.add_argument("--output-dir", required=True)

    experiment = commands.add_parser("experiment", help="Run temporal model/adaptation comparisons")
    experiment.add_argument("--panel", required=True)
    experiment.add_argument("--macro", required=True)
    experiment.add_argument("--output-dir", required=True)

    dashboard = commands.add_parser("dashboard", help="Build aggregate-only Next.js dashboard data")
    dashboard.add_argument("--panel", required=True)
    dashboard.add_argument("--macro", required=True)
    dashboard.add_argument("--experiment-dir", required=True)
    dashboard.add_argument("--output", required=True)

    report = commands.add_parser("report", help="Generate aggregate Markdown monitoring report")
    report.add_argument("--experiment-dir", required=True)
    report.add_argument("--dashboard", required=True)
    report.add_argument("--output", required=True)
    report.add_argument("--executive-output")

    run = commands.add_parser("run", help="Run the full local research pipeline")
    run.add_argument("--raw-dir", required=True)
    run.add_argument("--workspace", required=True)
    run.add_argument("--artifact-dir", default="artifacts")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "audit":
        report = audit_inputs(args.raw_dir)
        write_audit(report, args.output)
        print(json.dumps(report, indent=2, default=str))
    elif args.command == "ingest":
        print(json.dumps(ingest_to_parquet(args.raw_dir, args.output_dir), indent=2, default=str))
    elif args.command == "features":
        print(
            json.dumps(
                build_feature_panel(args.origination, args.performance, args.output), indent=2, default=str
            )
        )
    elif args.command == "macro":
        years = (
            pl.scan_parquet(args.panel)
            .select(pl.col("report_month").dt.year().unique().sort().alias("year"))
            .collect(engine="streaming")["year"]
            .to_list()
        )
        print(
            json.dumps(
                download_macro_asof([date(int(year), 7, 31) for year in years], args.output),
                indent=2,
                default=str,
            )
        )
    elif args.command == "analytics":
        print(
            json.dumps(
                run_portfolio_analytics(args.performance, args.origination, args.output_dir),
                indent=2,
                default=str,
            )
        )
    elif args.command == "experiment":
        result = run_temporal_experiment(args.panel, args.macro, args.output_dir)
        print(json.dumps({"selected_challenger": result["selected_challenger"], "sample": result["sample"]}, indent=2))
    elif args.command == "dashboard":
        print(json.dumps(build_dashboard_data(args.panel, args.macro, args.experiment_dir, args.output), indent=2))
    elif args.command == "report":
        results = generate_monitoring_report(args.experiment_dir, args.dashboard, args.output)
        if args.executive_output:
            results["executive_report"] = generate_executive_report(
                args.experiment_dir, args.dashboard, args.executive_output
            )["path"]
        print(json.dumps(results, indent=2))
    elif args.command == "run":
        print(json.dumps(_pipeline(args), indent=2, default=str))


if __name__ == "__main__":
    main()
