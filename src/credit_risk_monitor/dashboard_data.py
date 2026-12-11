"""Build a small aggregate-only JSON artifact for the Next.js analyst UI."""

from __future__ import annotations

import json
import math
import time
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import polars as pl

from .drift import feature_stability, numeric_psi
from .experiment import _features, _policy_training_rows
from .features import active_snapshot, model_sample
from .models import fit_model


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, date)):
        return value.isoformat()
    return value


def _feature_reading(feature: str, frame: pd.DataFrame, numeric: bool) -> str:
    values = frame[feature]
    if numeric:
        number = pd.to_numeric(values, errors="coerce")
        return f"{number.mean():.2f} mean" if number.notna().any() else "All missing"
    text = values.fillna("__MISSING__").astype(str)
    top = text.value_counts(normalize=True, dropna=False).head(1)
    if top.empty:
        return "No observations"
    return f"{top.index[0]} · {top.iloc[0] * 100:.1f}%"


def _policy_rows(experiment_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    policies = pd.read_csv(experiment_dir / "adaptation_policy_metrics.csv")
    validation = pd.read_csv(experiment_dir / "model_comparison_validation.csv")
    holdout = pd.read_csv(experiment_dir / "model_comparison_final_holdout.csv")
    segments = pd.read_csv(experiment_dir / "segment_metrics.csv")
    family_stability = pd.read_csv(experiment_dir / "model_family_stability_summary.csv")
    summary = json.loads((experiment_dir / "experiment_summary.json").read_text(encoding="utf-8"))
    return policies, validation, {
        "holdout": holdout,
        "segments": segments,
        "family_stability": family_stability,
        "summary": summary,
    }


def build_dashboard_data(
    feature_panel_path: str | Path,
    macro_path: str | Path,
    experiment_dir: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    """Fit the latest mature-data model and export aggregate dashboard evidence."""
    experiment = Path(experiment_dir).expanduser().resolve()
    panel = Path(feature_panel_path).expanduser().resolve()
    macro = Path(macro_path).expanduser().resolve()
    policies, validation, details = _policy_rows(experiment)
    summary = details["summary"]
    selected_name = str(summary["selected_challenger"])
    snapshot_year, snapshot_month = 2026, 6
    history = model_sample(panel, macro_path=macro, include_macro=True).to_pandas()
    history["report_month"] = pd.to_datetime(history["report_month"])
    history["outcome_available_date"] = pd.to_datetime(history["outcome_available_date"])
    history["report_year"] = history["report_month"].dt.year.astype(int)
    train = _policy_training_rows(history, snapshot_year, window_years=5)
    if train.empty:
        raise ValueError("No mature rows are available for the June 2026 dashboard model")
    train = train.copy()
    train_years = sorted(train["report_year"].unique().astype(int).tolist())
    training_window = f"{min(train_years)}–{max(train_years)} mature June cohorts as of 31 Jul 2026"
    started = time.perf_counter()
    candidate_model = fit_model(
        selected_name,
        _features(train),
        train["severe_delinquency_12m"].to_numpy(dtype=np.int8),
    )
    current_fit_seconds = time.perf_counter() - started
    current = active_snapshot(panel, snapshot_year, snapshot_month).to_pandas()
    upb = current["current_upb"].to_numpy(dtype=np.float64)
    initial_model = joblib.load(experiment / "selected_base_model.joblib")
    current_probability = initial_model.predict_proba(_features(current))
    candidate_probability = candidate_model.predict_proba(_features(current))
    macro_started = time.perf_counter()
    macro_candidate = fit_model(
        selected_name,
        _features(train, include_macro=True),
        train["severe_delinquency_12m"].to_numpy(dtype=np.int8),
        include_macro=True,
    )
    macro_candidate_fit_seconds = time.perf_counter() - macro_started
    macro_frame = pl.read_parquet(macro)
    current_macro_rows = macro_frame.filter(pl.col("report_year") == snapshot_year).sort("vintage_date")
    if current_macro_rows.is_empty():
        raise ValueError(f"No ALFRED unemployment vintage is available for {snapshot_year}")
    current_macro = current_macro_rows.tail(1).row(0, named=True)
    macro_level = float(current_macro["unemployment_latest"])
    macro_current = current.copy()
    macro_current["unemployment_latest"] = macro_level
    macro_current["unemployment_change_12m"] = float(current_macro["unemployment_change_12m"])
    stress_base_x = _features(macro_current, include_macro=True)
    stress_rows = []
    stress_baseline_el = None
    for shock in (0, 1, 2):
        scenario_x = stress_base_x.copy()
        scenario_x["unemployment_latest"] = scenario_x["unemployment_latest"] + shock
        probability = macro_candidate.predict_proba(scenario_x)
        expected_default_exposure = float(np.dot(probability, upb))
        el_35 = expected_default_exposure * 0.35
        if shock == 0:
            stress_baseline_el = el_35
        stress_rows.append(
            {
                "scenario": "ALFRED baseline" if shock == 0 else f"Unemployment +{shock} pp",
                "unemployment": macro_level + shock,
                "meanPd": float(probability.mean()),
                "expectedDefaultExposure": expected_default_exposure,
                "el35": el_35,
                "deltaEl35": 0.0 if shock == 0 else el_35 - float(stress_baseline_el),
            }
        )
    threshold = float(summary["validation_ews_threshold"])
    alert_mask = current_probability >= threshold

    initial_train = history.loc[history["outcome_available_date"] < pd.Timestamp("2016-07-31")]
    reference = initial_train.sample(n=min(len(initial_train), 100_000), random_state=42)
    reference_x = _features(reference)
    current_x = _features(current)
    feature_psi = feature_stability(
        reference_x,
        current_x,
        initial_model.numeric_features,
        initial_model.categorical_features,
    )
    feature_psi = {name: float(value) for name, value in feature_psi.items() if np.isfinite(value)}
    reference_scores = initial_model.predict_proba(reference_x)
    current_static_scores = initial_model.predict_proba(current_x)
    score_psi = numeric_psi(reference_scores, current_static_scores, bins=10)
    max_feature_psi = max(feature_psi.values(), default=0.0)
    drift_signal = max(max_feature_psi, score_psi if np.isfinite(score_psi) else 0.0)

    latest_policy = policies.loc[
        (policies["cohort"] == "final_holdout")
        & (policies["report_year"] == 2025)
        & (policies["policy"] == "Static")
    ].iloc[0]
    reference_brier = float(summary.get("reference_brier", np.nan))
    mature_oe = float(latest_policy["observed_expected"])
    mature_brier = float(latest_policy["brier"])
    outcome_breach = mature_oe < 0.80 or mature_oe > 1.25 or mature_brier > 1.2 * reference_brier
    drift_breach = drift_signal >= 0.20
    if drift_breach and outcome_breach:
        monitor_status = "review"
        direction = "overpredicted" if mature_oe < 0.80 else "underpredicted"
        headline = f"Static PD {direction} the latest mature cohort as the population shifted"
        explanation = (
            f"June 2026 input PSI reached {max_feature_psi:.2f} and score PSI {score_psi:.2f}. "
            f"The June 2025 mature cohort had O/E {mature_oe:.2f} and Brier {mature_brier:.4f}; "
            "review the drivers and update evidence before relying on the static model."
        )
    elif drift_breach:
        monitor_status = "monitor"
        headline = "Input or score distributions moved; mature outcomes remain within guardrails"
        explanation = (
            f"June 2026 input PSI reached {max_feature_psi:.2f} and score PSI {score_psi:.2f}. "
            "This is a review signal, not proof of PD deterioration."
        )
    else:
        monitor_status = "stable"
        headline = "No joint drift and mature-outcome trigger was detected"
        explanation = "Current input and score distributions remain below the investigation threshold."
    if mature_oe < 0.80 or mature_oe > 1.25:
        guardrail = f"O/E {mature_oe:.2f} outside [0.80, 1.25]"
    elif mature_brier > 1.2 * reference_brier:
        guardrail = f"Brier {mature_brier:.4f} above 1.20× reference"
    else:
        guardrail = "No mature outcome breach"

    drivers = []
    for feature, value in sorted(feature_psi.items(), key=lambda item: item[1], reverse=True)[:8]:
        is_numeric = feature in initial_model.numeric_features
        drivers.append(
            {
                "feature": feature.replace("_", " "),
                "psi": value,
                "reference": _feature_reading(feature, reference_x, is_numeric),
                "current": _feature_reading(feature, current_x, is_numeric),
                "note": "Above 0.20 investigation threshold" if value >= 0.20 else "Distribution shift; inspect with mature outcomes",
            }
        )
    drivers.append(
        {
            "feature": "Model score distribution",
            "psi": float(score_psi),
            "reference": "Initial training scores",
            "current": "June 2026 scores",
            "note": "Score PSI is a review signal; it does not measure outcome calibration.",
        }
    )

    year_metrics = policies.loc[policies["policy"] == "Static"]
    validation_selected = validation.loc[validation["model"] == selected_name].iloc[0]
    trend = [
        {
            "year": 2019,
            "observedRate": float(validation_selected["event_rate"]),
            "meanPd": float(validation_selected["mean_pd"]),
            "n": int(validation_selected["n"]),
            "events": int(validation_selected["events"]),
            "phase": "Model selection validation",
        }
    ]
    for year in range(2020, 2026):
        selected = year_metrics.loc[
            (year_metrics["report_year"] == year)
            & (year_metrics["cohort"] == ("final_holdout" if year == 2025 else "policy_validation"))
        ]
        if selected.empty:
            continue
        row = selected.iloc[0]
        trend.append(
            {
                "year": year,
                "observedRate": float(row["event_rate"]),
                "meanPd": float(row["mean_pd"]),
                "n": int(row["n"]),
                "events": int(row["events"]),
                "phase": "Final holdout" if year == 2025 else "Policy validation",
            }
        )

    risk_bands = []
    for label, mask in [
        ("Above 2019 warning cut-off", alert_mask),
        ("At or below warning cut-off", ~alert_mask),
    ]:
        if mask.any():
            risk_bands.append(
                {
                    "band": label,
                    "n": int(mask.sum()),
                    "meanPd": float(current_probability[mask].mean()),
                    "upb": float(upb[mask].sum()),
                }
            )
    current_lgd = [0.20, 0.35, 0.50]
    sampled_exposure_pd = float(np.dot(current_probability, upb))
    candidate_exposure_pd = float(np.dot(candidate_probability, upb))
    lgd_sensitivity = [
        {
            "lgd": lgd,
            "amount": sampled_exposure_pd * lgd,
            "candidateAmount": candidate_exposure_pd * lgd,
        }
        for lgd in current_lgd
    ]

    macro_rows = []
    for row in macro_frame.iter_rows(named=True):
        if row.get("unemployment_latest") is not None and row.get("unemployment_change_12m") is not None:
            macro_rows.append(
                {
                    "year": int(row["report_year"]),
                    "unemployment": float(row["unemployment_latest"]),
                    "change12m": float(row["unemployment_change_12m"]),
                }
            )

    validation_metrics = details["summary"].get("dashboard", {}).get("validation_metrics", [])
    holdout_metrics = details["summary"].get("final_holdout_model_comparison", [])
    segments = details["segments"].to_dict(orient="records")
    family_stability = details["family_stability"].to_dict(orient="records")
    policy_records = policies.loc[policies["report_year"].between(2020, 2025)].to_dict(orient="records")
    data: dict[str, Any] = {
        "meta": {
            "release": str(summary.get("release", "Release 48 sample")),
            "asOf": "31 Jul 2026",
            "snapshotMonth": "June 2026",
            "latestMaturedCohort": "June 2025",
            "latestMaturedThrough": "June 2026; available 31 Jul 2026",
            "labelDefinition": "90+ DPD, REO, third-party sale, short sale, or REO disposition within 12 months",
            "evidenceScope": "U.S. mortgage sample; not validation of AIFUL or unsecured personal loans.",
            "selectedChallenger": selected_name,
            "selectedThreshold": threshold,
            "sampleVintages": [2005, 2007, 2008, 2009, 2010, 2016, 2019, 2020, 2022],
            "currentModelTrainingRows": len(train),
            "currentModelTrainingEvents": int(train["severe_delinquency_12m"].sum()),
            "currentModelFitSeconds": float(current_fit_seconds),
            "currentModelTrainingWindow": training_window,
            "macroStressModelFitSeconds": float(macro_candidate_fit_seconds),
        },
        "current": {
            "eligibleLoans": len(current),
            "sampledUpb": float(upb.sum()),
            "meanPd": float(current_probability.mean()),
            "candidateMeanPd": float(candidate_probability.mean()),
            "highRiskCount": int(alert_mask.sum()),
            "highRiskUpb": float(upb[alert_mask].sum()),
            "riskBands": risk_bands,
            "lgdSensitivity": lgd_sensitivity,
        },
        "monitor": {
            "status": monitor_status,
            "headline": headline,
            "explanation": explanation,
            "maxPsi": float(max_feature_psi),
            "scorePsi": float(score_psi),
            "matureOe": mature_oe,
            "matureBrier": mature_brier,
            "referenceBrier": reference_brier,
            "guardrail": guardrail,
            "matureRows": int(latest_policy["n"]),
            "matureEvents": int(latest_policy["events"]),
        },
        "drivers": drivers,
        "trend": trend,
        "policies": policy_records,
        "modelValidation": validation_metrics,
        "modelHoldout": holdout_metrics,
        "segments": segments,
        "modelFamilyStability": family_stability,
        "macro": macro_rows,
        "stress": {
            "variable": "Unemployment rate",
            "baselineDate": str(current_macro["vintage_date"]),
            "baselineObservationDate": str(current_macro["unemployment_observation_date"]),
            "baselineValue": macro_level,
            "trainingRows": len(train),
            "trainingEvents": int(train["severe_delinquency_12m"].sum()),
            "trainingWindow": training_window,
            "fitSeconds": float(macro_candidate_fit_seconds),
            "scenarios": stress_rows,
        },
    }
    cleaned = _clean(data)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(cleaned, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {
        "path": str(target.resolve()),
        "snapshot_loans": len(current),
        "sampled_upb": float(upb.sum()),
        "mean_pd": float(current_probability.mean()),
        "monitor_status": monitor_status,
        "max_feature_psi": float(max_feature_psi),
        "score_psi": float(score_psi),
        "current_model_fit_seconds": float(current_fit_seconds),
    }
