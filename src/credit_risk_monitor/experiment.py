"""Leakage-aware temporal model and adaptation experiments."""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from .drift import feature_stability, numeric_psi
from .features import model_sample
from .layout import FEATURE_CATEGORICAL, FEATURE_NUMERIC, MACRO_FEATURE_NUMERIC, TARGET_COLUMN
from .metrics import evaluate_predictions
from .models import FittedModel, fit_model

MODEL_NAMES = ["WOE scorecard", "Logistic regression", "LightGBM", "CatBoost"]
BASE_AS_OF = pd.Timestamp("2016-07-31")
VALIDATION_YEAR = 2019
POLICY_YEARS = list(range(2020, 2026))
FINAL_HOLDOUT_YEAR = 2025
POLICY_MIN_EVENTS = 100
POLICY_MIN_ROWS = 2_000


def _features(frame: pd.DataFrame, include_macro: bool = False) -> pd.DataFrame:
    names = FEATURE_NUMERIC + FEATURE_CATEGORICAL
    if include_macro:
        names += MACRO_FEATURE_NUMERIC
    return frame[names]


def _fit_calibrator(probability: np.ndarray, y: np.ndarray) -> LogisticRegression:
    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1 - 1e-6)
    labels = np.asarray(y, dtype=np.int8)
    if np.unique(labels).size < 2 or len(labels) < POLICY_MIN_ROWS or labels.sum() < POLICY_MIN_EVENTS:
        raise ValueError("Not enough mature outcomes to fit a stable calibration map")
    calibrator = LogisticRegression(alpha=1e-4, max_iter=1_000, solver="lbfgs")
    calibrator.fit(logit(p).reshape(-1, 1), labels)
    return calibrator


def _apply_calibrator(calibrator: LogisticRegression, probability: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1 - 1e-6)
    return calibrator.predict_proba(logit(p).reshape(-1, 1))[:, 1]


def _metric_record(
    *,
    cohort: str,
    year: int,
    policy: str,
    frame: pd.DataFrame,
    probability: np.ndarray,
    threshold: float,
    decision: str,
    updates: int,
    fit_seconds: float,
) -> dict[str, Any]:
    y = frame[TARGET_COLUMN].to_numpy(dtype=np.int8)
    exposure = frame["current_upb"].to_numpy(dtype=np.float64)
    record: dict[str, Any] = {
        "cohort": cohort,
        "report_year": int(year),
        "policy": policy,
        "decision": decision,
        "updates": int(updates),
        "fit_seconds": float(fit_seconds),
        **evaluate_predictions(y, probability, exposure=exposure),
    }
    alert = probability >= threshold
    positive = y == 1
    true_alert = alert & positive
    false_alert = alert & ~positive
    event_months = pd.to_numeric(frame["target_event_horizon_months"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    observed_event_alerts = true_alert & np.isfinite(event_months)
    expected_el = record.get("el_proxy_lgd_35pct", np.nan)
    observed_el = record.get("observed_el_proxy_lgd_35pct", np.nan)
    record.update(
        {
            "warning_threshold": float(threshold),
            "warning_capacity": float(alert.mean()) if len(alert) else float("nan"),
            "warning_precision": float(true_alert.sum() / max(int(alert.sum()), 1)),
            "warning_recall": float(true_alert.sum() / max(int(positive.sum()), 1)),
            "false_alerts_per_1000": float(false_alert.sum() / max(len(frame), 1) * 1000),
            "mean_lead_months": float(event_months[observed_event_alerts].mean())
            if observed_event_alerts.any()
            else float("nan"),
            "median_lead_months": float(np.median(event_months[observed_event_alerts]))
            if observed_event_alerts.any()
            else float("nan"),
            "expected_loss_proxy_abs_error_lgd_35pct": float(abs(expected_el - observed_el))
            if np.isfinite(expected_el) and np.isfinite(observed_el)
            else float("nan"),
        }
    )
    return record


def _mature(frame: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    return frame.loc[frame["outcome_available_date"] < as_of]


def _policy_training_rows(frame: pd.DataFrame, year: int, window_years: int = 5) -> pd.DataFrame:
    as_of = pd.Timestamp(date(year, 7, 31))
    matured = _mature(frame, as_of)
    return matured.loc[
        (matured["report_year"] >= year - window_years)
        & (matured["report_year"] < year)
    ]


def run_temporal_experiment(
    feature_panel_path: str | Path,
    macro_parquet_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Run model-family, adaptation, macro-ablation, EWS, and final-holdout tests.

    The 2025 label cohort is held out from model, threshold, and policy selection.
    The 2026 dashboard score is generated separately by the CLI after this run.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    macro_rows = model_sample(
        feature_panel_path, macro_path=macro_parquet_path, include_macro=True
    ).to_pandas()
    frame = macro_rows
    frame["report_month"] = pd.to_datetime(frame["report_month"])
    frame["decision_date"] = pd.to_datetime(frame["decision_date"])
    frame["outcome_available_date"] = pd.to_datetime(frame["outcome_available_date"])
    frame["report_year"] = frame["report_month"].dt.year.astype(int)
    macro_frame = frame

    base_train = _mature(frame, BASE_AS_OF)
    validation = frame.loc[frame["report_year"] == VALIDATION_YEAR]
    if len(base_train) < POLICY_MIN_ROWS or validation.empty:
        raise ValueError(
            f"Insufficient training or validation rows: train={len(base_train)}, "
            f"validation={len(validation)}"
        )
    y_train = base_train[TARGET_COLUMN].to_numpy(dtype=np.int8)
    if y_train.sum() < POLICY_MIN_EVENTS or np.unique(y_train).size < 2:
        raise ValueError("Initial model training set does not contain enough observed credit events")

    fitted: dict[str, FittedModel] = {}
    validation_predictions: dict[str, np.ndarray] = {}
    model_records: list[dict[str, Any]] = []
    training_records: dict[str, dict[str, float | int]] = {}
    for name in MODEL_NAMES:
        start = time.perf_counter()
        model = fit_model(name, _features(base_train), y_train)
        fit_seconds = time.perf_counter() - start
        p = model.predict_proba(_features(validation))
        fitted[name] = model
        validation_predictions[name] = p
        metrics = evaluate_predictions(
            validation[TARGET_COLUMN].to_numpy(dtype=np.int8),
            p,
            exposure=validation["current_upb"].to_numpy(dtype=np.float64),
        )
        model_records.append(
            {
                "validation_year": VALIDATION_YEAR,
                "model": name,
                "fit_seconds": fit_seconds,
                "train_rows": len(base_train),
                "train_events": int(y_train.sum()),
                **metrics,
            }
        )
        training_records[name] = {"fit_seconds": fit_seconds, "rows": len(base_train)}

    challenger_records = [row for row in model_records if row["model"] in {"LightGBM", "CatBoost"}]
    best_auc = max(float(row["roc_auc"]) for row in challenger_records)
    eligible_challengers = [row for row in challenger_records if float(row["roc_auc"]) >= best_auc - 0.01]
    selected_record = min(eligible_challengers, key=lambda row: float(row["brier"]))
    selected_name = str(selected_record["model"])
    selected_model = fitted[selected_name]
    validation_score = validation_predictions[selected_name]
    ews_threshold = float(np.quantile(validation_score, 0.95))

    macro_train = _mature(macro_frame, BASE_AS_OF)
    macro_validation = macro_frame.loc[macro_frame["report_year"] == VALIDATION_YEAR]
    if macro_train.empty or macro_validation.empty:
        raise ValueError("Macro-aware training/validation rows are unavailable")
    start = time.perf_counter()
    macro_model = fit_model(
        selected_name,
        _features(macro_train, include_macro=True),
        macro_train[TARGET_COLUMN].to_numpy(dtype=np.int8),
        include_macro=True,
    )
    macro_fit_seconds = time.perf_counter() - start
    macro_validation_score = macro_model.predict_proba(_features(macro_validation, include_macro=True))
    macro_metrics = evaluate_predictions(
        macro_validation[TARGET_COLUMN].to_numpy(dtype=np.int8),
        macro_validation_score,
        exposure=macro_validation["current_upb"].to_numpy(dtype=np.float64),
    )
    macro_record = {
        "validation_year": VALIDATION_YEAR,
        "model": f"{selected_name} + unemployment ALFRED",
        "fit_seconds": macro_fit_seconds,
        "train_rows": len(macro_train),
        "train_events": int(macro_train[TARGET_COLUMN].sum()),
        **macro_metrics,
    }
    model_records.append(macro_record)

    family_stability_records: list[dict[str, Any]] = []
    for year in range(2020, 2025):
        cohort = frame.loc[frame["report_year"] == year]
        if cohort.empty:
            continue
        y_cohort = cohort[TARGET_COLUMN].to_numpy(dtype=np.int8)
        exposure = cohort["current_upb"].to_numpy(dtype=np.float64)
        for name, model in fitted.items():
            probability = model.predict_proba(_features(cohort))
            family_stability_records.append(
                {
                    "report_year": year,
                    "model": name,
                    "cohort_role": "policy validation",
                    **evaluate_predictions(y_cohort, probability, exposure=exposure),
                }
            )
        macro_cohort = macro_frame.loc[macro_frame["report_year"] == year]
        if not macro_cohort.empty:
            probability = macro_model.predict_proba(_features(macro_cohort, include_macro=True))
            family_stability_records.append(
                {
                    "report_year": year,
                    "model": f"{selected_name} + unemployment ALFRED",
                    "cohort_role": "policy validation",
                    **evaluate_predictions(
                        macro_cohort[TARGET_COLUMN].to_numpy(dtype=np.int8),
                        probability,
                        exposure=macro_cohort["current_upb"].to_numpy(dtype=np.float64),
                    ),
                }
            )
    family_stability = pd.DataFrame(family_stability_records)
    family_stability_summary = family_stability.groupby("model", as_index=False).agg(
        years=("report_year", "nunique"),
        mean_roc_auc=("roc_auc", "mean"),
        sd_roc_auc=("roc_auc", "std"),
        mean_brier=("brier", "mean"),
        sd_brier=("brier", "std"),
        mean_observed_expected=("observed_expected", "mean"),
        sd_observed_expected=("observed_expected", "std"),
    )

    final_model_records: list[dict[str, Any]] = []
    segment_records: list[dict[str, Any]] = []
    final_base = frame.loc[frame["report_year"] == FINAL_HOLDOUT_YEAR]
    if final_base.empty:
        raise ValueError(f"No labelled final-holdout rows for {FINAL_HOLDOUT_YEAR}")
    for name, model in fitted.items():
        final_probability = model.predict_proba(_features(final_base))
        final_model_records.append(
            {
                "holdout_year": FINAL_HOLDOUT_YEAR,
                "model": name,
                "selection_used": False,
                **evaluate_predictions(
                    final_base[TARGET_COLUMN].to_numpy(dtype=np.int8),
                    final_probability,
                    exposure=final_base["current_upb"].to_numpy(dtype=np.float64),
                ),
            }
        )
    final_macro = macro_frame.loc[macro_frame["report_year"] == FINAL_HOLDOUT_YEAR]
    if not final_macro.empty:
        final_macro_probability = macro_model.predict_proba(_features(final_macro, include_macro=True))
        final_model_records.append(
            {
                "holdout_year": FINAL_HOLDOUT_YEAR,
                "model": f"{selected_name} + unemployment ALFRED",
                "selection_used": False,
                **evaluate_predictions(
                    final_macro[TARGET_COLUMN].to_numpy(dtype=np.int8),
                    final_macro_probability,
                    exposure=final_macro["current_upb"].to_numpy(dtype=np.float64),
                ),
            }
        )

    for cohort_name, cohort_frame in [("validation", validation), ("final_holdout", final_base)]:
        model = selected_model
        p = validation_score if cohort_name == "validation" else model.predict_proba(_features(cohort_frame))
        cohort = cohort_frame.copy()
        cohort["_probability"] = p
        cohort["fico_band"] = pd.cut(
            pd.to_numeric(cohort["fico_at_origination"], errors="coerce"),
            bins=[-np.inf, 659, 699, 739, np.inf],
            labels=["<660", "660-699", "700-739", "740+"],
            right=True,
        ).astype("object")
        for segment_name, segment_column in [
            ("FICO at origination", "fico_band"),
            ("Occupancy", "occupancy_status"),
        ]:
            for segment_value, segment_frame in cohort.groupby(segment_column, dropna=False):
                if len(segment_frame) < 500:
                    continue
                segment_metrics = evaluate_predictions(
                    segment_frame[TARGET_COLUMN].to_numpy(dtype=np.int8),
                    segment_frame["_probability"].to_numpy(dtype=np.float64),
                    exposure=segment_frame["current_upb"].to_numpy(dtype=np.float64),
                )
                segment_records.append(
                    {
                        "cohort": cohort_name,
                        "report_year": VALIDATION_YEAR if cohort_name == "validation" else FINAL_HOLDOUT_YEAR,
                        "model": selected_name,
                        "segment": segment_name,
                        "segment_value": "__MISSING__" if pd.isna(segment_value) else str(segment_value),
                        **segment_metrics,
                    }
                )

    cached_static: dict[int, pd.DataFrame] = {}
    years_to_score = sorted(set(range(2017, FINAL_HOLDOUT_YEAR + 1)))
    for year in years_to_score:
        part = frame.loc[frame["report_year"] == year].copy()
        if part.empty:
            continue
        part["static_score"] = selected_model.predict_proba(_features(part))
        cached_static[year] = part

    policy_records: list[dict[str, Any]] = []
    prediction_records: list[pd.DataFrame] = []
    if 2017 not in cached_static or 2018 not in cached_static:
        raise ValueError("2017-2018 mature-history cohorts are required for trigger calibration")
    drift_reference = base_train.sample(n=min(len(base_train), 100_000), random_state=42)
    reference_scores = selected_model.predict_proba(_features(drift_reference))
    reference_history = pd.concat([cached_static[2017], cached_static[2018]], ignore_index=True)
    reference_history = _mature(reference_history, pd.Timestamp("2020-07-31"))
    reference_brier = float(
        np.mean(
            (
                reference_history[TARGET_COLUMN].to_numpy(dtype=np.float64)
                - reference_history["static_score"].to_numpy(dtype=np.float64)
            )
            ** 2
        )
    )

    for year in POLICY_YEARS:
        if year not in cached_static:
            continue
        current = cached_static[year]
        as_of = pd.Timestamp(date(year, 7, 31))
        p_static = current["static_score"].to_numpy(dtype=np.float64)
        predictions: dict[str, tuple[np.ndarray, str, int, float]] = {
            "Static": (p_static, "unchanged baseline", 0, 0.0)
        }

        historical_parts = [
            cached_static[prior]
            for prior in range(max(2017, year - 3), year)
            if prior in cached_static
        ]
        history = pd.concat(historical_parts, ignore_index=True) if historical_parts else pd.DataFrame()
        if not history.empty:
            history = _mature(history, as_of)
        if len(history) >= POLICY_MIN_ROWS and history[TARGET_COLUMN].sum() >= POLICY_MIN_EVENTS:
            start = time.perf_counter()
            calibrator = _fit_calibrator(
                history["static_score"].to_numpy(dtype=np.float64),
                history[TARGET_COLUMN].to_numpy(dtype=np.int8),
            )
            recal_fit_seconds = time.perf_counter() - start
            p_recal = _apply_calibrator(calibrator, p_static)
            predictions["Periodic recalibration"] = (
                p_recal,
                f"calibrated on {len(history):,} mature rows",
                1,
                recal_fit_seconds,
            )
        else:
            predictions["Periodic recalibration"] = (p_static, "insufficient mature outcomes", 0, 0.0)

        train_recent = _policy_training_rows(frame, year, window_years=5)
        if len(train_recent) >= POLICY_MIN_ROWS and train_recent[TARGET_COLUMN].sum() >= POLICY_MIN_EVENTS:
            start = time.perf_counter()
            retrained = fit_model(selected_name, _features(train_recent), train_recent[TARGET_COLUMN].to_numpy(dtype=np.int8))
            retrain_seconds = time.perf_counter() - start
            p_retrained = retrained.predict_proba(_features(current))
            predictions["Periodic retraining"] = (
                p_retrained,
                f"retrained on {len(train_recent):,} mature rows (5-year window)",
                1,
                retrain_seconds,
            )
        else:
            predictions["Periodic retraining"] = (p_static, "insufficient mature outcomes", 0, 0.0)

        drift_values = feature_stability(
            _features(drift_reference),
            _features(current),
            selected_model.numeric_features,
            selected_model.categorical_features,
        )
        max_psi = max((value for value in drift_values.values() if np.isfinite(value)), default=0.0)
        score_psi = numeric_psi(reference_scores, p_static, bins=10)
        drift_signal_psi = max(max_psi, score_psi) if np.isfinite(score_psi) else max_psi
        recent = history.loc[history["report_year"] >= year - 2] if not history.empty else history
        guardrail_breach = False
        guardrail_reason = "no mature performance breach"
        if len(recent) >= POLICY_MIN_ROWS and recent[TARGET_COLUMN].sum() >= POLICY_MIN_EVENTS:
            recent_metrics = evaluate_predictions(
                recent[TARGET_COLUMN].to_numpy(dtype=np.int8),
                recent["static_score"].to_numpy(dtype=np.float64),
            )
            observed_expected = float(recent_metrics["observed_expected"])
            recent_brier = float(recent_metrics["brier"])
            guardrail_breach = (
                observed_expected < 0.80
                or observed_expected > 1.25
                or recent_brier > reference_brier * 1.20
            )
            if observed_expected < 0.80 or observed_expected > 1.25:
                guardrail_reason = f"mature outcome O/E={observed_expected:.2f} outside [0.80, 1.25]"
            elif recent_brier > reference_brier * 1.20:
                guardrail_reason = f"mature Brier={recent_brier:.4f} exceeded 1.20x reference"

        triggered = (
            drift_signal_psi >= 0.20
            and guardrail_breach
            and len(recent) >= POLICY_MIN_ROWS
            and recent[TARGET_COLUMN].sum() >= POLICY_MIN_EVENTS
        )
        if triggered and len(train_recent) >= POLICY_MIN_ROWS:
            start = time.perf_counter()
            drift_model = fit_model(selected_name, _features(train_recent), train_recent[TARGET_COLUMN].to_numpy(dtype=np.int8))
            drift_fit_seconds = time.perf_counter() - start
            p_drift = drift_model.predict_proba(_features(current))
            drift_decision = f"adapted: input PSI={max_psi:.3f}, score PSI={score_psi:.3f}; {guardrail_reason}"
            drift_updates = 1
        else:
            p_drift = p_static
            drift_fit_seconds = 0.0
            drift_decision = f"monitor only: input PSI={max_psi:.3f}, score PSI={score_psi:.3f}; {guardrail_reason}"
            drift_updates = 0
        predictions["Drift-triggered adaptation"] = (
            p_drift,
            drift_decision,
            drift_updates,
            drift_fit_seconds,
        )

        macro_current = macro_frame.loc[macro_frame["report_year"] == year]
        if not macro_current.empty:
            p_macro = macro_model.predict_proba(_features(macro_current, include_macro=True))
            predictions["Macro-aware model"] = (
                p_macro,
                "static model with ALFRED unemployment level and 12-month change",
                0,
                0.0,
            )

        for policy, (probability, decision, updates, fit_seconds) in predictions.items():
            record = _metric_record(
                cohort="final_holdout" if year == FINAL_HOLDOUT_YEAR else "policy_validation",
                year=year,
                policy=policy,
                frame=current,
                probability=probability,
                threshold=ews_threshold,
                decision=decision,
                updates=updates,
                fit_seconds=fit_seconds,
            )
            record["max_feature_psi"] = float(max_psi)
            record["score_psi"] = float(score_psi)
            record["drift_signal_psi"] = float(drift_signal_psi)
            policy_records.append(record)
            prediction_records.append(
                pd.DataFrame(
                    {
                        "loan_id": current["loan_id"].to_numpy(),
                        "report_year": year,
                        "policy": policy,
                        "probability": probability,
                        "target": current[TARGET_COLUMN].to_numpy(dtype=np.int8),
                    }
                )
            )

    comparison = pd.DataFrame(model_records)
    final_comparison = pd.DataFrame(final_model_records)
    segments = pd.DataFrame(segment_records)
    policies = pd.DataFrame(policy_records)
    comparison.to_csv(output / "model_comparison_validation.csv", index=False)
    comparison.to_parquet(output / "model_comparison_validation.parquet", index=False)
    final_comparison.to_csv(output / "model_comparison_final_holdout.csv", index=False)
    final_comparison.to_parquet(output / "model_comparison_final_holdout.parquet", index=False)
    segments.to_csv(output / "segment_metrics.csv", index=False)
    policies.to_csv(output / "adaptation_policy_metrics.csv", index=False)
    policies.to_parquet(output / "adaptation_policy_metrics.parquet", index=False)
    family_stability.to_csv(output / "model_family_year_metrics.csv", index=False)
    family_stability_summary.to_csv(output / "model_family_stability_summary.csv", index=False)
    if prediction_records:
        predictions_path = output / "private_policy_predictions.parquet"
        pd.concat(prediction_records, ignore_index=True).to_parquet(predictions_path, index=False)
    joblib.dump(selected_model, output / "selected_base_model.joblib")

    development = policies.loc[policies["cohort"] == "policy_validation"]
    final = policies.loc[policies["cohort"] == "final_holdout"]
    summary = {
        "protocol": {
            "initial_model_as_of": BASE_AS_OF.date().isoformat(),
            "validation_year_for_model_selection": VALIDATION_YEAR,
            "policy_years": POLICY_YEARS,
            "final_holdout_year": FINAL_HOLDOUT_YEAR,
            "model_selection_rule": "Among LightGBM/CatBoost within 0.01 ROC-AUC of the best challenger, choose the lower validation Brier score.",
            "early_warning_threshold_rule": "Top 5% by the selected baseline model on the 2019 validation cohort.",
            "periodic_recalibration": "Logistic intercept+slope on at least 2,000 mature rows and 100 events from prior 3 years.",
            "periodic_retraining": "Refit selected model on the most recent 5 calendar years whose 12-month labels matured before decision date.",
            "drift_trigger": "Feature PSI or score PSI >= 0.20 plus mature O/E outside [0.80, 1.25] or Brier > 1.20x the 2017-2018 reference; then retrain on the same 5-year mature window.",
            "macro_specification": "ALFRED unemployment level and 12-month change, used as known by July 31 of each snapshot year.",
            "label_clock": "Only outcomes with outcome_available_date strictly before the July 31 model decision are eligible for updates.",
            "expected_loss": "PD x current UPB x assumed 20%, 35%, or 50% LGD; a sensitivity proxy, not IFRS 9 ECL.",
        },
        "sample": {
            "initial_train_rows": len(base_train),
            "initial_train_events": int(y_train.sum()),
            "validation_rows": len(validation),
            "validation_events": int(validation[TARGET_COLUMN].sum()),
            "policy_validation_years": sorted(development["report_year"].unique().astype(int).tolist()),
            "final_holdout_rows": int(final.iloc[0]["n"]) if not final.empty else 0,
            "final_holdout_events": int(final.iloc[0]["events"]) if not final.empty else 0,
        },
        "selected_challenger": selected_name,
        "validation_ews_threshold": ews_threshold,
        "reference_brier": reference_brier,
        "model_training": training_records,
        "macro_training_seconds": macro_fit_seconds,
        "final_holdout_metrics": final.to_dict(orient="records"),
        "final_holdout_model_comparison": final_comparison.to_dict(orient="records"),
        "segment_metrics": segments.to_dict(orient="records"),
        "model_family_stability": family_stability_summary.to_dict(orient="records"),
        "model_family_year_metrics": family_stability.to_dict(orient="records"),
        "dashboard": {
            "validation_metrics": comparison.to_dict(orient="records"),
            "policy_metrics": policies.to_dict(orient="records"),
        },
        "private_predictions_path": str((output / "private_policy_predictions.parquet").resolve()),
        "selected_base_model_path": str((output / "selected_base_model.joblib").resolve()),
    }
    (output / "experiment_summary.json").write_text(
        json.dumps(summary, indent=2, default=str, allow_nan=True) + "\n", encoding="utf-8"
    )
    return summary
