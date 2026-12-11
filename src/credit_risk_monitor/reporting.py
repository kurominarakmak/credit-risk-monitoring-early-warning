"""Generate a reproducible, aggregate-only Markdown monitoring report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def _value(value: Any, digits: int = 3) -> str:
    if pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}"


def _money(value: Any) -> str:
    if pd.isna(value):
        return "—"
    return f"${float(value):,.0f}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    head = "| " + " | ".join(headers) + " |"
    divider = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([head, divider, *body])


def generate_monitoring_report(
    experiment_dir: str | Path,
    dashboard_path: str | Path,
    output_path: str | Path,
) -> dict[str, str]:
    """Build an aggregate research report from the experiment and UI artifacts."""
    experiment = Path(experiment_dir)
    dashboard = json.loads(Path(dashboard_path).read_text(encoding="utf-8"))
    summary = json.loads((experiment / "experiment_summary.json").read_text(encoding="utf-8"))
    validation = pd.read_csv(experiment / "model_comparison_validation.csv")
    holdout = pd.read_csv(experiment / "model_comparison_final_holdout.csv")
    policy = pd.read_csv(experiment / "adaptation_policy_metrics.csv")
    family_stability = pd.read_csv(experiment / "model_family_stability_summary.csv")

    validation_rows = []
    for row in validation.to_dict(orient="records"):
        validation_rows.append(
            [
                str(row["model"]),
                f"{int(row['n']):,} / {int(row['events']):,}",
                _value(row["roc_auc"]),
                _value(row["pr_auc"]),
                _value(row["brier"], 4),
                _value(row["observed_expected"], 2),
                _value(row.get("fit_seconds"), 1),
            ]
        )
    holdout_rows = []
    for row in holdout.to_dict(orient="records"):
        holdout_rows.append(
            [
                str(row["model"]),
                f"{int(row['n']):,} / {int(row['events']):,}",
                _value(row["roc_auc"]),
                _value(row["pr_auc"]),
                _value(row["brier"], 4),
                _value(row["observed_expected"], 2),
            ]
        )
    stability_rows = [
        [
            str(row["model"]),
            f"{_value(row['mean_roc_auc'])} ± {_value(row['sd_roc_auc'])}",
            f"{_value(row['mean_brier'], 4)} ± {_value(row['sd_brier'], 4)}",
            f"{_value(row['mean_observed_expected'], 2)} ± {_value(row['sd_observed_expected'], 2)}",
            str(int(row["years"])),
        ]
        for row in family_stability.to_dict(orient="records")
    ]

    development = policy.loc[
        (policy["cohort"] == "policy_validation") & policy["report_year"].between(2020, 2024)
    ]
    development_avg = development.groupby("policy", as_index=False).agg(
        roc_auc=("roc_auc", "mean"),
        brier=("brier", "mean"),
        observed_expected=("observed_expected", "mean"),
        warning_precision=("warning_precision", "mean"),
        warning_recall=("warning_recall", "mean"),
        false_alerts_per_1000=("false_alerts_per_1000", "mean"),
        mean_lead_months=("mean_lead_months", "mean"),
        expected_loss_proxy_abs_error_lgd_35pct=("expected_loss_proxy_abs_error_lgd_35pct", "mean"),
        updates=("updates", "sum"),
        fit_seconds=("fit_seconds", "sum"),
    )
    order = ["Static", "Periodic recalibration", "Periodic retraining", "Drift-triggered adaptation", "Macro-aware model"]
    development_avg["_order"] = development_avg["policy"].map({name: i for i, name in enumerate(order)})
    development_avg = development_avg.sort_values("_order")
    policy_rows = [
        [
            str(row["policy"]),
            _value(row["roc_auc"]),
            _value(row["brier"], 4),
            _value(row["observed_expected"], 2),
            f"{float(row['warning_precision']):.1%}",
            f"{float(row['warning_recall']):.1%}",
            _value(row["false_alerts_per_1000"], 1),
            _value(row["mean_lead_months"], 2),
            _money(row["expected_loss_proxy_abs_error_lgd_35pct"]),
            str(int(row["updates"])),
            _value(row["fit_seconds"], 1),
        ]
        for row in development_avg.to_dict(orient="records")
    ]
    final_policy = policy.loc[
        (policy["cohort"] == "final_holdout") & (policy["report_year"] == 2025)
    ]
    final_policy_rows = [
        [
            str(row["policy"]),
            _value(row["roc_auc"]),
            _value(row["brier"], 4),
            _value(row["observed_expected"], 2),
            f"{float(row['warning_precision']):.1%}",
            f"{float(row['warning_recall']):.1%}",
            _money(row["expected_loss_proxy_abs_error_lgd_35pct"]),
            str(int(row["updates"])),
            _value(row["fit_seconds"], 1),
        ]
        for row in final_policy.to_dict(orient="records")
    ]

    trend_rows = [
        [
            str(point["year"]),
            str(point["phase"]),
            f"{float(point['observedRate']):.2%}",
            f"{float(point['meanPd']):.2%}",
            f"{int(point['n']):,}",
            f"{int(point['events']):,}",
        ]
        for point in dashboard["trend"]
    ]
    driver_rows = [
        [str(row["feature"]), _value(row["psi"]), str(row["reference"]), str(row["current"])]
        for row in dashboard["drivers"]
        if row["feature"] != "Model score distribution"
    ]
    current = dashboard["current"]
    meta = dashboard["meta"]
    monitor = dashboard["monitor"]
    lgd_rows = [
        [f"{float(row['lgd']):.0%}", _money(row["amount"]), _money(row["candidateAmount"])]
        for row in current["lgdSensitivity"]
    ]
    stress = dashboard["stress"]
    stress_rows = [
        [
            str(row["scenario"]),
            f"{float(row['unemployment']):.1f}%",
            f"{float(row['meanPd']):.2%}",
            _money(row["expectedDefaultExposure"]),
            _money(row["el35"]),
            "—" if float(row["deltaEl35"]) == 0 else f"{float(row['deltaEl35']):+,.0f}",
        ]
        for row in stress["scenarios"]
    ]
    selected = summary["selected_challenger"]
    threshold = float(summary["validation_ews_threshold"])
    holdout_event_rate = summary["sample"]["final_holdout_events"] / max(
        summary["sample"]["final_holdout_rows"], 1
    )

    text = f"""# Credit-risk model monitoring report

**Evidence date:** {meta['asOf']}  
**Source:** Freddie Mac Single-Family Loan-Level Dataset, {meta['release']}  
**Scope:** {meta['evidenceScope']}

## Executive finding

{monitor['headline']}. The latest mature cohort is {meta['latestMaturedCohort']}; its static-model count O/E is {float(monitor['matureOe']):.2f} and Brier score is {float(monitor['matureBrier']):.4f}. The 2026 June snapshot is not outcome validated. The evidence supports analyst review under the predeclared joint drift and outcome guardrail; it does not authorize automatic model replacement.

The selected challenger was **{selected}**. Selection used the 2019 validation sample: among LightGBM and CatBoost within 0.01 ROC-AUC of the best challenger, choose the lower Brier score. The 2025 cohort remained the final labelled holdout. Its event rate was {holdout_event_rate:.2%} ({summary['sample']['final_holdout_events']:,} events in {summary['sample']['final_holdout_rows']:,} loans).

## Model comparison

The early-warning cut-off was frozen at the 95th percentile of the selected baseline score on 2019 validation (PD {threshold:.4%}). AUC measures ranking; Brier and O/E assess probability quality. The 2025 results were not used to choose a model or threshold.

### 2019 model-selection validation

{_table(['Model', 'n / events', 'ROC-AUC', 'PR-AUC', 'Brier', 'O/E', 'Fit sec'], validation_rows)}

### 2025 final holdout

{_table(['Model', 'n / events', 'ROC-AUC', 'PR-AUC', 'Brier', 'O/E'], holdout_rows)}

### Static model-family stability, 2020–2024

Each base model was fit once using the common initial window and scored on the same five annual June cohorts. Entries are unweighted annual mean ± sample standard deviation.

{_table(['Model', 'ROC-AUC mean ± SD', 'Brier mean ± SD', 'O/E mean ± SD', 'Years'], stability_rows)}

This table is descriptive year-to-year spread, not sampling uncertainty. The same loan can appear in different annual cohorts. The 2019 selection year and 2025 final holdout remain separate from this stability summary.

## Adaptation policy comparison

The following values are unweighted means across five annual June cohorts (2020–2024). Fit time and update count are cumulative for those five simulated updates. Warning precision and recall use the fixed 2019 threshold; lead time is measured from the annual June snapshot to the event month.

{_table(['Policy', 'AUC', 'Brier', 'O/E', 'Warn precision', 'Recall', 'False alerts / 1k', 'Lead mo.', 'EL proxy error · 35% LGD', 'Updates', 'Fit sec'], policy_rows)}

### 2025 final policy holdout

{_table(['Policy', 'AUC', 'Brier', 'O/E', 'Warn precision', 'Recall', 'EL proxy error · 35% LGD', 'Updates', 'Fit sec'], final_policy_rows)}

Policy results are trade-offs, not a universal winner. Recalibration changes probabilities without refitting the features; retraining changes the fitted relationship and costs more. The drift rule asks for both distribution movement and mature outcome deterioration. Macro awareness is reported as a model specification and was not treated as an update policy. EL proxy error is the absolute gap between PD × snapshot UPB and event-positive snapshot UPB at assumed 35% LGD; it is not realized loss or default-date EAD.

## Economic-period calibration

The following annual cohort series places the economic shocks in context. Cohort rows are not independent across years because loans may recur in multiple June snapshots.

{_table(['Year', 'Cohort role', 'Observed event rate', 'Mean predicted PD', 'n', 'Events'], trend_rows)}

ALFRED unemployment level and 12-month change were added as of each 31 July scoring date. This single-series ablation is exploratory: the macro features did not consistently improve calibration and discrimination across validation periods, so they are not assumed to improve robustness in general.

## June 2026 investigation view

**Population shift:** max feature PSI {float(monitor['maxPsi']):.3f}; static score PSI {float(monitor['scorePsi']):.3f}.  
**Joint outcome guardrail:** {monitor['guardrail']}.  
**Current scored sample:** {int(current['eligibleLoans']):,} active loans, ${float(current['sampledUpb']):,.0f} sampled UPB. This is the selected Freddie Mac research sample, not the whole Freddie Mac portfolio.  
**Candidate retrain:** {float(current['candidateMeanPd']):.2%} mean PD, trained on {int(meta['currentModelTrainingRows']):,} rows from {meta['currentModelTrainingWindow']}; its June 2026 predictions have no mature outcomes.

### Largest feature distribution shifts

{_table(['Feature', 'PSI', 'Initial reference', 'June 2026'], driver_rows)}

PSI is an investigation signal, not proof of outcome deterioration. Numeric PSI uses reference quantile bins with a separate missing-value bucket; categorical PSI compares category shares. The monitoring trigger requires PSI >= 0.20 plus O/E outside [0.80, 1.25] or Brier above 1.20× the 2017–2018 reference, and at least 2,000 mature rows and 100 events.

### Expected-loss sensitivity

Amounts are `PD × current UPB × assumed LGD`; static baseline and five-year retrain-candidate predictions are shown separately.

{_table(['Assumed LGD', 'Static baseline', 'Retrain candidate'], lgd_rows)}

These amounts are not booked expected losses, IFRS 9 ECL, CECL, or a complete loss forecast. The dataset does not supply a validated LGD/EAD model for this use, so LGD is a visible scenario assumption.

## One-factor unemployment stress sensitivity

The macro-aware retrain candidate was trained on {int(stress['trainingRows']):,} mature rows ({int(stress['trainingEvents']):,} events) from {stress['trainingWindow']}. The base unemployment observation was {float(stress['baselineValue']):.1f}% for {stress['baselineObservationDate']}, available at vintage {stress['baselineDate']}. The +1 and +2 percentage-point shocks change the unemployment level only; borrower inputs and the relative year-on-year unemployment change remain fixed.

{_table(['Scenario', 'Unemployment', 'Mean PD', 'PD × UPB', 'EL proxy · 35% LGD', 'Δ EL vs baseline'], stress_rows)}

The fitted model lowers PD when unemployment is shocked upward and returns the same result for +1 and +2 percentage points. This counterintuitive, stepwise response likely reflects learned associations in a small set of annual macro periods; it fails a basic plausibility check for economic stress use and should not inform planning without conceptual-soundness review and further validation.

This deterministic one-factor sensitivity is conditional on the fitted model and is not an economic forecast or regulatory bank stress test. June 2026 outcomes are not mature, so the scenario response is unvalidated.

## Method and limitations

- Outcome: 12-month severe-delinquency/default proxy from June active-loan snapshots. Positive events include numeric delinquency statuses 03–99, `RA`, and credit-event termination codes 02, 03, and 09. Payoff code 01 is a competing no-event; codes 15, 16, and 96 are censored.
- Labels enter a simulated update only strictly after their 12-month horizon and the reporting delay. The 2026 snapshot has no mature target and is not used for performance claims.
- The data are a selected U.S. mortgage sample, not unsecured consumer loans. Results do not validate AIFUL or Japanese lending decisions.
- Economic periods are represented by annual cohorts, so there are few independent regimes. No borrower-level clustered confidence intervals are estimated here; sample sizes and event counts are shown, and year-to-year dependence limits inference.
- This report uses release 48 sample vintages 2005, 2007–2010, 2016, 2019, 2020, and 2022. The curated sample is not a representative full-market portfolio.
- Calibration drift and the decision to adapt remain human-review responsibilities. A distribution shift alone does not trigger an automatic retrain.

## Reproduction and sources

See [README](../README.md), [research design](research_design.md), [data feasibility](data_feasibility.md), and [credit-risk fundamentals](credit_risk_fundamentals.md) for environment setup, target and label clock, source audit, and the complete methodology. Source data and row-level predictions are kept outside this deliverable.

- [Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset) and [General User Guide, Release 48](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)
- [ALFRED real-time data documentation](https://fred.stlouisfed.org/docs/api/fred/alfred.html)
- [Federal Reserve SR 26-2 model-risk guidance](https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm)
"""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return {"path": str(target.resolve()), "selected_challenger": selected}


def generate_executive_report(
    experiment_dir: str | Path,
    dashboard_path: str | Path,
    output_path: str | Path,
) -> dict[str, str]:
    """Write a concise management brief from the same empirical artifacts."""
    experiment = Path(experiment_dir)
    dashboard = json.loads(Path(dashboard_path).read_text(encoding="utf-8"))
    summary = json.loads((experiment / "experiment_summary.json").read_text(encoding="utf-8"))
    policies = pd.read_csv(experiment / "adaptation_policy_metrics.csv")
    stability = pd.read_csv(experiment / "model_family_stability_summary.csv")
    final_models = pd.read_csv(experiment / "model_comparison_final_holdout.csv")
    dev = policies.loc[
        (policies["cohort"] == "policy_validation") & policies["report_year"].between(2020, 2024)
    ].groupby("policy", as_index=False).mean(numeric_only=True)
    static = dev.loc[dev["policy"] == "Static"].iloc[0]
    retrained = dev.loc[dev["policy"] == "Periodic retraining"].iloc[0]
    drift = dev.loc[dev["policy"] == "Drift-triggered adaptation"].iloc[0]
    macro = dev.loc[dev["policy"] == "Macro-aware model"].iloc[0]
    selected = summary["selected_challenger"]
    selected_holdout = final_models.loc[final_models["model"] == selected].iloc[0]
    macro_holdout = final_models.loc[
        final_models["model"].str.contains("unemployment", case=False, regex=False)
    ].iloc[0]
    best_auc_stability = stability.sort_values("mean_roc_auc", ascending=False).iloc[0]
    best_brier_stability = stability.sort_values("mean_brier").iloc[0]
    monitor = dashboard["monitor"]
    stress = dashboard["stress"]["scenarios"]
    stress_baseline, stress_one_pp, stress_two_pp = stress[0], stress[1], stress[-1]
    lgd35 = next(row for row in dashboard["current"]["lgdSensitivity"] if float(row["lgd"]) == 0.35)

    text = f"""# Executive report: credit-risk model monitoring under regime change

**Evidence date:** {dashboard['meta']['asOf']}  
**Study population:** selected Freddie Mac U.S. single-family mortgage sample  
**Purpose:** evidence-led model monitoring and update policy comparison

## Decision summary

{monitor['headline']}. In the latest mature June 2025 cohort, the static model's observed-to-expected ratio was {float(monitor['matureOe']):.2f} and Brier score was {float(monitor['matureBrier']):.4f}. The June 2026 population shows input PSI {float(monitor['maxPsi']):.2f} and static score PSI {float(monitor['scorePsi']):.2f}. Together these signals warrant analyst review under the predeclared rule. The study does not support automatic replacement; the 2026 outcome is not yet known.

## Findings

1. **ML ranked better than the WOE scorecard, but no one metric defines the best bank model.** {selected} was selected on 2019 validation by a calibration-aware rule, then reached ROC-AUC {float(selected_holdout['roc_auc']):.3f}, Brier {float(selected_holdout['brier']):.4f}, and O/E {float(selected_holdout['observed_expected']):.2f} on the untouched 2025 holdout. The 2019 scorecard/ML comparison and five-year family stability table are in the technical report.
2. **Static model-family stability is mixed across metrics.** Across 2020–24, {best_auc_stability['model']} had the highest mean AUC ({float(best_auc_stability['mean_roc_auc']):.3f}); {best_brier_stability['model']} had the lowest mean Brier ({float(best_brier_stability['mean_brier']):.4f}). These are descriptive means over five annual cohorts, not confidence intervals.
3. **Periodic retraining improved average ranking, not average probability accuracy.** Mean ROC-AUC was {float(retrained['roc_auc']):.3f} versus {float(static['roc_auc']):.3f} for static, while Brier was {float(retrained['brier']):.4f} versus {float(static['brier']):.4f}. Retraining ran 5 times and consumed {float(policies.loc[(policies['cohort'] == 'policy_validation') & (policies['policy'] == 'Periodic retraining'), 'fit_seconds'].sum()):.1f} seconds of model fitting; recalibration was much cheaper but did not consistently improve calibration across these years.
4. **The joint drift policy avoided updating on PSI alone.** It retrained in {int(policies.loc[(policies['cohort'] == 'policy_validation') & (policies['policy'] == 'Drift-triggered adaptation'), 'updates'].sum())} of 5 development years and used {float(policies.loc[(policies['cohort'] == 'policy_validation') & (policies['policy'] == 'Drift-triggered adaptation'), 'fit_seconds'].sum()):.1f} seconds of fit time. In this experiment, its average Brier was {float(drift['brier']):.4f}; it did not dominate the static or periodic policy across every metric.
5. **Macroeconomic features were not a consistent improvement.** The unemployment-aware specification had 2020–24 mean AUC {float(macro['roc_auc']):.3f} and Brier {float(macro['brier']):.4f}; its 2025 holdout Brier was {float(macro_holdout['brier']):.4f} versus {float(selected_holdout['brier']):.4f} for the selected non-macro challenger. This is evidence of period-dependent value, not a general macro benefit.
6. **Exposure impact is scenario-based.** On the sampled June 2026 UPB, the static baseline implies {_money(lgd35['amount'])} at 35% assumed LGD; the retrain candidate implies {_money(lgd35['candidateAmount'])}. The macro-aware candidate's EL proxy moves from {_money(stress_baseline['el35'])} at baseline unemployment to {_money(stress_one_pp['el35'])} at +1 pp, then {_money(stress_two_pp['el35'])} at +2 pp. PD falls as unemployment rises and is flat from +1 to +2 pp in this fitted model. That counterintuitive, stepwise response makes this an unsuitable economic stress response without further model challenge. These are PD × snapshot UPB × assumed LGD calculations, not realized loss or IFRS 9 ECL.

## Recommended analyst action

- Review the drift drivers, score distribution, latest mature outcome evidence, and segment calibration before considering an update.
- Keep the static model as the comparison control. Assess recalibration and retraining on later, untouched outcomes; record why a policy is selected.
- Treat feature drift as an early investigation signal and mature outcome metrics as delayed confirmation. A shift alone is not evidence that PD has failed.
- Do not use the macro stress response for planning: it lowers risk under higher unemployment and plateaus between +1 and +2 pp. Require conceptual-soundness review, plausible scenario behavior, and validated LGD/EAD models before financial use.

## Evidence limits

The results describe a sampled U.S. mortgage population and do not validate Japanese unsecured consumer lending or AIFUL policy. The annual periods are few and some loans recur across cohorts. The 12-month target is a severe-delinquency/default proxy. The stress test holds borrower inputs and relative unemployment momentum fixed. See [technical results](results.md), [research design](research_design.md), and [data feasibility](data_feasibility.md) for definitions, sample audit, and sources.
"""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return {"path": str(target.resolve()), "selected_challenger": selected}
