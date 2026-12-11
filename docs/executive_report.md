# Executive report: credit-risk model monitoring under regime change

**Evidence date:** 31 Jul 2026  
**Study population:** selected Freddie Mac U.S. single-family mortgage sample  
**Purpose:** evidence-led model monitoring and update policy comparison

## Decision summary

Static PD overpredicted the latest mature cohort as the population shifted. In the latest mature June 2025 cohort, the static model's observed-to-expected ratio was 0.71 and Brier score was 0.0080. The June 2026 population shows input PSI 4.21 and static score PSI 0.18. Together these signals warrant analyst review under the predeclared rule. The study does not support automatic replacement; the 2026 outcome is not yet known.

## Findings

1. **ML ranked better than the WOE scorecard, but no one metric defines the best bank model.** CatBoost was selected on 2019 validation by a calibration-aware rule, then reached ROC-AUC 0.892, Brier 0.0080, and O/E 0.71 on the untouched 2025 holdout. The 2019 scorecard/ML comparison and five-year family stability table are in the technical report.
2. **Static model-family stability is mixed across metrics.** Across 2020–24, LightGBM had the highest mean AUC (0.876); CatBoost had the lowest mean Brier (0.0092). These are descriptive means over five annual cohorts, not confidence intervals.
3. **Periodic retraining improved average ranking, not average probability accuracy.** Mean ROC-AUC was 0.886 versus 0.875 for static, while Brier was 0.0092 versus 0.0092. Retraining ran 5 times and consumed 170.2 seconds of model fitting; recalibration was much cheaper but did not consistently improve calibration across these years.
4. **The joint drift policy avoided updating on PSI alone.** It retrained in 3 of 5 development years and used 95.1 seconds of fit time. In this experiment, its average Brier was 0.0093; it did not dominate the static or periodic policy across every metric.
5. **Macroeconomic features were not a consistent improvement.** The unemployment-aware specification had 2020–24 mean AUC 0.874 and Brier 0.0092; its 2025 holdout Brier was 0.0079 versus 0.0080 for the selected non-macro challenger. This is evidence of period-dependent value, not a general macro benefit.
6. **Exposure impact is scenario-based.** On the sampled June 2026 UPB, the static baseline implies $132,612,157 at 35% assumed LGD; the retrain candidate implies $80,555,519. The macro-aware candidate's EL proxy moves from $81,090,011 at baseline unemployment to $76,038,846 at +1 pp, then $76,038,846 at +2 pp. PD falls as unemployment rises and is flat from +1 to +2 pp in this fitted model. That counterintuitive, stepwise response makes this an unsuitable economic stress response without further model challenge. These are PD × snapshot UPB × assumed LGD calculations, not realized loss or IFRS 9 ECL.

## Recommended analyst action

- Review the drift drivers, score distribution, latest mature outcome evidence, and segment calibration before considering an update.
- Keep the static model as the comparison control. Assess recalibration and retraining on later, untouched outcomes; record why a policy is selected.
- Treat feature drift as an early investigation signal and mature outcome metrics as delayed confirmation. A shift alone is not evidence that PD has failed.
- Do not use the macro stress response for planning: it lowers risk under higher unemployment and plateaus between +1 and +2 pp. Require conceptual-soundness review, plausible scenario behavior, and validated LGD/EAD models before financial use.

## Evidence limits

The results describe a sampled U.S. mortgage population and do not validate Japanese unsecured consumer lending or AIFUL policy. The annual periods are few and some loans recur across cohorts. The 12-month target is a severe-delinquency/default proxy. The stress test holds borrower inputs and relative unemployment momentum fixed. See [technical results](results.md), [research design](research_design.md), and [data feasibility](data_feasibility.md) for definitions, sample audit, and sources.
