# Credit-risk model monitoring report

**Evidence date:** 31 Jul 2026  
**Source:** Freddie Mac Single-Family Loan-Level Dataset, Release 48 sample  
**Scope:** U.S. mortgage sample; not validation of AIFUL or unsecured personal loans.

## Executive finding

Static PD overpredicted the latest mature cohort as the population shifted. The latest mature cohort is June 2025; its static-model count O/E is 0.71 and Brier score is 0.0080. The 2026 June snapshot is not outcome validated. The evidence supports analyst review under the predeclared joint drift and outcome guardrail; it does not authorize automatic model replacement.

The selected challenger was **CatBoost**. Selection used the 2019 validation sample: among LightGBM and CatBoost within 0.01 ROC-AUC of the best challenger, choose the lower Brier score. The 2025 cohort remained the final labelled holdout. Its event rate was 1.02% (1,153 events in 113,250 loans).

## Model comparison

The early-warning cut-off was frozen at the 95th percentile of the selected baseline score on 2019 validation (PD 2.2266%). AUC measures ranking; Brier and O/E assess probability quality. The 2025 results were not used to choose a model or threshold.

### 2019 model-selection validation

| Model | n / events | ROC-AUC | PR-AUC | Brier | O/E | Fit sec |
| --- | --- | --- | --- | --- | --- | --- |
| WOE scorecard | 90,789 / 2,317 | 0.725 | 0.075 | 0.0247 | 2.73 | 2.6 |
| Logistic regression | 90,789 / 2,317 | 0.759 | 0.173 | 0.0232 | 2.22 | 3.7 |
| LightGBM | 90,789 / 2,317 | 0.771 | 0.202 | 0.0227 | 2.39 | 5.1 |
| CatBoost | 90,789 / 2,317 | 0.777 | 0.203 | 0.0226 | 2.16 | 67.5 |
| CatBoost + unemployment ALFRED | 90,789 / 2,317 | 0.768 | 0.203 | 0.0228 | 2.89 | 79.1 |

### 2025 final holdout

| Model | n / events | ROC-AUC | PR-AUC | Brier | O/E |
| --- | --- | --- | --- | --- | --- |
| WOE scorecard | 113,250 / 1,153 | 0.745 | 0.041 | 0.0101 | 0.91 |
| Logistic regression | 113,250 / 1,153 | 0.860 | 0.248 | 0.0086 | 0.94 |
| LightGBM | 113,250 / 1,153 | 0.892 | 0.324 | 0.0080 | 0.82 |
| CatBoost | 113,250 / 1,153 | 0.892 | 0.339 | 0.0080 | 0.71 |
| CatBoost + unemployment ALFRED | 113,250 / 1,153 | 0.892 | 0.339 | 0.0079 | 1.03 |

### Static model-family stability, 2020–2024

Each base model was fit once using the common initial window and scored on the same five annual June cohorts. Entries are unweighted annual mean ± sample standard deviation.

| Model | ROC-AUC mean ± SD | Brier mean ± SD | O/E mean ± SD | Years |
| --- | --- | --- | --- | --- |
| CatBoost | 0.875 ± 0.012 | 0.0092 ± 0.0048 | 0.93 ± 0.32 | 5 |
| CatBoost + unemployment ALFRED | 0.874 ± 0.011 | 0.0092 ± 0.0049 | 1.13 ± 0.20 | 5 |
| LightGBM | 0.876 ± 0.011 | 0.0093 ± 0.0050 | 1.07 ± 0.35 | 5 |
| Logistic regression | 0.855 ± 0.016 | 0.0098 ± 0.0052 | 1.14 ± 0.31 | 5 |
| WOE scorecard | 0.783 ± 0.042 | 0.0117 ± 0.0075 | 1.36 ± 0.71 | 5 |

This table is descriptive year-to-year spread, not sampling uncertainty. The same loan can appear in different annual cohorts. The 2019 selection year and 2025 final holdout remain separate from this stability summary.

## Adaptation policy comparison

The following values are unweighted means across five annual June cohorts (2020–2024). Fit time and update count are cumulative for those five simulated updates. Warning precision and recall use the fixed 2019 threshold; lead time is measured from the annual June snapshot to the event month.

| Policy | AUC | Brier | O/E | Warn precision | Recall | False alerts / 1k | Lead mo. | EL proxy error · 35% LGD | Updates | Fit sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Static | 0.875 | 0.0092 | 0.93 | 14.3% | 62.3% | 52.0 | 4.40 | $40,126,417 | 0 | 0.0 |
| Periodic recalibration | 0.875 | 0.0093 | 0.79 | 12.0% | 67.9% | 94.0 | 4.58 | $74,147,569 | 5 | 0.1 |
| Periodic retraining | 0.886 | 0.0092 | 0.83 | 13.3% | 68.3% | 80.2 | 4.59 | $66,257,803 | 5 | 170.2 |
| Drift-triggered adaptation | 0.880 | 0.0093 | 0.86 | 13.9% | 65.4% | 66.9 | 4.50 | $59,451,441 | 3 | 95.1 |
| Macro-aware model | 0.874 | 0.0092 | 1.13 | 14.4% | 60.1% | 45.2 | 4.29 | $24,908,204 | 0 | 0.0 |

### 2025 final policy holdout

| Policy | AUC | Brier | O/E | Warn precision | Recall | EL proxy error · 35% LGD | Updates | Fit sec |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Static | 0.892 | 0.0080 | 0.71 | 7.8% | 71.9% | $45,553,137 | 0 | 0.0 |
| Periodic recalibration | 0.892 | 0.0079 | 0.91 | 10.2% | 67.8% | $14,385,103 | 1 | 0.0 |
| Periodic retraining | 0.906 | 0.0079 | 1.04 | 17.9% | 65.7% | $9,486,077 | 1 | 38.6 |
| Drift-triggered adaptation | 0.906 | 0.0079 | 1.04 | 17.9% | 65.7% | $9,486,077 | 1 | 37.7 |
| Macro-aware model | 0.892 | 0.0079 | 1.03 | 13.3% | 64.5% | $2,619,035 | 0 | 0.0 |

Policy results are trade-offs, not a universal winner. Recalibration changes probabilities without refitting the features; retraining changes the fitted relationship and costs more. The drift rule asks for both distribution movement and mature outcome deterioration. Macro awareness is reported as a model specification and was not treated as an update policy. EL proxy error is the absolute gap between PD × snapshot UPB and event-positive snapshot UPB at assumed 35% LGD; it is not realized loss or default-date EAD.

## Economic-period calibration

The following annual cohort series places the economic shocks in context. Cohort rows are not independent across years because loans may recur in multiple June snapshots.

| Year | Cohort role | Observed event rate | Mean predicted PD | n | Events |
| --- | --- | --- | --- | --- | --- |
| 2019 | Model selection validation | 2.55% | 1.18% | 90,789 | 2,317 |
| 2020 | Policy validation | 2.84% | 1.89% | 117,818 | 3,351 |
| 2021 | Policy validation | 0.76% | 0.94% | 108,789 | 829 |
| 2022 | Policy validation | 0.74% | 0.85% | 108,807 | 810 |
| 2023 | Policy validation | 0.87% | 1.22% | 129,906 | 1,132 |
| 2024 | Policy validation | 1.07% | 1.40% | 121,922 | 1,303 |
| 2025 | Final holdout | 1.02% | 1.44% | 113,250 | 1,153 |

ALFRED unemployment level and 12-month change were added as of each 31 July scoring date. This single-series ablation is exploratory: the macro features did not consistently improve calibration and discrimination across validation periods, so they are not assumed to improve robustness in general.

## June 2026 investigation view

**Population shift:** max feature PSI 4.210; static score PSI 0.177.  
**Joint outcome guardrail:** O/E 0.71 outside [0.80, 1.25].  
**Current scored sample:** 104,849 active loans, $22,480,204,072 sampled UPB. This is the selected Freddie Mac research sample, not the whole Freddie Mac portfolio.  
**Candidate retrain:** 0.97% mean PD, trained on 469,424 rows from 2021–2024 mature June cohorts as of 31 Jul 2026; its June 2026 predictions have no mature outcomes.

### Largest feature distribution shifts

| Feature | PSI | Initial reference | June 2026 |
| --- | --- | --- | --- |
| loan age months | 4.210 | 30.19 mean | 79.67 mean |
| remaining months | 3.015 | 293.15 mean | 251.19 mean |
| current rate | 1.803 | 5.56 mean | 4.20 mean |
| original rate | 1.731 | 5.60 mean | 4.21 mean |
| channel | 1.075 | R · 52.5% | R · 56.7% |
| original dti | 0.418 | 34.77 mean | 35.07 mean |
| original upb | 0.371 | 180649.33 mean | 262912.11 mean |
| current upb | 0.140 | 169831.69 mean | 214405.52 mean |

PSI is an investigation signal, not proof of outcome deterioration. Numeric PSI uses reference quantile bins with a separate missing-value bucket; categorical PSI compares category shares. The monitoring trigger requires PSI >= 0.20 plus O/E outside [0.80, 1.25] or Brier above 1.20× the 2017–2018 reference, and at least 2,000 mature rows and 100 events.

### Expected-loss sensitivity

Amounts are `PD × current UPB × assumed LGD`; static baseline and five-year retrain-candidate predictions are shown separately.

| Assumed LGD | Static baseline | Retrain candidate |
| --- | --- | --- |
| 20% | $75,778,375 | $46,031,725 |
| 35% | $132,612,157 | $80,555,519 |
| 50% | $189,445,938 | $115,079,312 |

These amounts are not booked expected losses, IFRS 9 ECL, CECL, or a complete loss forecast. The dataset does not supply a validated LGD/EAD model for this use, so LGD is a visible scenario assumption.

## One-factor unemployment stress sensitivity

The macro-aware retrain candidate was trained on 469,424 mature rows (4,074 events) from 2021–2024 mature June cohorts as of 31 Jul 2026. The base unemployment observation was 4.2% for 2026-06-01, available at vintage 2026-07-31. The +1 and +2 percentage-point shocks change the unemployment level only; borrower inputs and the relative year-on-year unemployment change remain fixed.

| Scenario | Unemployment | Mean PD | PD × UPB | EL proxy · 35% LGD | Δ EL vs baseline |
| --- | --- | --- | --- | --- | --- |
| ALFRED baseline | 4.2% | 0.99% | $231,685,746 | $81,090,011 | — |
| Unemployment +1 pp | 5.2% | 0.94% | $217,253,844 | $76,038,846 | -5,051,165 |
| Unemployment +2 pp | 6.2% | 0.94% | $217,253,844 | $76,038,846 | -5,051,165 |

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
