# Research design

## Scope and claim

**Main question:** How can a credit-risk model remain reliable as economic conditions and borrower behaviour change, and which evidence-based adaptation policy works best?

The primary empirical study uses Freddie Mac's public Single-Family Loan-Level Dataset because it has actual calendar vintages and monthly loan performance. It can support a point-in-time monitoring loop and borrower-level early-warning analysis. The study is therefore an empirical **mortgage** risk project. Results are not validation evidence for AIFUL's Japanese unsecured personal-loan portfolio. The separate LendingClub audit supplies consumer-loan context; it is not pooled with the Freddie Mac sample. The acquired Release 48 sample includes origination vintages 2005, 2007–2010, 2016, 2019, 2020, and 2022.

## Unit, event, and horizon

The main unit is an active loan-month snapshot. The outcome is whether the loan enters **90+ days delinquent or a credit-event termination within the following 12 months**. Numeric delinquency statuses 03–99, status `RA`, and zero-balance codes 02 (third-party sale), 03 (short sale), and 09 (REO disposition) are positive events. Code 01 payoff/maturity before an event is a competing no-event outcome. Codes 15, 16, and 96 are censored because they leave the observed pool without a comparable credit-event label. The target is a severe-delinquency/default-risk proxy for research; it must not be called AIFUL default or a universal legal default definition.

For each snapshot, predictors must be known by the data's usable date. Current balance, loan age, current delinquency state, and allowed loan attributes can be candidate predictors. Post-event status, future balances, foreclosure/termination outcomes, and realized loss fields are labels or outcomes only. The target is 0 if the loan remains free of the event for the horizon or pays off before the event; the payoff handling will be verified from the monthly sequence and documented as a competing event.

The public file's reported monthly delinquency status arrives with a one-month lag. A June 1 snapshot is treated as available at July 31. Its target uses the next 12 reported months and becomes usable at the end of July in the next year. The panel carries `report_month`, `decision_date`, and `outcome_available_date`. Update eligibility is strictly earlier than the update date, so a label that matures on the same day is not used in that day's fit. An event date and month-to-event are retained for early-warning lead-time evaluation.

## Data scope and economic regimes

Use the official **sample** rather than all 56 million mortgages. Freddie Mac documents 50,000 sampled loans per full origination vintage year. The exact vintage years, loan filters, sample release, and file hashes must be frozen before modeling. A target year set should retain enough pre- and post-shock periods to compare the 2008 recession and the 2020 shock, subject to the sample actually available. Do not select years after seeing model performance.

Use two views of economic conditions:

- predeclared historical regime groups for presentation, with definitions sourced and dates fixed before the results are examined;
- point-in-time macro features with release dates and historical vintages. The implemented ablation uses the unemployment rate level and its 12-month change as available in ALFRED on each July 31 scoring date. Other candidate series were not added where historical ALFRED vintages did not cover the full study window.

The macro ablation compares identical model and validation settings with and without those two unemployment features. Economic variables are explanatory signals, not causal interventions. Use ALFRED point-in-time values where available; align on when the value was released, not just the month the value describes. The macro comparison is limited by only one annual snapshot per calendar year and a single source series, so it is exploratory rather than a broad claim that macro data always improve PD.

## Models and adaptation policies

### Model families

Compare a WOE/IV logistic scorecard and plain logistic regression against LightGBM and CatBoost. Use identical loan-month split dates and comparable, predeclared predictor groups. Fit all transformations, bins, imputation, and encodings using training data only. Do not use deep learning or agentic components.

The main adaptation experiment can focus on the interpretable scorecard and one well-performing ML challenger, while the four-family comparison answers the scorecard-versus-ML question. Choose the representative ML challenger using validation evidence across calibration, discrimination, stability, runtime, and interpretability—not AUC alone.

### Update policies

1. **Static:** leave the initial model and probability mapping unchanged.
2. **Periodic recalibration:** at a fixed calendar interval, update intercept and slope on recent mature outcomes while holding base-model ranking fixed; evaluate the updated mapping on a later, untouched period.
3. **Periodic retraining:** refit the base model on a predeclared rolling window of outcomes that were mature by that update date.
4. **Drift-triggered policy:** feature/score drift (such as PSI/CSI crossing a threshold with sufficient sample size) raises an immediate investigation alert. It does not by itself prove deterioration or authorize automatic retraining. A model update is triggered only when the most recent mature outcome window also breaches a predeclared calibration/performance guardrail and enough labelled loans are available.

Macroeconomic awareness is a separate model-specification factor, not a fifth update policy. Keep the no-macro and macro-aware tests comparable.

## Validation protocol

Use one June snapshot per loan per year. The initial model fit is as of July 31, 2016; model selection uses 2019; adaptation policy evaluation uses 2020–2024; 2025 is the untouched final labelled holdout. The 2026 June population is used only for current-state monitoring and prediction because its 12-month outcome has not matured. Respect the monthly reporting delay and 12-month target horizon. A loan can appear in different yearly cohorts because servicing history is available in a live monitoring setting; update fits use only fully matured labels strictly before each decision date. Sample sizes and event counts accompany rates. Inference remains subject to repeated-loan dependence and the small number of distinct calendar/macro periods.

Model comparison fits a WOE/IV scorecard, plain logistic regression, LightGBM, and CatBoost on the same initial mature sample. Among LightGBM and CatBoost, the selected challenger must be within 0.01 validation ROC-AUC of the best; among those, the lower 2019 Brier score wins. This prevents a single AUC ranking from deciding model suitability. The early-warning threshold is the top 5% risk score on 2019 validation and is held fixed afterward.

The predeclared drift rule raises an adaptation only when the maximum of numeric/categorical input PSI and static score-distribution PSI is at least 0.20 **and** mature static-model outcomes show count O/E outside [0.80, 1.25] or Brier score above 1.20 times the 2017–2018 reference, with at least 2,000 mature rows and 100 events. A triggered response retrains on the same five-year mature window as periodic retraining. PSI 0.20 is a project investigation threshold, not a universal supervisory standard. A PSI breach alone results in monitoring, not adaptation.

Metrics are grouped by what they answer:

| Dimension | Measures |
| --- | --- |
| Discrimination | ROC-AUC, PR-AUC, Gini, KS |
| Probability calibration | Brier score, O/E ratio, calibration intercept and slope, reliability plot |
| Stability | fixed-bin score PSI, feature CSI/PSI, macro-regime and segment comparisons |
| Early warning | per-snapshot warning precision/recall, false alerts per 1,000 active loans, lead time to the defined event |
| Operational cost | training/update time, labelled sample size required, number of updates and review alerts |
| Financial sensitivity | predicted default exposure (`PD × current UPB`) and expected-loss proxy under explicit LGD scenarios |

Report confidence intervals or cohort sizes beside rates. Treat standard PSI cutoffs as investigation heuristics, not universal proof thresholds. Pre-register all update windows, triggers, and minimum sample sizes.

## Expected-loss proxy

For each active loan-month, calculate a scenario amount `predicted 12-month PD × current UPB × assumed LGD`. Show a small range of LGD assumptions, and report both aggregate amount and error versus realized event rate/exposure. If an official realized-loss field is used for descriptive comparison, keep it out of PD features and do not imply that this estimates an IFRS 9 allowance. EAD/LGD model development is outside this project's scope.

An exploratory one-factor macro stress sensitivity changes the ALFRED unemployment level by +1 and +2 percentage points on the June 2026 snapshot while holding borrower inputs and the relative 12-month unemployment change fixed. It reports the model-implied PD and PD-weighted UPB under a 35% LGD assumption. This conditional sensitivity is not an economic forecast, causal estimate, correlated macro scenario, or regulatory bank stress test; the 2026 outcomes have not matured.

## Scope gates before empirical claims

1. Obtain an authorized Freddie Mac sample and record its release, file layout, coverage, hash, and applicable terms.
2. Audit dates, loan identifiers, missing/sentinel values, duplicate snapshots, delinquency codes, zero-balance codes, and the one-month report delay.
3. Freeze target mapping, event horizon, censoring/payoff rule, predictor availability, vintage window, macro release rule, and validation dates.
4. Run the complete walk-forward process with mature labels; retain one untouched final period.
5. Label any dashboard demo built from synthetic rows as synthetic, and label any unexecuted experiment as untested. Do not create empirical claims from synthetic or cross-sectional UCI records.

## Business interpretation

The dashboard should help a model validator answer four questions: Are the data still valid? Has the score/input population changed? What do the most recent mature outcomes say about the PD model? Is there enough evidence to recalibrate, retrain, or leave the model alone? The system should preserve a static baseline and an audit trail of dates, triggers, training data, and update decisions. It is decision support, not autonomous credit approval or automatic production deployment.

## References

- [Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset) and [General User Guide, Release 48](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf): quarterly origination files, monthly performance files, 50,000-loan annual sample, cutoff dates, and reporting lag.
- [ALFRED](https://fred.stlouisfed.org/docs/api/fred/alfred.html): archived economic-data vintages and revisions.
- [Federal Reserve SR 26-2](https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm): current U.S. interagency model-risk guidance.
- [U.S. National Bureau of Economic Research business-cycle dates](https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions): use only if those recession labels are part of the prespecified regime analysis.
