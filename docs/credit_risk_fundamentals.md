# Credit risk and model-monitoring fundamentals

This note defines the terms and decisions used in the project. It is a learning guide, not a statement of AIFUL policy or a regulatory interpretation.

## Credit risk building blocks

**Probability of default (PD)** is the probability of a defined default event over a stated horizon, using information available at a stated observation time. The event, horizon, population, and information date belong in the model definition. Basel's IRB framework generally uses a one-year PD for the relevant borrower grade or retail pool; a research model with a different horizon is allowed as an experiment, but it must not be labelled a one-year PD.

For Freddie Mac, the practical outcome will be defined as **12-month risk of severe delinquency/default proxy** from monthly performance records. The exact event will be frozen from the official delinquency-status and foreclosure/termination fields after inspecting the sample. This is not automatically the same as a lender's legal/regulatory definition of default.

**Loss given default (LGD)** is the fraction of exposure not recovered after default. **Exposure at default (EAD)** is the outstanding balance when default happens. A common expected-loss identity is:

```text
Expected Loss = PD × EAD × LGD
```

This project focuses on PD. For financial sensitivity, it may multiply predicted 12-month PD by current unpaid principal balance and a range of assumed LGDs. That is an illustrative risk-exposure calculation, not IFRS 9 expected credit loss, CECL, a regulatory capital estimate, or a booked loss forecast. Any LGD assumption must be visible and tested as a range.

## A score is not a probability

Discrimination asks whether a model ranks future defaulters above non-defaulters. ROC-AUC, Gini (`2 × AUC − 1`), and KS measure ranking/separation. PR-AUC is useful when the event is uncommon, but its baseline changes with the event rate.

Calibration asks whether probabilities match observed frequencies. If a group receives a 10% prediction, roughly 10% of comparable cases should experience the defined event over the same horizon. Assess it with a reliability plot, Brier score, log loss, observed-to-expected (O/E) ratio, and calibration intercept/slope. AUC can remain high while PDs are systematically too low or too high; banks need probabilities for pricing, limits, provisions, and portfolio loss estimates.

An interpretable WOE/IV scorecard transforms predictor bands to weight-of-evidence values and fits a logistic model. One common convention is `WoE = log(% non-defaults / % defaults)`; implementations sometimes reverse the sign. The convention must be documented. Fit bin cut points and WOE values using training data only, freeze them for later periods, and report monotonicity and sparse-bin handling. Information Value is a descriptive training-sample statistic, not proof of causal impact or stable performance.

Plain logistic regression is a useful benchmark. Gradient-boosted trees such as LightGBM and CatBoost can model nonlinearities and interactions, but their probability estimates still need temporal calibration checks. Complexity is justified only when it adds stable, calibrated value beyond the scorecard.

## Three different forms of change

1. **Data-quality drift:** schema, definitions, units, missingness, or freshness changed. Resolve the data problem before evaluating model performance.
2. **Population / covariate drift:** the distribution of inputs or scores changed (`P(X)`). PSI/CSI, KS, Wasserstein distance, and score-distribution plots can detect this without waiting for labels.
3. **Outcome / concept drift:** the relationship between inputs and defaults changed (`P(Y|X)`), or the default rate changed (`P(Y)`). Calibration, discrimination, Brier, and realized loss checks need outcomes.

PSI and CSI are diagnostics for distribution change. A high value does not prove that PD predictions are inaccurate; a low value does not guarantee that the relationship to default is stable. Common PSI bands such as 0.10 or 0.25 are conventions, not universal statistical decision rules. Use fixed reference bins, show sample sizes, account for uncertainty, and set action limits to the portfolio's risk appetite. A recent critical review of stability testing for credit scorecards discusses the assumptions behind PSI and alternatives.

## Detect first, adapt when evidence supports it

The monitoring loop is:

```text
validate data → score exposures → inspect distribution shifts → wait for outcomes → assess calibration and discrimination → approve an update → validate the update on later data
```

Unlabelled drift can raise a review alert early. It should not automatically trigger a retrain: an input shift can be harmless, and retraining without mature outcomes can make the model follow noise. Label-based performance can only be assessed after the event window and reporting lag close.

**Static model:** preserve the original model as a control.  
**Recalibration:** adjust the mapping from old score to probability. Intercept-only updating can correct a portfolio-wide level shift while largely preserving ranking. Intercept-plus-slope updating can also temper predictions that are too extreme or too compressed. Fit the update on mature, prior outcomes, then measure it on a later, untouched cohort.  
**Retraining:** refit the predictor-to-risk relationship. It can address changed relationships but needs more data and renewed feature, stability, calibration, and governance checks.  
**Drift-triggered policy:** use an observable trigger to convene review; distinguish an early feature alert from an outcome-confirmed update.  
**Macroeconomic-aware specification:** adds economic inputs. It is a model-design choice, not an adaptation policy; compare it separately or cross it with the adaptation policy in a controlled experiment.

The 2026 U.S. interagency model-risk guidance (SR 26-2) emphasizes risk-based ongoing monitoring, outcomes analysis, and deciding whether adjustment, recalibration, or redevelopment is warranted by evidence. It supersedes U.S. SR 11-7. This is useful governance context, not a rule that applies directly to AIFUL in Japan. The EBA loan-origination guidelines likewise discuss monitoring over the credit lifecycle, but are EU guidance.

## Point-in-time testing and delayed labels

Never let a historical decision use information that was unavailable on that date. For the Freddie Mac performance file, the official guide says monthly delinquency status is disclosed on a one-month reporting lag. The observation period and its public/usable date must therefore be separate fields.

For a 12-month outcome, a snapshot at month `t` is not fully labelled until the next 12 months have elapsed and the relevant reports have arrived. A model update at date `d` can use only rows whose outcome-availability date is on or before `d`. A temporal evaluation should preserve this clock, use later windows for evaluation, and avoid placing overlapping snapshots from the same loan on both sides of a split unless the dependence is explicitly handled. Use loan-level grouped uncertainty intervals when monthly rows repeat the same loan.

Macroeconomic series have their own release and revision clocks. FRED shows the latest available history; ALFRED archives the values and real-time periods available at historical dates. Use an as-of join by release/availability date, not merely by observation month. If true vintage data are unavailable, label that limitation and do not call the result a strict point-in-time macro backtest.

## Why the best AUC may not be the best bank model

The model choice is multi-objective. A candidate should be compared on:

- ranking quality (ROC-AUC, PR-AUC, Gini, KS);
- probability quality (Brier, O/E, calibration curve/intercept/slope);
- stability across time and segments (PSI/CSI plus realized outcome metrics);
- alert usefulness (lead time, precision/recall, false-alert load, where labels permit);
- financial sensitivity (`PD × EAD × assumed LGD` with uncertainty);
- update burden (runtime, label volume required, number of triggered reviews, and governance effort);
- interpretability and reproducibility.

Do not select a model on one AUC ranking. A higher AUC does not compensate for unusable PD calibration, unstable cohort behaviour, late alerts, or update cost that exceeds the business benefit.

## Evidence and jurisdiction references

- [Basel Framework, CRE32](https://www.bis.org/committees/bcbs/basel-framework/81396/chapter.pdf?version=2023-01-01): risk-component definitions, including one-year PD in the IRB context.
- [Federal Reserve SR 26-2](https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm): current U.S. interagency model-risk guidance, issued 17 April 2026 and superseding SR 11-7.
- [EBA Guidelines on loan origination and monitoring](https://eba.europa.eu/activities/single-rulebook/regulatory-activities/credit-risk/guidelines-loan-origination-and-monitoring): EU guidance on origination governance and lifecycle monitoring.
- [ALFRED documentation](https://fred.stlouisfed.org/docs/api/fred/alfred.html): historical release and revision vintages for economic data.
- [Critical review of stability testing in credit risk scoring](https://arxiv.org/abs/2303.01227): discussion of PSI and alternative stability tests.
- [Recalibration methods for improved utility of risk scores](https://pmc.ncbi.nlm.nih.gov/articles/PMC8977399/): statistical description of intercept/slope recalibration; clinical domain, so its model mathematics is used here only as a generic risk-prediction method.
