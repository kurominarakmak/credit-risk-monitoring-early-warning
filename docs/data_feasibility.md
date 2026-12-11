# Data feasibility and selection

**Audit date:** 11 December 2026  
**Decision status:** Freddie Mac is selected for the core monthly monitoring experiment (owner's choice). LendingClub remains a separate consumer-personal-loan reference; the two populations will not be pooled.

## Decision criteria

The central study is about detecting deterioration and choosing a model update under a real information clock. A usable primary dataset therefore needs borrower-level origination features, an outcome that can be observed, and a genuine calendar date. Repeated payment snapshots would also be needed for account-level delinquency early warning, roll rates, and cure rates. Economic variables must be joined without using releases or revisions that were unavailable at the simulated decision date.

The data are not combined across products. A mortgage portfolio and an unsecured personal-loan portfolio have different underwriting, collateral, default processes, and loss economics; pooling them would make the results hard to interpret.

## Candidate audit

| Dataset | What it supports | Main limitation for this study | Access and use |
| --- | --- | --- | --- |
| Home Credit Default Risk | Large, relational application and prior-credit/payment tables; useful for cross-sectional PD development and relational ETL. | The supplied tables use dates relative to the current application and do not provide a genuine calendar origination timestamp. That prevents defensible out-of-time splits and calendar macro joins. The competition sample is selected and must not be mistaken for a full lender portfolio. | Competition data require a Kaggle account and acceptance of the rules. No Kaggle credentials are present in this environment. Do not redistribute the competition files. [Kaggle competition](https://www.kaggle.com/competitions/home-credit-default-risk/data)
| UCI Default of Credit Card Clients | A small, clean benchmark for feature processing, scorecard/ML comparisons, and calibration code. The official record reports 30,000 observations, 23 explanatory variables, and no missing values. | It describes one Taiwanese credit-card observation period: repayment history from April to September 2005 and a next-month default target. It has no origination calendar sequence, so it cannot support regime analysis or out-of-time monitoring. | Downloaded for audit. CC BY 4.0 with attribution. [UCI record](https://archive.ics.uci.edu/dataset/350/defaultofcreditcardclients)
| Freddie Mac Single-Family Loan-Level Dataset | The strongest longitudinal source: monthly mortgage performance, actual calendar vintages from 1999 onward, and a 50,000-loan-per-year sample. It can support delinquency transitions and long-horizon regime monitoring. | It is residential mortgage credit, not unsecured consumer lending. Its credit/default and loss processes are not transferable to AIFUL's consumer-loan book without a separate validation. | Registration is required. Non-commercial academic/research use is free under the terms; commercial redistribution requires a licence. Full data are very large. [Official dataset page](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset) · [user guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)
| LendingClub personal-loan data | The closest product match among the candidates: U.S. consumer personal loans, genuine funded-month field (`issue_d`), and final loan outcomes. A research-curated derivative has 1,347,681 terminal records, keeps application-time features, and excludes lender-generated grade/rate fields that would leak the incumbent decision process into a granting model. | The curated file is a final-status snapshot, not a monthly account panel. It cannot support borrower-level DPD prediction, roll rates, or cure rates. Non-terminal loans are excluded, so recent-vintage selection and outcome maturity must be audited. The derivative also omits loan term and outcome-availability date, limiting a strict as-of adaptation backtest. The original source covers 2007–2018 and is older than current consumer-credit conditions. | The original Kaggle page is gated by sign-in. A 167.5 MB research-curated derivative is available on Zenodo under CC BY 4.0; it is a filtered derivative, not the complete Kaggle file. [Original Kaggle dataset](https://www.kaggle.com/datasets/wordsforthewise/lending-club) · [Zenodo derivative and data dictionary](https://doi.org/10.5281/zenodo.11295916)
| FRED and ALFRED | Monthly unemployment, inflation, and policy-rate series can contextualize loan cohorts. ALFRED preserves historical releases and revisions. | Latest-vintage FRED values can include later revisions and publication lag. Joining the latest series to earlier loan dates without a point-in-time rule creates look-ahead. | Public series pages/downloads; FRED API access may require a key. Prefer ALFRED vintages and an explicit availability date. [FRED](https://fred.stlouisfed.org/) · [ALFRED API documentation](https://fred.stlouisfed.org/docs/api/fred/alfred.html)

## UCI audit actually run

The UCI file was downloaded and read from its published XLS archive. The workbook has 30,000 rows and 25 columns: 23 model variables, one identifier, and one target. There are zero missing cells, zero duplicate rows, and zero duplicate IDs. The target `default payment next month` has 6,636 positives (22.12%). The file has no date/origination column. `EDUCATION` includes values 0, 5, and 6 beyond the labels commonly described in the data notes; `MARRIAGE` includes 0 and 3. Those categories need an explicit cleaning rule before fitting a model. These facts make UCI useful for validating data and model code, but not for any temporal or economic-regime claim.

The downloaded copy is kept in the workspace's temporary `work/` area, not bundled into the deliverable. The final repository should download it reproducibly and retain attribution.

## LendingClub derivative audit actually run

The Zenodo CSV was downloaded into `work/` and scanned with Polars. It has 1,347,681 rows, 15 columns, unique loan IDs, no unparsed `issue_d` values, and issue months from June 2007 through December 2018. The binary `Default` target is 269,249 positives (19.98%). The file has no `term`, `loan_status`, monthly payment path, or label-availability date. `desc` is null for 1,228,580 rows (91.2%); `title` is null for 16,656 rows (1.2%); `zip_code` has one null and 946 distinct values. `dti_n` reaches 999, which needs checking as a sentinel/invalid ratio before modeling. `fico_n` lies between 612 and 847.5; loan amounts range from $500 to $40,000.

The terminal-only selection is visible in vintage counts and outcome rates: there are 599 observations in 2007, 2,393 in 2008, 375,543 in 2015, and only 56,160 in 2018; the terminal default rate falls from 23.3% in 2016 to 15.8% in 2018. These are properties of the filtered file, not portfolio default-rate estimates. The late-vintage decline is consistent with right-censoring/selection of only loans that had reached a final status by the data snapshot. Do not treat it as a true risk improvement.

Without contractual term or event dates, a reliable loan-by-loan label-maturity clock cannot be reconstructed from this derivative. A conservative 60-month maturity rule could be applied to the funded month, but that is an explicit assumption and would leave very little matured history available at early as-of dates. The complete Kaggle file is preferable if its term field can be acquired under its rules. The full file still does not contain a complete monthly payment panel, so it would not fix borrower-level DPD early warning.

## Primary dataset decision

The project owner selected Freddie Mac to prioritize empirical evidence for monthly monitoring and early warning, accepting the mortgage-product mismatch. The core analysis is a mortgage model-monitoring study. It must not be described as a validation of AIFUL's Japanese unsecured personal-loan models. Freddie Mac's official guide documents monthly performance files and a sample of 50,000 loans per full vintage year. The acquired Release 48 files run through June 2026. Monthly delinquency reporting is itself lagged by one month, which is reflected in the as-of clock.

The selected sample years were fixed before model comparison: 2005, 2007, 2008, 2009, 2010, 2016, 2019, 2020, and 2022. Each contributes 50,000 sampled loans. The authorized Clarity download is local only; source files, normalized rows, and row-level experiment predictions are excluded from the deliverable.

## Acquired Freddie Mac audit

The selected Release 48 files parsed to the published 31-column origination and 35-column performance layouts. They contain 450,000 unique loan identifiers and 26,140,370 monthly records. No origination identifiers or loan-month keys are duplicated. Coverage ranges from January 2005 through June 2026. An ordered monthly check found 79 nonconsecutive loan-month steps across the panel, with a maximum 57-month gap. Feature lags and forward outcomes require exact calendar-month matches; incomplete windows remain unlabeled rather than being filled across gaps.

| Data quality item | Observed result | Treatment |
| --- | ---: | --- |
| Origination rows / unique loans | 450,000 / 450,000 | Nine selected sample vintages |
| Performance rows | 26,140,370 | Monthly mortgage panel |
| Duplicate loan-month keys | 0 | None observed |
| Nonconsecutive monthly steps | 79 | Exact-month lag/label gates; incomplete horizons are censored |
| Missing FICO | 151 (0.03%) | Training-only imputation |
| Missing original DTI | 26,369 (5.86%) | Training-only imputation; 999 sentinel becomes null |
| Missing original CLTV / LTV | 9 / 7 | Training-only imputation; 999 sentinels become null |
| VantageScore 4.0 | 450,000 missing | Excluded from predictors |
| Numeric delinquency status | 49,737 nonnumeric | `RA` is a separate REO event state; no `XX` statuses were found |
| Actual loss | 26,130,451 missing | Outcome-only field; never a predictor |

Observed monthly performance statuses were 25,200,254 current; 356,058 at 30–59 DPD; 115,531 at 60–89 DPD; 418,790 at 90+ DPD; and 49,737 `RA`/REO rows. Zero-balance codes observed were 01 (328,762), 02 (1,564), 03 (2,714), 09 (5,848), 15 (644), 16 (3,023), and 96 (1,804). The 25,796,011 blank zero-balance codes are expected for loans still active in the file and are not treated as missing outcome labels.

Actual loss and disposition balances are available mainly at loan termination. Last-paid dates and modification/disaster/assistance fields are structurally sparse. Actual loss, disposition balance, zero-balance code, and zero-balance effective date are excluded from model predictors. VantageScore is excluded because it is entirely blank in the selected vintages.

The modeled June snapshot set contains 2,051,375 eligible active loan-years from 2005–2025. The June 2026 snapshot has 104,849 eligible active sample loans and about $22.48 billion in **sampled** current UPB; this is not Freddie Mac's total portfolio balance. The 2025 target cohort contains 113,250 loans and 1,153 severe-delinquency/credit-event outcomes (1.02%) and is reserved as the final labelled holdout.


Keep LendingClub separate as a product-context/reference dataset. It demonstrates unsecured consumer-loan features and terminal outcomes, but its curated derivative is unsuitable for the core monthly monitoring experiment and will not be mixed into Freddie Mac models or performance claims. Keep UCI as a small data-pipeline benchmark. Each dataset answers a different question.

The Freddie Mac choice changes the honest scope of the working system:

- Build a monthly **12-month delinquency/default-risk** monitoring workflow, with the event definition fixed from the dataset's reported delinquency status.
- Reconstruct the reporting delay: Freddie Mac's user guide says monthly delinquency status is disclosed on a one-month lag. A month of loan performance cannot enter the monitor before its reported availability date.
- Treat input/score drift as an early signal for investigation, not proof that default risk worsened. Assess calibration and discrimination only after the full 12-month label window plus reporting lag has elapsed.
- Use monthly performance snapshots for borrower-level behavioral alerts, while accounting for repeated observations and overlapping outcome windows in validation.
- Join macro variables as of their publication/availability date. Use ALFRED vintages; a one-month lag on latest-vintage FRED data is not a substitute for a true point-in-time data test.
- Show EL impact as an explicitly assumed sensitivity (`PD × current UPB × assumed LGD`), not IFRS 9 ECL or a booked bank loss estimate.
- State clearly that the Freddie Mac sample is mortgage-only; use LendingClub as an unpooled consumer-personal-loan comparison, not as evidence of AIFUL model behavior.

## Current evidence boundary

The public sources support a credible methods project for a consumer lender, but no dataset here is AIFUL account data. LendingClub is a U.S. funded-loan sample; its borrowers, product terms, approval policy, and economic history differ from AIFUL's Japanese book. Report all results as external public-data evidence, and keep any simulated scenario visibly separate from measured findings. AIFUL's official company profile describes consumer-finance, business-finance, and credit-guarantee activities; it does not publish the borrower-level loan tape needed to validate a model against its portfolio. [AIFUL company profile](https://www.aiful.co.jp/company/)

## Source notes

- Federal Reserve, FDIC, and OCC revised U.S. model-risk guidance in SR 26-2 in April 2026; it supersedes SR 11-7. The study should refer to current monitoring and outcomes-analysis principles rather than cite SR 11-7 as current guidance. [SR 26-2](https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm)
- ALFRED stores data's real-time periods and revisions, which allows a researcher to reconstruct what was published at a historical date. [ALFRED](https://fred.stlouisfed.org/docs/api/fred/alfred.html)
- A calibration update should be fitted on mature prior outcomes and evaluated on a separate later cohort; in-sample post-update performance is optimistic. PSI and similar distribution measures are diagnostic signals, not outcome-performance measures.
