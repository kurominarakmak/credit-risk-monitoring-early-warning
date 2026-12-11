# Credit Risk Monitoring & Early Warning System

A reproducible research project on monitoring PD models through economic change. It uses a local Freddie Mac sample to study mortgage delinquency, calibration, drift signals and model adaptation. It does not validate AIFUL's Japanese unsecured consumer-loan models.

## What it answers

- When do input and score distributions change?
- Do mature outcomes show a meaningful deterioration in PD calibration or ranking?
- How do a scorecard, logistic regression and tree models compare outside their training period?
- When does periodic recalibration or retraining help, and what does each update cost?
- How much does PD error change exposure-weighted expected-loss sensitivity under stated LGD assumptions?

## Data and evidence boundary

The main analysis uses Freddie Mac Single-Family Loan-Level Dataset annual samples. Freddie Mac publishes paired origination and monthly performance files, with 50,000 sampled loans per full vintage year. The files have no header row. See [data feasibility](docs/data_feasibility.md), [research design](docs/research_design.md), and [fundamentals](docs/credit_risk_fundamentals.md).

Keep source files local. Do not commit raw Freddie Mac loan-level data. Use an authorized research copy and follow Freddie Mac's current terms. The dashboard displays the source release and whether its metrics are empirical or illustrative.

## Setup

Requirements: Python 3.12+, `uv`, Node.js 20.9+ and npm.

```bash
uv sync --extra dev
uv run credit-risk audit \
  --raw-dir ../../work/data/freddie_mac/raw \
  --output ../../work/data/freddie_mac/audit_release48.json
uv run credit-risk run \
  --raw-dir ../../work/data/freddie_mac/raw \
  --workspace ../../work/data/freddie_mac \
  --artifact-dir artifacts
npm --prefix frontend ci
npm --prefix frontend run dev
```

If the sample folders live elsewhere, pass their parent directory as `--raw-dir`. The `run` command writes normalized Parquet, the full feature panel, row-level experiment predictions, and its run manifest beneath the local `--workspace`; only aggregate metrics and dashboard data belong in `artifacts/`. It also refreshes `docs/results.md` from those aggregates. The raw and processed Freddie Mac data are deliberately not part of the deliverable. Clarity download requires a registered account and is manual; parsing, audit, features, macro data, analysis, modeling, dashboard-data generation, and reporting are scripted.

## Main definitions

- Unit: active loan-month snapshot.
- Outcome: entry into 90+ days delinquent or a credit-event termination within 12 months (third-party sale, short sale, or REO disposition).
- A 90+ delinquency outcome is a research proxy, not a universal legal or AIFUL default definition.
- Freddie Mac reports the period's status based on servicer information. The pipeline treats a June snapshot as usable at July 31, waits through the next 12 performance months, then adds the reporting lag before a label can be used. Update eligibility is strictly before the simulated decision date.
- The positive target includes numeric delinquency status 03–99, status `RA`, and zero-balance codes 02, 03, and 09. Code 01 payoff before a credit event is a competing no-event outcome; codes 15, 16, and 96 are censored.
- Expected-loss sensitivity is `predicted PD × current UPB × assumed LGD`. It is not IFRS 9 ECL.

The exact event mapping, validation periods, macro vintage, update windows, measured results, and limits are recorded in `docs/research_design.md` and [`docs/results.md`](docs/results.md).

## Repository map

- `src/credit_risk_monitor/`: ingestion, audit, feature, modeling, monitoring and reporting code.
- `sql/`: DuckDB queries for portfolio and vintage analysis.
- `tests/`: unit, integration and end-to-end checks, including clearly labelled synthetic fixtures.
- `frontend/`: Next.js + TypeScript local analyst dashboard.
- `docs/`: research design, feasibility audit, tool decisions, results and executive report.
- `artifacts/`: aggregate dashboard data and run summaries only. Loan-level source data stay outside this folder.

## Research safeguards

The pipeline preserves an untouched final period, uses mature outcomes only at each simulated update date, fits preprocessing within the training window, keeps Freddie Mac / LendingClub / UCI populations separate, and flags macro features by their point-in-time availability date. Drift creates an investigation signal; it does not authorize an automatic model change.

To refresh only the aggregate report after an experiment and dashboard artifact exist:

```bash
uv run credit-risk report \
  --experiment-dir ../../work/data/freddie_mac/experiment \
  --dashboard artifacts/dashboard.json \
  --output docs/results.md \
  --executive-output docs/executive_report.md
```

## Research outputs

- [`docs/results.md`](docs/results.md): model comparison, five-year family stability, adaptation policies, drift drivers and scenario sensitivities.
- [`docs/executive_report.md`](docs/executive_report.md): management decision brief and recommended review actions.
- [`management_brief.pptx`](management_brief.pptx) and [`management_brief.pdf`](management_brief.pdf): editable presentation and reading copy.
- [`artifacts/dashboard.json`](artifacts/dashboard.json): aggregate evidence used by the Next.js monitoring desk.

## References

- [Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset)
- [Freddie Mac General User Guide](https://www.freddiemac.com/fmac-resources/research/pdf/user_guide.pdf)
- [ALFRED real-time data](https://fred.stlouisfed.org/docs/api/fred/alfred.html)
- [Federal Reserve SR 26-2 model-risk guidance](https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm)
