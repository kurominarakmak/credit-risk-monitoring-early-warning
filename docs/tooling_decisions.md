# Technology choices

## Project constraints

This is a local, reproducible research and model-monitoring portfolio system using a registered Freddie Mac sample, not a multi-user production lending platform. The implementation must make temporal data rules visible, handle a large monthly panel without loading everything into memory, and remain easy to run on a personal computer.

## Data and modelling stack

| Need | Choice | Why it fits | Alternative considered |
| --- | --- | --- | --- |
| Runtime and environment | Python 3.12 with `uv` and a lockfile | Python is named in the brief; `uv` is already available and can recreate an isolated environment. | Conda or plain pip can work, but no environment manager would make versions harder to reproduce. |
| Large file transforms | Polars lazy scans | `scan_csv`/`scan_parquet` builds a deferred query plan and can stream batches, which suits a monthly mortgage panel. | Pandas has the broadest modelling ecosystem, but eager loading of every column is less suitable for large input files. Convert only the bounded model sample at the scikit-learn boundary if needed. |
| SQL and portfolio aggregation | DuckDB | In-process SQL reads CSV/Parquet directly and needs no separate database service; it is a good fit for repeatable vintage, segment, and monthly monitoring queries. | PostgreSQL would be a better choice for concurrent application users and transactional writeback; those are outside this local research system. Spark is unnecessary for the official 50,000-loan-per-year sample; reconsider only for much larger data. |
| Statistical baseline | scikit-learn logistic regression and calibration utilities | A transparent, well-established benchmark with consistent preprocessing and probability APIs. | Do not replace it with a complex end-to-end AutoML framework. |
| Scorecard | Training-only WOE/IV binning plus logistic regression | Keeps a familiar credit-scoring benchmark and makes the binning / WOE choices inspectable. | Third-party scorecard packages can be evaluated, but a small tested transformer avoids an extra dependency and permits explicit freeze-at-training behavior. |
| ML challengers | LightGBM and CatBoost | Both expose scikit-learn-style classifiers. LightGBM supplies a tree-boosting challenger; CatBoost can accept categorical data natively. They test different modelling assumptions without deep learning. | No neural network or large AutoML search: the data are structured and the research question is monitoring policy, not architecture search. |
| Portfolio queries and outputs | DuckDB SQL + Parquet | SQL is inspectable, result files are columnar, and the pipeline can rerun without a server. | A permanently hosted relational service would add deployment and credential work without helping the offline validation question. |

## Dashboard and visualization

The owner selected a local TypeScript + Next.js dashboard for credit-risk analysts and model validators. Its first action is to investigate a warning and its drivers. It consumes only aggregate JSON/CSV outputs from Python; loan-level Freddie Mac records stay in the private workspace. Next.js App Router provides the interface and local read-only route handlers. There is no authentication, hosted service, or model-writeback path in this portfolio build.

Use native SVG and semantic HTML for the small set of trend, calibration, and driver views. This avoids adding a chart dependency when the dashboard needs only a few fixed, accessible exhibits. Every chart names its data period, cohort count, label-maturity date, and whether values are observed, predicted, or assumed. The dashboard uses the latest matured outcome cohort for performance monitoring and marks the newest unlabeled snapshot as not yet outcome-validated.

## Model implementation rules

- Use the same temporal windows, eligible population, target horizon, and mature-label clock for every model and update strategy.
- Do not class-weight or resample the default target in a way that changes probability interpretation unless the probabilities are corrected and separately validated.
- Fit imputers, categorical encoders, WOE bins, and any calibration map on the allowed training/update sample only.
- Record runtime and sample size in addition to model metrics.
- Save versioned model/config artifacts and a manifest of source file hashes; do not save restricted Freddie Mac source data in the repository.

## Sources checked

- [DuckDB Python data ingestion](https://duckdb.org/docs/current/clients/python/data_ingestion): direct CSV and Parquet reads from SQL or Python.
- [Polars lazy API](https://docs.pola.rs/user-guide/lazy/using/): deferred query execution and streaming-oriented lazy scans.
- [Next.js App Router](https://nextjs.org/docs/app): TypeScript application and route handlers.
- [Next.js Route Handlers](https://nextjs.org/docs/app/guides/backend-for-frontend): local read-only data API pattern.
- [LightGBM Python API](https://lightgbm.readthedocs.io/en/stable/Python-API.html): scikit-learn-compatible classifier.
- [CatBoostClassifier reference](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier): classifier API and categorical-feature support.
