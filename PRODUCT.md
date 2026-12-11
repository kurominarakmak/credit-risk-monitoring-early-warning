# Product brief

## Product

**Credit Risk Monitoring & Early Warning System** is a local research tool for studying whether probability-of-default estimates remain reliable as mortgage performance and economic conditions change.

## Primary user

Credit-risk analysts and model validators who review portfolio performance, investigate monitoring alerts, and decide whether to keep a model, recalibrate its probabilities, or retrain it.

## User job

At a monitoring date, the analyst needs to answer:

1. Are the data and outcome labels complete enough to evaluate?
2. Has the scored population or input distribution changed?
3. Do mature outcomes show that calibration or ranking has deteriorated?
4. Which borrowers or portfolio segments explain the signal?
5. Does the evidence support monitoring, recalibration, or retraining?

## Product promise

Show the signal, its drivers, the evidence available at that date, and the cost and performance trade-offs of each response.

## Primary flow

Open a dated monitoring view, inspect a warning and its drivers, verify label maturity and sample size, compare adaptation policies, then record a human decision with the supporting evidence.

## Scope and trust

- The empirical core uses Freddie Mac single-family mortgage data. Findings describe this public U.S. mortgage sample and do not validate AIFUL's Japanese unsecured personal-loan models.
- LendingClub and the UCI credit-card dataset remain separate reference audits. Their populations are never pooled with Freddie Mac.
- Synthetic data may support tests or a clearly marked interface preview. Synthetic values must never be presented as measured results.
- The system is decision support. It does not approve or decline credit, deploy models, or update a live bank model.
- A model update can use only labels mature by the simulated update date. Drift alone raises an investigation alert; it does not prove outcome deterioration.
- Actual loss fields remain outcomes. Expected loss is shown only as a PD × current UPB × assumed LGD sensitivity, not as IFRS 9 ECL.
- The application shows evidence counts, reporting delay, thresholds, uncertainty and source release alongside rates.

## Surface mode

Operate. The visitor investigates a monitoring signal and documents a model-risk decision. Scanability, direct evidence and visible data limits take priority over decoration.

## Voice

Calm, exact, and explicit about what is measured, what is assumed, and what remains unknown.
