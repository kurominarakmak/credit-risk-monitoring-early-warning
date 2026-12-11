"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";

type TrendPoint = { year: number; observedRate: number; meanPd: number; n: number; events: number; phase: string };
type Driver = { feature: string; psi: number; reference: string; current: string; note: string };
type Policy = {
  report_year: number;
  policy: string;
  n: number;
  events: number;
  roc_auc: number;
  brier: number;
  observed_expected: number;
  updates: number;
  fit_seconds: number;
  warning_precision: number;
  warning_recall: number;
  false_alerts_per_1000: number;
  mean_lead_months: number;
  el_proxy_lgd_35pct: number;
  observed_el_proxy_lgd_35pct: number;
  expected_loss_proxy_abs_error_lgd_35pct: number;
  decision: string;
};
type ModelMetric = {
  model: string;
  validation_year?: number;
  holdout_year?: number;
  n: number;
  events: number;
  roc_auc: number;
  pr_auc: number;
  brier: number;
  observed_expected: number;
  fit_seconds?: number;
};
type SegmentMetric = {
  cohort: string;
  report_year: number;
  segment: string;
  segment_value: string;
  n: number;
  events: number;
  event_rate: number;
  mean_pd: number;
  brier: number;
  observed_expected: number;
};
type FamilyStability = {
  model: string;
  years: number;
  mean_roc_auc: number;
  sd_roc_auc: number;
  mean_brier: number;
  sd_brier: number;
  mean_observed_expected: number;
  sd_observed_expected: number;
};
export type DashboardData = {
  meta: {
    release: string;
    asOf: string;
    snapshotMonth: string;
    latestMaturedCohort: string;
    latestMaturedThrough: string;
    labelDefinition: string;
    evidenceScope: string;
    selectedChallenger: string;
    selectedThreshold: number;
    sampleVintages: number[];
    currentModelTrainingRows: number;
    currentModelTrainingEvents: number;
    currentModelFitSeconds: number;
    currentModelTrainingWindow: string;
  };
  current: {
    eligibleLoans: number;
    sampledUpb: number;
    meanPd: number;
    candidateMeanPd: number;
    highRiskCount: number;
    highRiskUpb: number;
    riskBands: { band: string; n: number; meanPd: number; upb: number }[];
    lgdSensitivity: { lgd: number; amount: number; candidateAmount: number }[];
  };
  monitor: {
    status: "review" | "monitor" | "stable";
    headline: string;
    explanation: string;
    maxPsi: number;
    scorePsi: number;
    matureOe: number;
    matureBrier: number;
    guardrail: string;
  };
  drivers: Driver[];
  trend: TrendPoint[];
  policies: Policy[];
  modelValidation: ModelMetric[];
  modelHoldout: ModelMetric[];
  segments: SegmentMetric[];
  modelFamilyStability: FamilyStability[];
  macro: { year: number; unemployment: number; change12m: number }[];
  stress: {
    variable: string;
    baselineDate: string;
    baselineObservationDate: string;
    baselineValue: number;
    trainingRows: number;
    trainingEvents: number;
    fitSeconds: number;
    trainingWindow: string;
    scenarios: { scenario: string; unemployment: number; meanPd: number; expectedDefaultExposure: number; el35: number; deltaEl35: number }[];
  };
};

const fmtNumber = (value: number) => new Intl.NumberFormat("en-US").format(value);
const fmtPercent = (value: number, digits = 1) => `${(value * 100).toFixed(digits)}%`;
const fmtMoney = (value: number) =>
  new Intl.NumberFormat("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 }).format(value);
const fmtDecimal = (value: number, digits = 3) => Number.isFinite(value) ? value.toFixed(digits) : "—";

function TrendChart({ data }: { data: TrendPoint[] }) {
  const width = 820;
  const height = 278;
  const pad = { top: 18, right: 22, bottom: 40, left: 48 };
  const maxValue = Math.max(0.04, ...data.map((point) => Math.max(point.observedRate, point.meanPd))) * 1.16;
  const x = (index: number) => pad.left + (index / Math.max(data.length - 1, 1)) * (width - pad.left - pad.right);
  const y = (value: number) => height - pad.bottom - (value / maxValue) * (height - pad.top - pad.bottom);
  const observed = data.map((point, index) => `${x(index)},${y(point.observedRate)}`).join(" ");
  const predicted = data.map((point, index) => `${x(index)},${y(point.meanPd)}`).join(" ");
  const grid = [0, maxValue / 3, (maxValue * 2) / 3, maxValue];

  return (
    <div className="chart-wrap" role="img" aria-label="Observed event rate compared with mean predicted probability by year">
      <svg viewBox={`0 0 ${width} ${height}`} className="trend-chart" aria-hidden="true">
        {grid.map((value) => (
          <g key={value}>
            <line x1={pad.left} x2={width - pad.right} y1={y(value)} y2={y(value)} className="chart-grid" />
            <text x={pad.left - 9} y={y(value) + 4} textAnchor="end" className="chart-label">{fmtPercent(value, 0)}</text>
          </g>
        ))}
        <polyline points={predicted} className="chart-line chart-line-pd" />
        <polyline points={observed} className="chart-line chart-line-actual" />
        {data.map((point, index) => (
          <g key={point.year}>
            <circle cx={x(index)} cy={y(point.observedRate)} r="3.5" className="chart-point chart-point-actual" />
            <circle cx={x(index)} cy={y(point.meanPd)} r="3.5" className="chart-point chart-point-pd" />
            <text x={x(index)} y={height - 13} textAnchor="middle" className="chart-label">{point.year}</text>
          </g>
        ))}
      </svg>
      <div className="chart-legend">
        <span><i className="legend-dot observed" />Observed 12-month event rate</span>
        <span><i className="legend-dot predicted" />Mean predicted PD</span>
      </div>
    </div>
  );
}

export function DashboardClient({ data }: { data: DashboardData }) {
  const router = useRouter();
  const [period, setPeriod] = useState("all");
  const [segmentCohort, setSegmentCohort] = useState("final_holdout");

  const years = [...new Set(data.policies.map((row) => row.report_year))].sort();
  const visiblePolicies = data.policies.filter((row) => period === "all" || row.report_year === Number(period));
  const visibleSegments = data.segments.filter((row) => row.cohort === segmentCohort);

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#overview" aria-label="Risk Review home">
          <span className="brand-mark">R</span>
          <span><strong>Risk Review</strong><small>Research workspace</small></span>
        </a>
        <nav className="primary-nav" aria-label="Primary navigation">
          <a className="nav-item active" href="#overview"><span className="nav-symbol overview-symbol" />Overview</a>
          <a className="nav-item" href="#drivers"><span className="nav-symbol signal-symbol" />Monitoring</a>
          <a className="nav-item" href="#models"><span className="nav-symbol model-symbol" />Models</a>
          <a className="nav-item" href="#portfolio"><span className="nav-symbol portfolio-symbol" />Portfolio</a>
          <a className="nav-item" href="#methodology"><span className="nav-symbol method-symbol" />Methodology</a>
        </nav>
        <div className="sidebar-bottom">
          <span className="sidebar-label">DATASET</span>
          <strong>Freddie Mac SFLLD</strong>
          <span>{data.meta.release} · public sample</span>
          <a href="https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset" target="_blank" rel="noreferrer">Source details <span aria-hidden="true">↗</span></a>
        </div>
      </aside>

      <main className="main-content" id="overview">
        <header className="topbar">
          <div className="breadcrumb">Credit risk <span>/</span> Model monitoring</div>
          <div className="topbar-meta"><span className="data-dot" />Empirical sample <span className="topbar-separator">·</span> Updated {data.meta.asOf}</div>
        </header>

        <div className="content-wrap">
          <section className="page-heading">
            <div>
              <h1>Monitoring desk</h1>
              <p>Probability of default · Freddie Mac single-family mortgage sample</p>
            </div>
            <button className="button button-quiet" onClick={() => router.refresh()}>Refresh evidence</button>
          </section>

          <section className={`alert-banner status-${data.monitor.status}`} aria-labelledby="alert-title">
            <div className="alert-copy">
              <div className="status-line"><span className="status-indicator" />{data.monitor.status === "review" ? "Review recommended" : data.monitor.status === "monitor" ? "Monitoring signal" : "Within guardrails"}</div>
              <h2 id="alert-title">{data.monitor.headline}</h2>
              <p>{data.monitor.explanation}</p>
              <a className="button button-primary" href="#drivers">Investigate warning and drivers <span aria-hidden="true">→</span></a>
            </div>
            <div className="alert-evidence" aria-label="Signal evidence">
              <div><span>Maximum feature PSI</span><strong>{fmtDecimal(data.monitor.maxPsi)}</strong><small>Investigation threshold 0.20</small></div>
              <div><span>Static score PSI</span><strong>{fmtDecimal(data.monitor.scorePsi)}</strong><small>Same model, training reference vs current snapshot</small></div>
              <div><span>Latest mature O/E</span><strong>{fmtDecimal(data.monitor.matureOe, 2)}</strong><small>{data.meta.latestMaturedCohort} outcomes</small></div>
              <div><span>Guardrail</span><strong className="guardrail-text">{data.monitor.guardrail}</strong><small>Labelled evidence only</small></div>
            </div>
          </section>

          <div className="maturity-note">
            <span className="note-icon" aria-hidden="true"><svg viewBox="0 0 18 18"><circle cx="9" cy="9" r="6.4" /><path d="M9 5.2v4l2.5 1.6" /></svg></span>
            <p><strong>{data.meta.snapshotMonth} is not outcome validated.</strong> Its 12-month labels have not matured. Performance metrics below use data through {data.meta.latestMaturedThrough}.</p>
            <span className="note-count">{fmtNumber(data.current.eligibleLoans)} active sample loans</span>
          </div>

          <section className="metric-strip" aria-label="Current monitoring summary">
            <div className="metric-item"><span>Active eligible loans</span><strong>{fmtNumber(data.current.eligibleLoans)}</strong><small>June 2026 snapshot</small></div>
            <div className="metric-item"><span>Sampled current UPB</span><strong>{fmtMoney(data.current.sampledUpb)}</strong><small>Sample exposure; not full Freddie Mac portfolio</small></div>
              <div className="metric-item"><span>Static baseline mean PD</span><strong>{fmtPercent(data.current.meanPd, 2)}</strong><small>Retrain candidate: {fmtPercent(data.current.candidateMeanPd, 2)} · not outcome validated</small></div>
            <div className="metric-item metric-item-last"><span>Above validation warning cut-off</span><strong>{fmtNumber(data.current.highRiskCount)}</strong><small>{fmtMoney(data.current.highRiskUpb)} sampled UPB</small></div>
          </section>

          <section className="section-block" id="portfolio">
            <div className="section-heading">
              <div><h2>Calibration through changing conditions</h2><p>Observed event rate and mean predicted PD by held-out calendar year.</p></div>
              <span className="section-tag">12-month PD</span>
            </div>
            <div className="chart-panel"><TrendChart data={data.trend} /></div>
            <div className="chart-footnote">Each point shows the June cohort and its mature outcome window. 2019 is model selection validation; 2020–2024 are policy validation; 2025 is the untouched final holdout.</div>
          </section>

          <section className="section-block" id="drivers">
            <div className="section-heading">
              <div><h2>Warning drivers</h2><p>Input distribution changes relative to the initial training population.</p></div>
              <span className={`signal-pill ${data.monitor.maxPsi >= 0.2 ? "signal-watch" : "signal-stable"}`}>{data.monitor.maxPsi >= 0.2 ? "Investigate" : "No PSI breach"}</span>
            </div>
            <div className="table-frame">
              <table>
                <thead><tr><th>Feature</th><th>PSI</th><th>Initial reference</th><th>June 2026</th><th>Interpretation</th></tr></thead>
                <tbody>
                  {data.drivers.map((driver) => (
                    <tr key={driver.feature}>
                      <td className="feature-name">{driver.feature}</td>
                      <td><span className={`psi-value ${driver.psi >= 0.2 ? "psi-watch" : ""}`}>{fmtDecimal(driver.psi)}</span></td>
                      <td>{driver.reference}</td><td>{driver.current}</td><td className="driver-note">{driver.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="section-footnote">PSI is a population-shift diagnostic, not evidence that default performance worsened. Outcome guardrails use only mature labels.</p>
          </section>

          <section className="section-block" id="models">
            <div className="section-heading">
              <div><h2>Adaptation evidence</h2><p>Compare stability, calibration, warning quality, and update cost on the same cohort.</p></div>
              <label className="select-wrap"><span className="sr-only">Filter policy year</span><select value={period} onChange={(event) => setPeriod(event.target.value)}><option value="all">All policy years</option>{years.map((year) => <option key={year} value={year}>{year}</option>)}</select></label>
            </div>
            <div className="table-frame table-wide">
              <table>
                <thead><tr><th>Policy</th><th>Year</th><th>ROC-AUC</th><th>Brier</th><th>O/E</th><th>EWS precision</th><th>Recall</th><th>Lead (mo.)</th><th>EL proxy error · 35% LGD</th><th>Updates</th><th>Fit time</th></tr></thead>
                <tbody>
                  {visiblePolicies.map((row) => (
                    <tr key={`${row.report_year}-${row.policy}`}>
                      <td className="feature-name">{row.policy}</td><td>{row.report_year}</td><td>{fmtDecimal(row.roc_auc)}</td><td>{fmtDecimal(row.brier, 4)}</td><td>{fmtDecimal(row.observed_expected, 2)}</td><td>{fmtPercent(row.warning_precision, 1)}</td><td>{fmtPercent(row.warning_recall, 1)}</td><td>{fmtDecimal(row.mean_lead_months, 1)}</td><td>{fmtMoney(row.expected_loss_proxy_abs_error_lgd_35pct)}</td><td>{row.updates}</td><td>{fmtDecimal(row.fit_seconds, 2)}s</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="section-footnote">EL proxy error is the absolute gap between PD × snapshot UPB and event-positive snapshot UPB at assumed 35% LGD; it is not realized loss or default-date EAD. The macro-aware model is a specification comparison, not an update policy. The drift rule requires PSI and a mature-outcome breach before it retrains.</p>
          </section>

          <section className="analysis-grid">
            <div className="section-block compact-block">
              <div className="section-heading"><div><h2>Borrower segments</h2><p>Performance by origination FICO and occupancy.</p></div>
                <label className="select-wrap"><span className="sr-only">Select segment cohort</span><select value={segmentCohort} onChange={(event) => setSegmentCohort(event.target.value)}><option value="final_holdout">2025 final holdout</option><option value="validation">2019 validation</option></select></label>
              </div>
              <div className="table-frame"><table><thead><tr><th>Segment</th><th>Group</th><th>n</th><th>Event rate</th><th>Mean PD</th><th>O/E</th></tr></thead><tbody>
                {visibleSegments.map((row) => <tr key={`${row.segment}-${row.segment_value}`}><td>{row.segment}</td><td className="feature-name">{row.segment_value}</td><td>{fmtNumber(row.n)}</td><td>{fmtPercent(row.event_rate, 2)}</td><td>{fmtPercent(row.mean_pd, 2)}</td><td>{fmtDecimal(row.observed_expected, 2)}</td></tr>)}
              </tbody></table></div>
            </div>
            <div className="section-block compact-block">
              <div className="section-heading"><div><h2>Expected-loss sensitivity</h2><p>June 2026 sampled balance · static model vs retrain candidate.</p></div></div>
              <div className="sensitivity-list">
                {data.current.lgdSensitivity.map((scenario) => <div className="sensitivity-row" key={scenario.lgd}><span>Assumed LGD {fmtPercent(scenario.lgd, 0)}</span><div className="sensitivity-values"><strong>{fmtMoney(scenario.amount)}</strong><small>Candidate {fmtMoney(scenario.candidateAmount)}</small></div></div>)}
              </div>
              <p className="section-footnote">PD × current UPB × assumed LGD. Candidate trained on {data.meta.currentModelTrainingWindow} ({fmtNumber(data.meta.currentModelTrainingRows)} rows; {fmtDecimal(data.meta.currentModelFitSeconds, 1)}s fit). June 2026 outcomes are unavailable, so this is not a validated update. No lifetime ECL, discounting, recovery model, or IFRS 9 staging.</p>
            </div>
          </section>

          <section className="section-block" id="methodology">
            <div className="section-heading"><div><h2>Static model-family stability · 2020–24</h2><p>Each model was trained once on the same initial window and scored on five later annual cohorts.</p></div></div>
            <div className="table-frame">
              <table><thead><tr><th>Model</th><th>ROC-AUC · mean ± SD</th><th>Brier · mean ± SD</th><th>O/E · mean ± SD</th><th>Cohorts</th></tr></thead><tbody>
                {data.modelFamilyStability.map((row) => <tr key={row.model}><td className="feature-name">{row.model}</td><td>{fmtDecimal(row.mean_roc_auc)} ± {fmtDecimal(row.sd_roc_auc)}</td><td>{fmtDecimal(row.mean_brier, 4)} ± {fmtDecimal(row.sd_brier, 4)}</td><td>{fmtDecimal(row.mean_observed_expected, 2)} ± {fmtDecimal(row.sd_observed_expected, 2)}</td><td>{row.years}</td></tr>)}
              </tbody></table>
            </div>
            <p className="section-footnote">SD is descriptive year-to-year spread across five annual June cohorts, not a confidence interval. Repeated loan IDs may occur in different years. The 2019 model-selection validation and 2025 final holdout are shown separately below.</p>
          </section>

          <section className="section-block">
            <div className="section-heading"><div><h2>Model comparison and evidence scope</h2><p>Model choice follows validation calibration and stability, not AUC alone.</p></div></div>
            <div className="table-frame">
              <table><thead><tr><th>Model</th><th>Evaluation</th><th>n / events</th><th>ROC-AUC</th><th>PR-AUC</th><th>Brier</th><th>O/E</th><th>Fit time</th></tr></thead><tbody>
                {[...data.modelValidation, ...data.modelHoldout].map((row) => <tr key={`${row.model}-${row.validation_year ?? row.holdout_year}`}><td className="feature-name">{row.model}</td><td>{row.validation_year ? `${row.validation_year} validation` : `${row.holdout_year} final holdout`}</td><td>{fmtNumber(row.n)} / {fmtNumber(row.events)}</td><td>{fmtDecimal(row.roc_auc)}</td><td>{fmtDecimal(row.pr_auc)}</td><td>{fmtDecimal(row.brier, 4)}</td><td>{fmtDecimal(row.observed_expected, 2)}</td><td>{row.fit_seconds === undefined ? "—" : `${fmtDecimal(row.fit_seconds, 2)}s`}</td></tr>)}
              </tbody></table>
            </div>
            <div className="evidence-footer"><span>Source: Freddie Mac Single-Family Loan-Level Dataset, {data.meta.release}.</span><span>{data.meta.evidenceScope}</span></div>
          </section>

          <section className="section-block macro-block">
            <div className="section-heading"><div><h2>Macroeconomic stress sensitivity</h2><p>One-factor unemployment shocks on a macro-aware retraining candidate.</p></div><span className="section-tag">Illustrative scenario</span></div>
            <div className="table-frame">
              <table><thead><tr><th>Scenario</th><th>Unemployment</th><th>Mean PD</th><th>PD × UPB</th><th>EL proxy · 35% LGD</th><th>Change vs baseline</th></tr></thead><tbody>
                {data.stress.scenarios.map((scenario) => <tr key={scenario.scenario}><td className="feature-name">{scenario.scenario}</td><td>{fmtPercent(scenario.unemployment / 100, 1)}</td><td>{fmtPercent(scenario.meanPd, 2)}</td><td>{fmtMoney(scenario.expectedDefaultExposure)}</td><td>{fmtMoney(scenario.el35)}</td><td>{scenario.deltaEl35 === 0 ? "—" : `${scenario.deltaEl35 > 0 ? "+" : "−"}${fmtMoney(Math.abs(scenario.deltaEl35))}`}</td></tr>)}
              </tbody></table>
            </div>
            <p className="section-footnote">Baseline unemployment {fmtPercent(data.stress.baselineValue / 100, 1)} from the {data.stress.baselineObservationDate} observation, available {data.stress.baselineDate}. The +1/+2 pp scenarios hold borrower inputs and unemployment&apos;s relative year-on-year change fixed. Candidate fit uses {fmtNumber(data.stress.trainingRows)} mature rows and {fmtNumber(data.stress.trainingEvents)} events from {data.stress.trainingWindow} ({fmtDecimal(data.stress.fitSeconds, 1)}s); June 2026 outcomes are not mature. This is a conditional sensitivity, not a forecast or bank stress-test result.</p>
          </section>

          <section className="section-block macro-block">
            <div className="section-heading"><div><h2>Economic context</h2><p>Unemployment values available in ALFRED at each July scoring date.</p></div><span className="section-tag">Point-in-time vintage</span></div>
            <div className="macro-row">{data.macro.map((point) => <div className="macro-point" key={point.year}><span>{point.year}</span><strong>{point.unemployment.toFixed(1)}%</strong><small>12m change {point.change12m >= 0 ? "+" : ""}{(point.change12m * 100).toFixed(1)}% y/y</small></div>)}</div>
            <p className="section-footnote">ALFRED as-of values avoid later data revisions. Macro values are portfolio-level context shared by all loans in a cohort and are not causal effects.</p>
          </section>

          <footer className="page-footer"><span>Research decision support · No automated model updates</span><span>Freddie Mac mortgage sample · Not AIFUL portfolio validation</span></footer>
        </div>
      </main>
    </div>
  );
}
