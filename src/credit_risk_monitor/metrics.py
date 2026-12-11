"""Discrimination, calibration, monitoring and exposure-weighted metrics."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def ks_statistic(y_true: np.ndarray, probability: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(probability, dtype=np.float64)
    positive = y == 1
    negative = y == 0
    if positive.sum() == 0 or negative.sum() == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    cumulative_positive = np.cumsum(positive[order]) / positive.sum()
    cumulative_negative = np.cumsum(negative[order]) / negative.sum()
    return float(np.max(np.abs(cumulative_positive - cumulative_negative)))


def calibration_intercept_slope(
    y_true: np.ndarray, probability: np.ndarray
) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=np.float64)
    x = logit(np.clip(np.asarray(probability, dtype=np.float64), 1e-6, 1 - 1e-6))

    def loss(theta: np.ndarray) -> float:
        logits = theta[0] + theta[1] * x
        return float(np.logaddexp(0, logits).sum() - np.dot(y, logits))

    result = minimize(loss, np.array([0.0, 1.0]), method="BFGS")
    if not result.success and not np.isfinite(result.fun):
        return float("nan"), float("nan")
    return float(result.x[0]), float(result.x[1])


def evaluate_predictions(
    y_true: np.ndarray,
    probability: np.ndarray,
    *,
    exposure: np.ndarray | None = None,
    lgd_scenarios: tuple[float, ...] = (0.20, 0.35, 0.50),
) -> dict[str, float | int | None]:
    y = np.asarray(y_true, dtype=np.int8)
    p = np.clip(np.asarray(probability, dtype=np.float64), 0.0, 1.0)
    events = int(y.sum())
    total = int(y.size)
    auc = float(roc_auc_score(y, p)) if 0 < events < total else float("nan")
    intercept, slope = calibration_intercept_slope(y, p) if 0 < events < total else (float("nan"), float("nan"))
    expected = float(p.sum())
    result: dict[str, float | int | None] = {
        "n": total,
        "events": events,
        "event_rate": float(y.mean()) if total else float("nan"),
        "mean_pd": float(p.mean()) if total else float("nan"),
        "roc_auc": auc,
        "gini": float(2 * auc - 1) if np.isfinite(auc) else float("nan"),
        "pr_auc": float(average_precision_score(y, p)) if events else float("nan"),
        "ks": ks_statistic(y, p),
        "brier": float(brier_score_loss(y, p)) if total else float("nan"),
        "observed_expected": float(events / expected) if expected > 0 else float("nan"),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }
    if exposure is not None:
        ead = np.maximum(np.asarray(exposure, dtype=np.float64), 0.0)
        expected_default_exposure = float(np.dot(p, ead))
        observed_event_exposure = float(np.dot(y, ead))
        result["expected_default_exposure"] = expected_default_exposure
        result["observed_event_exposure_proxy"] = observed_event_exposure
        for lgd in lgd_scenarios:
            result[f"el_proxy_lgd_{round(lgd * 100)}pct"] = expected_default_exposure * lgd
            result[f"observed_el_proxy_lgd_{round(lgd * 100)}pct"] = observed_event_exposure * lgd
    return result


def reliability_table(
    y_true: np.ndarray, probability: np.ndarray, bins: int = 10
) -> list[dict[str, float | int]]:
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(probability, dtype=np.float64)
    if p.size == 0:
        return []
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    if len(edges) == 1:
        labels = np.zeros(p.size, dtype=np.int8)
    else:
        labels = np.digitize(p, edges[1:-1], right=True)
    rows: list[dict[str, float | int]] = []
    for group in np.unique(labels):
        mask = labels == group
        rows.append(
            {
                "bin": int(group + 1),
                "n": int(mask.sum()),
                "mean_pd": float(p[mask].mean()),
                "observed_rate": float(y[mask].mean()),
            }
        )
    return rows


def expected_loss_sensitivity(
    probability: np.ndarray,
    current_upb: np.ndarray,
    lgd_scenarios: tuple[float, ...] = (0.20, 0.35, 0.50),
) -> dict[str, float]:
    pd_values = np.clip(np.asarray(probability, dtype=np.float64), 0.0, 1.0)
    ead = np.maximum(np.asarray(current_upb, dtype=np.float64), 0.0)
    base = float(np.dot(pd_values, ead))
    return {
        f"lgd_{round(lgd * 100)}pct": base * lgd for lgd in lgd_scenarios
    }

