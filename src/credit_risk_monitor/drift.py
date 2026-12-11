"""Population Stability Index and characteristic stability diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _distribution(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    counts, _ = np.histogram(finite, bins=edges)
    counts = np.append(counts, values.size - finite.size)
    return counts / max(int(values.size), 1)


def numeric_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    finite_ref = ref[np.isfinite(ref)]
    finite_cur = cur[np.isfinite(cur)]
    if finite_ref.size == 0 or finite_cur.size == 0:
        return float("nan")
    edges = np.unique(np.quantile(finite_ref, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:
        edges = np.array([-np.inf, np.inf])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
    expected = np.clip(_distribution(ref, edges), 1e-5, None)
    actual = np.clip(_distribution(cur, edges), 1e-5, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def categorical_psi(reference: np.ndarray, current: np.ndarray) -> float:
    ref = pd.Series(reference, dtype="object").fillna("__MISSING__").astype(str)
    cur = pd.Series(current, dtype="object").fillna("__MISSING__").astype(str)
    categories = sorted(set(ref.unique()) | set(cur.unique()))
    if not categories:
        return float("nan")
    expected = np.array([(ref == x).mean() for x in categories], dtype=np.float64)
    actual = np.array([(cur == x).mean() for x in categories], dtype=np.float64)
    expected = np.clip(expected, 1e-5, None)
    actual = np.clip(actual, 1e-5, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def feature_stability(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> dict[str, float]:
    result: dict[str, float] = {}
    for feature in numeric_features:
        if feature in reference and feature in current:
            result[feature] = numeric_psi(reference[feature], current[feature])
    for feature in categorical_features:
        if feature in reference and feature in current:
            result[feature] = categorical_psi(reference[feature], current[feature])
    return result

