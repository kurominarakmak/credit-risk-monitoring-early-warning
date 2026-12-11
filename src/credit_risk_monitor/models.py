"""Interpretable scorecard and structured-data challenger models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .layout import FEATURE_CATEGORICAL, FEATURE_NUMERIC, MACRO_FEATURE_NUMERIC


class WOEEncoder:
    """Training-only quantile-bin WOE transformation with IV diagnostics."""

    def __init__(self, numeric: list[str], categorical: list[str], min_category_count: int = 100):
        self.numeric = list(numeric)
        self.categorical = list(categorical)
        self.min_category_count = min_category_count
        self.edges_: dict[str, np.ndarray] = {}
        self.mapping_: dict[str, dict[str | int, float]] = {}
        self.allowed_categories_: dict[str, set[str]] = {}
        self.iv_: dict[str, float] = {}

    def fit(self, x: pd.DataFrame, y: np.ndarray) -> WOEEncoder:
        y = np.asarray(y, dtype=np.int8)
        total_good = int((y == 0).sum())
        total_bad = int((y == 1).sum())
        if total_good == 0 or total_bad == 0:
            raise ValueError("WOE requires both good and bad observations")
        for feature in self.numeric:
            values = pd.to_numeric(x[feature], errors="coerce").to_numpy(dtype=np.float64)
            finite = values[np.isfinite(values)]
            cuts = np.unique(np.quantile(finite, [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0])) if finite.size else np.array([])
            if cuts.size <= 1:
                internal = np.array([], dtype=np.float64)
            else:
                internal = cuts[1:-1]
            self.edges_[feature] = internal
            codes = np.digitize(values, internal, right=True)
            codes[~np.isfinite(values)] = -1
            self._fit_mapping(feature, codes, y, total_good, total_bad)
        for feature in self.categorical:
            clean = x[feature].fillna("__MISSING__").astype(str)
            counts = clean.value_counts(dropna=False)
            allowed = set(counts[counts >= self.min_category_count].index)
            self.allowed_categories_[feature] = allowed
            values = clean.where(clean.isin(allowed), "__OTHER__")
            self._fit_mapping(feature, values.to_numpy(dtype=object), y, total_good, total_bad)
        return self

    def _fit_mapping(
        self,
        feature: str,
        values: np.ndarray,
        y: np.ndarray,
        total_good: int,
        total_bad: int,
    ) -> None:
        frame = pd.DataFrame({"bin": values, "target": y})
        counts = frame.groupby("bin", dropna=False)["target"].agg(["count", "sum"])
        bins = counts.index.tolist()
        number_bins = max(len(bins), 1)
        smooth = 0.5
        mapping: dict[str | int, float] = {}
        iv = 0.0
        for key, row in counts.iterrows():
            bad = float(row["sum"])
            good = float(row["count"] - bad)
            bad_share = (bad + smooth) / (total_bad + smooth * number_bins)
            good_share = (good + smooth) / (total_good + smooth * number_bins)
            woe = float(np.log(good_share / bad_share))
            lookup = key.item() if hasattr(key, "item") else key
            mapping[lookup] = woe
            iv += (good_share - bad_share) * woe
        self.mapping_[feature] = mapping
        self.iv_[feature] = float(iv)

    def _collapse_categories(self, feature: str, values: pd.Series) -> pd.Series:
        clean = values.fillna("__MISSING__").astype(str)
        return clean.where(clean.isin(self.allowed_categories_.get(feature, set())), "__OTHER__")

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        output: dict[str, np.ndarray] = {}
        for feature in self.numeric:
            values = pd.to_numeric(x[feature], errors="coerce").to_numpy(dtype=np.float64)
            codes = np.digitize(values, self.edges_[feature], right=True)
            codes[~np.isfinite(values)] = -1
            mapping = self.mapping_[feature]
            fallback = float(np.mean(list(mapping.values()))) if mapping else 0.0
            output[f"woe_{feature}"] = np.array([mapping.get(int(v), fallback) for v in codes])
        for feature in self.categorical:
            values = self._collapse_categories(feature, x[feature]).to_numpy(dtype=object)
            mapping = self.mapping_[feature]
            fallback = mapping.get("__OTHER__", float(np.mean(list(mapping.values()))) if mapping else 0.0)
            output[f"woe_{feature}"] = np.array([mapping.get(str(v), fallback) for v in values])
        return pd.DataFrame(output, index=x.index)


@dataclass
class FittedModel:
    name: str
    estimator: object
    numeric_features: list[str]
    categorical_features: list[str]
    woe_encoder: WOEEncoder | None = None
    iv: dict[str, float] | None = None

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        if self.woe_encoder is not None:
            transformed = self.woe_encoder.transform(x)
            return self.estimator.predict_proba(transformed)[:, 1]
        if self.name == "CatBoost":
            prepared = _catboost_frame(x, self.numeric_features, self.categorical_features)
            return self.estimator.predict_proba(prepared)[:, 1]
        prepared = _sklearn_frame(x, self.numeric_features, self.categorical_features)
        return self.estimator.predict_proba(prepared)[:, 1]


def _sklearn_frame(x: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    frame = x[numeric + categorical].copy()
    for feature in numeric:
        frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
    for feature in categorical:
        frame[feature] = frame[feature].fillna("__MISSING__").astype(str)
    return frame


def _catboost_frame(x: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    frame = _sklearn_frame(x, numeric, categorical)
    for feature in categorical:
        frame[feature] = frame[feature].astype(str)
    return frame


def fit_model(
    name: str,
    x: pd.DataFrame,
    y: np.ndarray,
    seed: int = 42,
    *,
    include_macro: bool = False,
) -> FittedModel:
    numeric = [feature for feature in FEATURE_NUMERIC if feature in x]
    if include_macro:
        missing = set(MACRO_FEATURE_NUMERIC) - set(x.columns)
        if missing:
            raise ValueError(f"Macro features are missing: {sorted(missing)}")
        numeric.extend(MACRO_FEATURE_NUMERIC)
    categorical = [feature for feature in FEATURE_CATEGORICAL if feature in x]
    y = np.asarray(y, dtype=np.int8)

    if name == "WOE scorecard":
        encoder = WOEEncoder(numeric, categorical).fit(x, y)
        transformed = encoder.transform(x)
        estimator = LogisticRegression(max_iter=500, solver="lbfgs", random_state=seed)
        estimator.fit(transformed, y)
        return FittedModel(name, estimator, numeric, categorical, encoder, encoder.iv_)

    if name == "Logistic regression":
        preprocessor = ColumnTransformer(
            transformers=[
                ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
                (
                    "categorical",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=100)),
                        ]
                    ),
                    categorical,
                ),
            ],
            remainder="drop",
            sparse_threshold=0.2,
        )
        estimator = Pipeline(
            [
                ("preprocess", preprocessor),
                ("model", LogisticRegression(alpha=2.0, max_iter=500, solver="lbfgs", random_state=seed)),
            ]
        )
        estimator.fit(_sklearn_frame(x, numeric, categorical), y)
        return FittedModel(name, estimator, numeric, categorical)

    if name == "LightGBM":
        preprocessor = ColumnTransformer(
            transformers=[
                ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric),
                (
                    "categorical",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=100)),
                        ]
                    ),
                    categorical,
                ),
            ],
            remainder="drop",
            sparse_threshold=0.2,
        )
        estimator = Pipeline(
            [
                ("preprocess", preprocessor),
                (
                    "model",
                    LGBMClassifier(
                        n_estimators=240,
                        learning_rate=0.04,
                        num_leaves=15,
                        max_depth=-1,
                        min_child_samples=100,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=3.0,
                        class_weight=None,
                        random_state=seed,
                        n_jobs=-1,
                        verbosity=-1,
                    ),
                ),
            ]
        )
        estimator.fit(_sklearn_frame(x, numeric, categorical), y)
        return FittedModel(name, estimator, numeric, categorical)

    if name == "CatBoost":
        estimator = CatBoostClassifier(
            iterations=260,
            depth=6,
            learning_rate=0.045,
            loss_function="Logloss",
            eval_metric="AUC",
            l2_leaf_reg=5.0,
            random_seed=seed,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
        )
        estimator.fit(
            _catboost_frame(x, numeric, categorical),
            y,
            cat_features=categorical,
        )
        return FittedModel(name, estimator, numeric, categorical)

    raise ValueError(f"Unknown model name: {name}")
