from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import polars as pl

from credit_risk_monitor.drift import numeric_psi
from credit_risk_monitor.experiment import _mature
from credit_risk_monitor.features import active_snapshot, build_feature_panel
from credit_risk_monitor.layout import FEATURE_CATEGORICAL, FEATURE_NUMERIC
from credit_risk_monitor.metrics import evaluate_predictions, expected_loss_sensitivity
from credit_risk_monitor.models import WOEEncoder, fit_model


def _loan_rows(loan_id: str, *, length: int, event: tuple[int, str] | None = None) -> list[dict]:
    rows = []
    for offset in range(length):
        year = 2020 + (offset // 12)
        month = 1 + (offset % 12)
        status = "00"
        zero_code = None
        bucket = 0
        if event and offset == event[0]:
            kind = event[1]
            if kind == "dpd":
                status, bucket = "03", 3
            else:
                zero_code = kind
        rows.append(
            {
                "loan_id": loan_id,
                "report_month": date(year, month, 1),
                "current_upb": 200_000.0,
                "delinq_status": status,
                "delinq_bucket": bucket,
                "loan_age_months": offset + 1,
                "remaining_months": 359 - offset,
                "modification_flag": "N",
                "zero_balance_code": zero_code,
                "zero_balance_effective_month": None,
                "current_rate": 4.0,
                "last_paid_month": None,
                "actual_loss_outcome_only": None,
                "zero_balance_removal_upb_outcome_only": None,
                "disaster_delinquency_flag": "N",
                "borrower_assistance_plan": "N",
                "interest_bearing_upb": 200_000.0,
            }
        )
    return rows


def _origination_rows(loan_ids: list[str]) -> pl.DataFrame:
    rows = []
    for loan_id in loan_ids:
        rows.append(
            {
                "loan_id": loan_id,
                "origination_vintage": 2005,
                "fico_at_origination": 720,
                "vantage_score_at_origination": 700,
                "original_dti": 32.0,
                "original_cltv": 80.0,
                "original_ltv": 80.0,
                "original_upb": 220_000.0,
                "original_rate": 4.25,
                "original_term_months": 360,
                "mortgage_insurance_pct": 0.0,
                "number_of_units": 1,
                "number_of_borrowers": 1,
                "first_time_homebuyer": "N",
                "occupancy_status": "P",
                "channel": "R",
                "amortization_type": "FRM",
                "property_state": "CA",
                "property_type": "SF",
                "loan_purpose": "P",
                "interest_only_flag": "N",
                "property_valuation_method": 1,
            }
        )
    return pl.DataFrame(rows)


def test_forward_label_event_payoff_censor_and_maturity(tmp_path):
    cases = {
        "third_party_sale": _loan_rows("third_party_sale", length=5, event=(3, "02")),
        "short_sale": _loan_rows("short_sale", length=5, event=(3, "03")),
        "reo_disposition": _loan_rows("reo_disposition", length=5, event=(3, "09")),
        "delinquency": _loan_rows("delinquency", length=13, event=(10, "dpd")),
        "payoff": _loan_rows("payoff", length=7, event=(6, "01")),
        "censored": _loan_rows("censored", length=7, event=(6, "15")),
        "clean": _loan_rows("clean", length=13),
        "immature": _loan_rows("immature", length=5),
    }
    performance = pl.DataFrame([row for rows in cases.values() for row in rows])
    origination = _origination_rows(list(cases))
    orig_path = tmp_path / "orig.parquet"
    perf_path = tmp_path / "perf.parquet"
    output_path = tmp_path / "panel.parquet"
    origination.write_parquet(orig_path)
    performance.write_parquet(perf_path)

    summary = build_feature_panel(orig_path, perf_path, output_path)
    assert summary["loan_month_rows"] == performance.height
    first_rows = pl.read_parquet(output_path).filter(pl.col("report_month") == date(2020, 1, 1))
    targets = dict(first_rows.select("loan_id", "severe_delinquency_12m").iter_rows())

    assert targets["third_party_sale"] == 1
    assert targets["short_sale"] == 1
    assert targets["reo_disposition"] == 1
    assert targets["delinquency"] == 1
    assert targets["payoff"] == 0
    assert targets["censored"] is None
    assert targets["clean"] == 0
    assert targets["immature"] is None

    january = first_rows.filter(pl.col("loan_id") == "clean").row(0, named=True)
    assert january["decision_date"] == date(2020, 2, 29)
    assert january["outcome_available_date"] == date(2021, 2, 28)
    current = active_snapshot(output_path, 2020, 1)
    assert current.height == len(cases)
    assert "severe_delinquency_12m" not in current.columns


def test_feature_contract_excludes_outcomes():
    features = set(FEATURE_NUMERIC + FEATURE_CATEGORICAL)
    assert "actual_loss_outcome_only" not in features
    assert "zero_balance_code" not in features
    assert "zero_balance_effective_month" not in features
    assert "severe_delinquency_12m" not in features


def test_metrics_and_loss_sensitivity_are_exposure_weighted():
    y = np.array([0, 0, 1, 1], dtype=np.int8)
    p = np.array([0.05, 0.15, 0.75, 0.85])
    result = evaluate_predictions(y, p, exposure=np.array([100.0, 200.0, 300.0, 400.0]))
    assert result["roc_auc"] == 1.0
    assert result["gini"] == 1.0
    assert result["events"] == 2
    assert result["observed_expected"] > 0
    assert expected_loss_sensitivity(np.array([0.1]), np.array([100.0]), (0.5,))["lgd_50pct"] == 5.0


def test_numeric_psi_includes_missingness_shift():
    reference = np.array([1.0, 2.0, 3.0, 4.0, np.nan, np.nan])
    current = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert numeric_psi(reference, current) > 0.1

    same_values_with_missing_shift = numeric_psi(
        np.array([4.0, 4.0, 4.0, 4.0, 4.0, np.nan]),
        np.array([4.0, 4.0, 4.0, 4.0, 4.0, 4.0]),
    )
    assert same_values_with_missing_shift > 1.0


def test_woe_freezes_category_mapping_and_keeps_missing_bin_distinct():
    x = pd.DataFrame(
        {
            "fico_at_origination": [600.0, 610.0, 620.0, 680.0, 700.0, np.nan] * 4,
            "property_state": ["CA", "NY", "CA", "NY", "CA", None] * 4,
        }
    )
    y = np.array([0, 1, 0, 0, 1, 1] * 4)
    encoder = WOEEncoder(["fico_at_origination"], ["property_state"], min_category_count=2).fit(x, y)
    assert -1 in encoder.mapping_["fico_at_origination"]
    mapped = encoder.transform(pd.DataFrame({"fico_at_origination": [np.nan], "property_state": ["NEW"]}))
    assert np.isfinite(mapped.to_numpy()).all()
    assert "NEW" not in encoder.allowed_categories_["property_state"]


def test_logistic_model_smoke_fit():
    x = pd.DataFrame(
        {
            "fico_at_origination": np.linspace(580, 800, 120),
            "property_state": ["CA", "TX", "NY"] * 40,
        }
    )
    y = np.array([int(value < 680) for value in x["fico_at_origination"]], dtype=np.int8)
    model = fit_model("Logistic regression", x, y)
    probabilities = model.predict_proba(x)
    assert probabilities.shape == (120,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))


def test_update_clock_excludes_outcomes_available_on_decision_date():
    rows = pd.DataFrame(
        {
            "outcome_available_date": pd.to_datetime(["2020-07-30", "2020-07-31", "2020-08-01"]),
            "loan_id": ["a", "b", "c"],
        }
    )
    eligible = _mature(rows, pd.Timestamp("2020-07-31"))
    assert eligible["loan_id"].tolist() == ["a"]
