"""Point-in-time macro variables from ALFRED vintages, without an API key."""

from __future__ import annotations

import io
import re
import time
from datetime import date, datetime
from pathlib import Path

import polars as pl
import requests

ALFRED_GRAPH_URL = "https://alfred.stlouisfed.org/graph/alfredgraph.csv"
MACRO_SERIES = {
    "UNRATE": "unemployment",
}


def _date_from_vintage_column(column: str, series_id: str) -> date | None:
    match = re.fullmatch(rf"{re.escape(series_id)}_(\d{{8}})", column)
    if not match:
        return None
    return datetime.strptime(match.group(1), "%Y%m%d").date()


def _latest_asof_rows(frame: pl.DataFrame, series_id: str) -> list[dict[str, object]]:
    if "observation_date" not in frame.columns:
        raise ValueError(f"ALFRED response for {series_id} has no observation_date column")
    long_rows: list[dict[str, object]] = []
    for column in frame.columns:
        vintage_date = _date_from_vintage_column(column, series_id)
        if vintage_date is None:
            continue
        values = frame.select(
            pl.col("observation_date").str.to_date(strict=False).alias("observation_date"),
            pl.col(column).cast(pl.Float64, strict=False).alias("value"),
        ).filter(pl.col("value").is_finite() & pl.col("observation_date").is_not_null())
        if values.is_empty():
            long_rows.append({"vintage_date": vintage_date, "observation_date": None, "value": None})
            continue
        latest = values.sort("observation_date").tail(1).row(0, named=True)
        long_rows.append(
            {
                "vintage_date": vintage_date,
                "observation_date": latest["observation_date"],
                "value": latest["value"],
            }
        )
    return long_rows


def _yoy_change(frame: pl.DataFrame, series_id: str, vintage_date: date, latest_date: date) -> float | None:
    column = f"{series_id}_{vintage_date:%Y%m%d}"
    if column not in frame.columns:
        return None
    date_to_value = {
        row["observation_date"]: row["value"]
        for row in frame.select(
            pl.col("observation_date").str.to_date(strict=False).alias("observation_date"),
            pl.col(column).cast(pl.Float64, strict=False).alias("value"),
        ).filter(pl.col("value").is_finite() & pl.col("observation_date").is_not_null()).iter_rows(named=True)
    }
    prior_date = latest_date.replace(year=latest_date.year - 1)
    latest_value = date_to_value.get(latest_date)
    prior_value = date_to_value.get(prior_date)
    if latest_value is None or prior_value is None or prior_value == 0:
        return None
    return float(latest_value / prior_value - 1.0)


def download_macro_asof(
    vintage_dates: list[date],
    output_path: str | Path,
    *,
    timeout_seconds: int = 60,
    pause_seconds: float = 0.25,
) -> dict[str, object]:
    """Download latest published macro observations as known at each vintage date.

    ALFRED pairs repeated series IDs with repeated vintage dates. Batches are
    limited to 12 dates and every response header is checked against the request.
    """
    dates = sorted(set(vintage_dates))
    if not dates:
        raise ValueError("At least one ALFRED vintage date is required")
    all_series_rows: dict[str, dict[date, dict[str, object]]] = {}
    for series_id, prefix in MACRO_SERIES.items():
        rows_by_date: dict[date, dict[str, object]] = {}
        for start in range(0, len(dates), 12):
            batch = dates[start : start + 12]
            ids = ",".join([series_id] * len(batch))
            vintages = ",".join(item.isoformat() for item in batch)
            response = requests.get(
                ALFRED_GRAPH_URL,
                params={"id": ids, "vintage_date": vintages},
                timeout=timeout_seconds,
            )
            response.raise_for_status()
            frame = pl.read_csv(io.BytesIO(response.content), infer_schema_length=1000)
            expected_headers = {f"{series_id}_{item:%Y%m%d}" for item in batch}
            found_headers = set(frame.columns) - {"observation_date"}
            if found_headers != expected_headers:
                raise ValueError(
                    f"ALFRED headers for {series_id} did not match requested vintages: "
                    f"expected={sorted(expected_headers)}, found={sorted(found_headers)}"
                )
            for row in _latest_asof_rows(frame, series_id):
                vintage_date = row["vintage_date"]
                if vintage_date not in batch:
                    raise ValueError(f"Unexpected vintage {vintage_date} in ALFRED response")
                rows_by_date[vintage_date] = {
                    f"{prefix}_latest": row["value"],
                    f"{prefix}_observation_date": row["observation_date"],
                }
                if series_id == "UNRATE" and row["observation_date"]:
                    change = _yoy_change(frame, series_id, vintage_date, row["observation_date"])
                    rows_by_date[vintage_date]["unemployment_change_12m"] = change
            if start + 12 < len(dates) and pause_seconds:
                time.sleep(pause_seconds)
        all_series_rows[prefix] = rows_by_date

    output_rows: list[dict[str, object]] = []
    for vintage in dates:
        row: dict[str, object] = {"vintage_date": vintage, "report_year": vintage.year}
        for prefix in MACRO_SERIES.values():
            row.update(all_series_rows[prefix].get(vintage, {}))
        output_rows.append(row)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(output_rows).sort("vintage_date").write_parquet(output, compression="zstd")
    return {
        "rows": len(output_rows),
        "series": list(MACRO_SERIES),
        "first_vintage": dates[0],
        "last_vintage": dates[-1],
        "path": str(output),
        "source_url": ALFRED_GRAPH_URL,
    }
