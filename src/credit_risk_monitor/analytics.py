"""DuckDB portfolio analytics over normalized loan-month Parquet."""

from __future__ import annotations

import re
from pathlib import Path

import duckdb


def _safe_path(path: str | Path) -> str:
    return str(Path(path).expanduser().resolve()).replace("'", "''")


def run_portfolio_analytics(
    performance_parquet: str | Path,
    origination_parquet: str | Path,
    output_dir: str | Path,
) -> dict[str, object]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(database=":memory:")
    conn.execute(
        f"CREATE VIEW performance AS SELECT * FROM read_parquet('{_safe_path(performance_parquet)}')"
    )
    conn.execute(
        f"CREATE VIEW origination AS SELECT * FROM read_parquet('{_safe_path(origination_parquet)}')"
    )
    sql = (Path(__file__).resolve().parents[2] / "sql" / "portfolio_monitoring.sql").read_text(
        encoding="utf-8"
    )
    sql = re.sub(r"(?m)^\s*--.*$", "", sql)
    statements = [
        part.strip()
        for part in sql.split(";")
        if part.strip()
    ]
    if len(statements) != 3:
        raise ValueError(f"Expected 3 portfolio queries, found {len(statements)}")
    result_names = ["monthly_portfolio", "roll_rate_matrix", "vintage_performance"]
    counts: dict[str, int] = {}
    for name, statement in zip(result_names, statements, strict=True):
        frame = conn.execute(statement).fetchdf()
        frame.to_parquet(output / f"{name}.parquet", index=False)
        frame.to_csv(output / f"{name}.csv", index=False)
        counts[name] = len(frame)
    conn.close()
    return {"output_dir": str(output.resolve()), "result_rows": counts}
