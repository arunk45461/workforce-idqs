"""
HR Query Engine
Translates structured query plans into PySpark DataFrame operations
against Workforce and Assignment parquet datasets.
"""

import json
import logging
import os
import time
from datetime import datetime
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="HR Query Engine", version="1.0.0")

WORKFORCE_PATH = os.getenv("WORKFORCE_DATA_PATH", "/app/data/workforce_data.parquet")
ASSIGNMENT_PATH = os.getenv("ASSIGNMENT_DATA_PATH", "/app/data/assignment_data.parquet")

# ---------------------------------------------------------------------------
# Spark session (lazy singleton)
# ---------------------------------------------------------------------------
_spark: SparkSession | None = None


def get_spark() -> SparkSession:
    global _spark
    if _spark is None:
        _spark = (
            SparkSession.builder.appName("HR-IDQS")
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.driver.memory", "2g")
            .getOrCreate()
        )
        _spark.sparkContext.setLogLevel("WARN")
        logger.info("Spark session initialised")
    return _spark


# DataFrame cache (loaded once per session)
_dfs: dict[str, DataFrame] = {}


def load_table(name: str) -> DataFrame:
    if name not in _dfs:
        spark = get_spark()
        path = WORKFORCE_PATH if name == "workforce" else ASSIGNMENT_PATH
        _dfs[name] = spark.read.parquet(path)
        logger.info("Loaded table '%s' from %s", name, path)
    return _dfs[name]


# ---------------------------------------------------------------------------
# Query plan execution helpers
# ---------------------------------------------------------------------------

def _apply_where(df: DataFrame, conditions: list[dict], table_name: str) -> DataFrame:
    """Apply WHERE conditions that belong to the given table."""
    for cond in conditions:
        if cond.get("table", table_name) != table_name:
            continue
        col = cond["column"]
        op = cond.get("operator", "=")
        val = cond["value"]

        if op == "=":
            df = df.filter(F.col(col) == val)
        elif op == "!=":
            df = df.filter(F.col(col) != val)
        elif op == ">":
            df = df.filter(F.col(col) > val)
        elif op == ">=":
            df = df.filter(F.col(col) >= val)
        elif op == "<":
            df = df.filter(F.col(col) < val)
        elif op == "<=":
            df = df.filter(F.col(col) <= val)
        elif op.lower() == "in":
            df = df.filter(F.col(col).isin(val if isinstance(val, list) else [val]))
        elif op.lower() == "like":
            df = df.filter(F.col(col).like(val))

    return df


def _apply_date_filters(df: DataFrame, date_filters: list[dict], table_name: str) -> DataFrame:
    """Apply date range filters (e.g. last N months)."""
    for flt in date_filters:
        if flt.get("table", table_name) != table_name:
            continue
        col = flt["column"]
        ftype = flt.get("type", "")
        if ftype == "last_n_months":
            n = int(flt.get("n", 3))
            cutoff = F.add_months(F.current_date(), -n)
            df = df.filter(F.col(col) >= cutoff)
        elif ftype == "last_n_days":
            n = int(flt.get("n", 30))
            cutoff = F.date_sub(F.current_date(), n)
            df = df.filter(F.col(col) >= cutoff)
        elif ftype == "last_n_years":
            n = int(flt.get("n", 1))
            cutoff = F.add_months(F.current_date(), -n * 12)
            df = df.filter(F.col(col) >= cutoff)
    return df


def _add_derived_columns(df: DataFrame, table_name: str) -> DataFrame:
    """Add computed HR columns (tenure_years, etc.)."""
    if table_name == "workforce" and "startDate" in df.columns:
        df = df.withColumn(
            "tenure_years",
            F.round(F.datediff(F.current_date(), F.col("startDate")) / 365.25, 2),
        )
    return df


def _apply_aggregations(df: DataFrame, plan: dict) -> DataFrame:
    """Apply GROUP BY and aggregations from the query plan."""
    group_by = plan.get("group_by", [])
    aggs = plan.get("aggregations", [])
    if not aggs:
        return df

    agg_exprs = []
    for agg in aggs:
        func = agg.get("function", "count").lower()
        col = agg.get("column", "*")
        alias = agg.get("alias", f"{func}_{col}")

        if func == "count":
            expr = F.countDistinct(col) if col == "personIdExternal" else F.count(col)
        elif func == "avg":
            expr = F.avg(col)
        elif func == "sum":
            expr = F.sum(col)
        elif func == "max":
            expr = F.max(col)
        elif func == "min":
            expr = F.min(col)
        else:
            expr = F.count(col)

        agg_exprs.append(expr.alias(alias))

    if group_by:
        df = df.groupBy(*group_by).agg(*agg_exprs)
    else:
        df = df.agg(*agg_exprs)

    return df


def _apply_order_by(df: DataFrame, order_by: list[dict]) -> DataFrame:
    for item in order_by:
        col = item.get("column")
        direction = item.get("direction", "asc").lower()
        if col in df.columns:
            df = df.orderBy(F.col(col).desc() if direction == "desc" else F.col(col).asc())
    return df


def _apply_select(df: DataFrame, select_cols: list[str]) -> DataFrame:
    existing = [c for c in select_cols if c in df.columns]
    if existing:
        return df.select(*existing)
    return df


def format_hr_results(df: DataFrame, plan: dict, limit: int = 200) -> dict:
    """Convert a Spark DataFrame to a JSON-serialisable dict with HR context."""
    rows = df.limit(limit).collect()
    columns = df.columns
    data = [dict(zip(columns, [str(v) if v is not None else None for v in row])) for row in rows]
    return {
        "columns": columns,
        "rows": data,
        "row_count": len(data),
        "business_context": plan.get("business_context", ""),
        "intent": plan.get("intent", ""),
    }


# ---------------------------------------------------------------------------
# Main execution function
# ---------------------------------------------------------------------------

def execute_hr_query_plan(plan: dict) -> dict:
    """Execute a structured HR query plan and return formatted results."""
    tables = plan.get("tables", [])
    joins = plan.get("joins", [])
    where_conds = plan.get("where", [])
    date_filters = plan.get("date_filters", [])
    limit = plan.get("limit")

    # Load and prepare tables
    dfs: dict[str, DataFrame] = {}
    for table in tables:
        df = load_table(table)
        df = _add_derived_columns(df, table)
        df = _apply_where(df, where_conds, table)
        df = _apply_date_filters(df, date_filters, table)
        dfs[table] = df

    # Build result DataFrame
    if len(dfs) == 1:
        result_df = list(dfs.values())[0]
    elif len(dfs) >= 2 and joins:
        # Use the first join spec
        j = joins[0]
        left = dfs.get(j.get("left_table", "workforce"))
        right = dfs.get(j.get("right_table", "assignment"))
        join_col = j.get("on", "personIdExternal")
        join_type = j.get("type", "inner")

        # Disambiguate duplicate column names (keep left table's columns)
        right_cols_to_drop = [c for c in right.columns if c in left.columns and c != join_col]
        for c in right_cols_to_drop:
            right = right.withColumnRenamed(c, f"assignment_{c}")

        result_df = left.join(right, join_col, join_type)
    elif len(dfs) >= 2:
        # No explicit join spec — default inner join on personIdExternal
        wf = dfs.get("workforce")
        asgn = dfs.get("assignment")
        if wf is not None and asgn is not None:
            result_df = wf.join(asgn, "personIdExternal", "inner")
        else:
            result_df = list(dfs.values())[0]
    else:
        raise ValueError("No tables specified in query plan")

    # Management hierarchy special case: filter managers with > N direct reports
    intent = plan.get("intent", "")
    if intent == "management_hierarchy":
        result_df = _apply_aggregations(result_df, plan)
        result_df = result_df.filter(F.col("direct_reports") >= 1)
        result_df = _apply_order_by(result_df, plan.get("order_by", []))
        if limit:
            result_df = result_df.limit(limit)
        return format_hr_results(result_df, plan)

    # Apply aggregations if present
    if plan.get("aggregations"):
        result_df = _apply_aggregations(result_df, plan)
        result_df = _apply_order_by(result_df, plan.get("order_by", []))
        if limit:
            result_df = result_df.limit(limit)
    else:
        # Projection → select → order → limit
        select_cols = plan.get("select", [])
        if select_cols:
            result_df = _apply_select(result_df, select_cols)
        result_df = _apply_order_by(result_df, plan.get("order_by", []))
        if limit:
            result_df = result_df.limit(limit)

    return format_hr_results(result_df, plan)


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.on_event("startup")
def warm_up():
    """Pre-load DataFrames and initialise Spark."""
    try:
        load_table("workforce")
        load_table("assignment")
        logger.info("Workforce and Assignment datasets pre-loaded.")
    except Exception as e:
        logger.warning("Pre-load failed (will retry on first request): %s", e)


@app.get("/health")
def health():
    return {"status": "ok"}


class ExecuteRequest(BaseModel):
    query_plan: dict[str, Any]


class ExecuteResponse(BaseModel):
    columns: list[str]
    rows: list[dict]
    row_count: int
    business_context: str
    intent: str
    execution_time_seconds: float


@app.post("/execute", response_model=ExecuteResponse)
def execute(req: ExecuteRequest):
    """Execute a structured HR query plan and return results."""
    start = time.time()
    try:
        result = execute_hr_query_plan(req.query_plan)
    except Exception as e:
        logger.exception("Query execution failed")
        raise HTTPException(status_code=500, detail=str(e))

    elapsed = round(time.time() - start, 3)
    return {**result, "execution_time_seconds": elapsed}


@app.get("/schema/{table_name}")
def get_schema(table_name: str):
    """Return the inferred Spark schema for a given table."""
    try:
        df = load_table(table_name)
        schema = {field.name: str(field.dataType) for field in df.schema.fields}
        return {"table": table_name, "schema": schema, "row_count": df.count()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/preview/{table_name}")
def preview_table(table_name: str, limit: int = 5):
    """Return the first N rows of a table for inspection."""
    try:
        df = load_table(table_name)
        rows = df.limit(limit).collect()
        cols = df.columns
        data = [dict(zip(cols, [str(v) for v in row])) for row in rows]
        return {"table": table_name, "columns": cols, "rows": data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    port = int(os.getenv("SERVICE_PORT", 8002))
    uvicorn.run(app, host="0.0.0.0", port=port)
