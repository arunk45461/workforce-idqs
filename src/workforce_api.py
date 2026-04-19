"""
Workforce API Gateway
Main entry point for the HR IDQS system.
Orchestrates calls to the metadata, NLP, and query engine services.
"""

import logging
import os
import time
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Workforce IDQS API",
    description="Intelligent Data Querying System for HR Workforce Analytics",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

METADATA_URL = os.getenv("METADATA_SERVICE_URL", "http://hr-metadata-service:8001")
NLP_PROCESSOR_URL = os.getenv("NLP_PROCESSOR_URL", "http://workforce-query-processor:8003")
QUERY_ENGINE_URL = os.getenv("QUERY_ENGINE_URL", "http://workforce-query-processor:8002")

TIMEOUT = httpx.Timeout(30.0)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class HRQueryRequest(BaseModel):
    query: str
    limit: int | None = None


class HRQueryResponse(BaseModel):
    query: str
    intent: str
    business_context: str
    columns: list[str]
    rows: list[dict[str, Any]]
    row_count: int
    execution_time_seconds: float
    query_plan: dict[str, Any]
    nlp_source: str  # "llm" or "rule_based"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _call_nlp(query: str) -> dict:
    resp = httpx.post(
        f"{NLP_PROCESSOR_URL}/process",
        json={"query": query},
        timeout=TIMEOUT,
    )
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=f"NLP service error: {resp.text}")
    return resp.json()


def _call_execute(query_plan: dict) -> dict:
    resp = httpx.post(
        f"{QUERY_ENGINE_URL}/execute",
        json={"query_plan": query_plan},
        timeout=TIMEOUT,
    )
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=f"Query engine error: {resp.text}")
    return resp.json()


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    """Health check — also pings downstream services."""
    statuses = {"api_gateway": "ok"}
    for name, url in [("metadata_service", METADATA_URL), ("nlp_processor", NLP_PROCESSOR_URL), ("query_engine", QUERY_ENGINE_URL)]:
        try:
            r = httpx.get(f"{url}/health", timeout=5)
            statuses[name] = "ok" if r.status_code == 200 else "degraded"
        except Exception:
            statuses[name] = "unreachable"
    return statuses


@app.post("/query", response_model=HRQueryResponse)
def run_query(req: HRQueryRequest):
    """
    Main endpoint: accepts a natural language HR query, converts it to a
    PySpark plan, executes it, and returns structured results.
    """
    t0 = time.time()

    # Step 1 – NLP processing
    nlp_result = _call_nlp(req.query)
    query_plan: dict = nlp_result["query_plan"]
    nlp_source: str = nlp_result["source"]

    # Override limit if provided by caller
    if req.limit is not None:
        query_plan["limit"] = req.limit

    # Step 2 – Execution
    exec_result = _call_execute(query_plan)

    total_time = round(time.time() - t0, 3)

    return HRQueryResponse(
        query=req.query,
        intent=exec_result.get("intent", query_plan.get("intent", "")),
        business_context=exec_result.get("business_context", ""),
        columns=exec_result["columns"],
        rows=exec_result["rows"],
        row_count=exec_result["row_count"],
        execution_time_seconds=total_time,
        query_plan=query_plan,
        nlp_source=nlp_source,
    )


@app.get("/metadata/catalog")
def get_catalog():
    """Proxy to the HR Metadata Service catalog."""
    resp = httpx.get(f"{METADATA_URL}/catalog", timeout=TIMEOUT)
    return resp.json()


@app.get("/metadata/glossary")
def get_glossary():
    """Return the HR business glossary."""
    resp = httpx.get(f"{METADATA_URL}/glossary", timeout=TIMEOUT)
    return resp.json()


@app.get("/metadata/glossary/search")
def search_glossary(term: str):
    resp = httpx.get(f"{METADATA_URL}/glossary/search", params={"term": term}, timeout=TIMEOUT)
    if resp.status_code == 404:
        raise HTTPException(status_code=404, detail=f"Term '{term}' not found in glossary")
    return resp.json()


@app.get("/data/preview/{table_name}")
def preview(table_name: str, limit: int = 5):
    """Preview raw rows from a table."""
    resp = httpx.get(
        f"{QUERY_ENGINE_URL}/preview/{table_name}",
        params={"limit": limit},
        timeout=TIMEOUT,
    )
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=resp.text)
    return resp.json()


@app.get("/data/schema/{table_name}")
def schema(table_name: str):
    """Return the Spark-inferred schema for a table."""
    resp = httpx.get(f"{QUERY_ENGINE_URL}/schema/{table_name}", timeout=TIMEOUT)
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=resp.text)
    return resp.json()


@app.get("/examples")
def get_examples():
    """Return example HR queries grouped by category."""
    return {
        "basic_workforce": [
            "How many active employees do we have?",
            "Show headcount by division",
            "List employees hired in the last 3 months",
        ],
        "assignment_analysis": [
            "Count of active assignments by employment type",
            "Average standard hours by department for full-time assignments",
            "Employees with multiple active assignments",
        ],
        "cross_table_analytics": [
            "Active employees in Technology division with primary assignments",
            "Manager hierarchy with direct report counts",
        ],
        "tenure_and_org": [
            "Average tenure by department for full-time employees",
            "Show workforce distribution by organizational structure",
        ],
    }


if __name__ == "__main__":
    port = int(os.getenv("SERVICE_PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
