"""
Workforce NLP Processor
HR-aware LLM component that converts natural language queries
into structured query plans for the Spark execution engine.
"""

import json
import logging
import os
import re
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Workforce NLP Processor", version="1.0.0")

METADATA_SERVICE_URL = os.getenv("METADATA_SERVICE_URL", "http://hr-metadata-service:8001")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# ---------------------------------------------------------------------------
# HR System Prompt (matches exercise specification)
# ---------------------------------------------------------------------------
HR_SYSTEM_PROMPT = """
You are a SuccessFactors query generator specialized in workforce analytics.
Convert natural language HR queries to structured query plans.

Available HR tables:
- workforce: Employee master data (personIdExternal, startDate, status, division, department, location, managerId, etc.)
- assignment: Job assignments (assignmentIdExternal, personIdExternal, assignmentStatus, isPrimary, assignmentType, jobCode, payGrade, standardHours, flsaStatus, etc.)

HR Business Rules:
- Active employees: status = 'A' in workforce
- Active assignments: assignmentStatus = 'A' in assignment
- Primary assignments: isPrimary = true (each employee has exactly one)
- Headcount: count of unique personIdExternal
- Tenure: calculated from startDate to current date in years (datediff(current_date(), startDate) / 365.25)
- Full-time: assignmentType = 'FULL-TIME'
- Part-time: assignmentType = 'PART-TIME'

Return ONLY valid JSON (no markdown, no explanation) in this exact format:
{
  "intent": "workforce_analytics|organizational_analysis|assignment_analysis|management_hierarchy",
  "tables": ["workforce", "assignment"],
  "joins": [{"left_table": "workforce", "right_table": "assignment", "on": "personIdExternal", "type": "inner|left|left_semi"}],
  "select": ["column1", "column2"],
  "where": [{"table": "workforce", "column": "status", "operator": "=", "value": "A"}],
  "group_by": ["department"],
  "aggregations": [{"function": "count|avg|sum|max|min", "column": "personIdExternal", "alias": "headcount"}],
  "order_by": [{"column": "headcount", "direction": "desc"}],
  "limit": 10,
  "date_filters": [{"table": "workforce", "column": "startDate", "type": "last_n_months", "n": 6}],
  "business_context": "Plain-English description of the HR business logic applied"
}
If a field is not needed, omit it or use an empty list.
"""

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class NLPRequest(BaseModel):
    query: str
    context: dict | None = None  # optional extra metadata hints


class QueryPlan(BaseModel):
    intent: str
    tables: list[str]
    joins: list[dict] = []
    select: list[str] = []
    where: list[dict] = []
    group_by: list[str] = []
    aggregations: list[dict] = []
    order_by: list[dict] = []
    limit: int | None = None
    date_filters: list[dict] = []
    business_context: str = ""
    raw_query: str = ""


# ---------------------------------------------------------------------------
# Metadata fetching (used to enrich prompts)
# ---------------------------------------------------------------------------

_catalog_cache: dict | None = None


def _fetch_catalog() -> dict:
    global _catalog_cache
    if _catalog_cache:
        return _catalog_cache
    try:
        resp = httpx.get(f"{METADATA_SERVICE_URL}/catalog", timeout=5)
        resp.raise_for_status()
        _catalog_cache = resp.json()
        return _catalog_cache
    except Exception as e:
        logger.warning("Could not fetch catalog from metadata service: %s", e)
        return {}


def _build_column_hint(catalog: dict) -> str:
    """Generate a compact column listing to inject into the LLM prompt."""
    lines = []
    for table, info in catalog.items():
        cols = list(info.get("columns", {}).keys())
        lines.append(f"- {table}: {', '.join(cols[:25])}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM interaction
# ---------------------------------------------------------------------------

def _call_llm(user_query: str) -> dict:
    """Call the OpenAI API and parse the returned JSON query plan."""
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY environment variable not set")

    client = OpenAI(api_key=OPENAI_API_KEY)

    catalog = _fetch_catalog()
    col_hint = _build_column_hint(catalog)
    enriched_system = HR_SYSTEM_PROMPT
    if col_hint:
        enriched_system += f"\n\nActual column names available:\n{col_hint}"

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": enriched_system},
            {"role": "user", "content": user_query},
        ],
        temperature=0,
        max_tokens=800,
    )

    raw = response.choices[0].message.content.strip()
    # Strip any accidental markdown fences
    raw = re.sub(r"^```(?:json)?", "", raw).strip()
    raw = re.sub(r"```$", "", raw).strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        logger.error("LLM returned non-JSON: %s", raw)
        raise ValueError(f"LLM output could not be parsed as JSON: {e}")


# ---------------------------------------------------------------------------
# Rule-based fallback (no LLM key required for demo)
# ---------------------------------------------------------------------------

KEYWORD_RULES = [
    # (keywords_required, query_plan_template)
    (
        ["headcount", "division"],
        {
            "intent": "organizational_analysis",
            "tables": ["workforce"],
            "select": ["division"],
            "where": [{"table": "workforce", "column": "status", "operator": "=", "value": "A"}],
            "group_by": ["division"],
            "aggregations": [{"function": "count", "column": "personIdExternal", "alias": "headcount"}],
            "order_by": [{"column": "headcount", "direction": "desc"}],
            "business_context": "Headcount of active employees grouped by division",
        },
    ),
    (
        ["active", "employee"],
        {
            "intent": "workforce_analytics",
            "tables": ["workforce"],
            "select": ["personIdExternal", "status", "division", "department"],
            "where": [{"table": "workforce", "column": "status", "operator": "=", "value": "A"}],
            "aggregations": [{"function": "count", "column": "personIdExternal", "alias": "headcount"}],
            "business_context": "Count of active employees (status = 'A')",
        },
    ),
    (
        ["department", "count"],
        {
            "intent": "organizational_analysis",
            "tables": ["workforce"],
            "select": ["department"],
            "group_by": ["department"],
            "aggregations": [{"function": "count", "column": "personIdExternal", "alias": "headcount"}],
            "order_by": [{"column": "headcount", "direction": "desc"}],
            "limit": 5,
            "business_context": "Top departments by employee headcount",
        },
    ),
    (
        ["tenure", "department"],
        {
            "intent": "workforce_analytics",
            "tables": ["workforce"],
            "select": ["department"],
            "where": [{"table": "workforce", "column": "status", "operator": "=", "value": "A"}],
            "group_by": ["department"],
            "aggregations": [{"function": "avg", "column": "tenure_years", "alias": "avg_tenure_years"}],
            "order_by": [{"column": "avg_tenure_years", "direction": "desc"}],
            "business_context": "Average tenure in years per department for active employees",
        },
    ),
    (
        ["manager", "direct report"],
        {
            "intent": "management_hierarchy",
            "tables": ["workforce"],
            "select": ["manager"],
            "where": [{"table": "workforce", "column": "status", "operator": "=", "value": "A"}],
            "group_by": ["manager"],
            "aggregations": [{"function": "count", "column": "personIdExternal", "alias": "direct_reports"}],
            "order_by": [{"column": "direct_reports", "direction": "desc"}],
            "business_context": "Managers and their direct report counts for active employees",
        },
    ),
    (
        ["standard hours", "department"],
        {
            "intent": "assignment_analysis",
            "tables": ["workforce", "assignment"],
            "joins": [{"left_table": "workforce", "right_table": "assignment", "on": "personIdExternal", "type": "inner"}],
            "select": ["department"],
            "where": [
                {"table": "assignment", "column": "assignmentStatus", "operator": "=", "value": "A"},
                {"table": "assignment", "column": "assignmentType", "operator": "=", "value": "FULL-TIME"},
            ],
            "group_by": ["department"],
            "aggregations": [{"function": "avg", "column": "standardHours", "alias": "avg_standard_hours"}],
            "business_context": "Average standard hours for active full-time assignments grouped by department",
        },
    ),
    (
        ["hired", "month"],
        {
            "intent": "workforce_analytics",
            "tables": ["workforce"],
            "select": ["personIdExternal", "startDate", "division", "department"],
            "date_filters": [{"table": "workforce", "column": "startDate", "type": "last_n_months", "n": 3}],
            "order_by": [{"column": "startDate", "direction": "desc"}],
            "business_context": "Employees hired in the last 3 months ordered by hire date",
        },
    ),
    (
        ["technology", "assignment"],
        {
            "intent": "assignment_analysis",
            "tables": ["workforce", "assignment"],
            "joins": [{"left_table": "workforce", "right_table": "assignment", "on": "personIdExternal", "type": "inner"}],
            "select": ["personIdExternal", "division", "department", "assignmentStatus", "isPrimary"],
            "where": [
                {"table": "workforce", "column": "status", "operator": "=", "value": "A"},
                {"table": "workforce", "column": "division", "operator": "=", "value": "Technology"},
                {"table": "assignment", "column": "isPrimary", "operator": "=", "value": True},
            ],
            "business_context": "Active employees in Technology division with their primary assignment",
        },
    ),
    (
        ["active", "assignment", "employment type"],
        {
            "intent": "assignment_analysis",
            "tables": ["assignment"],
            "select": ["assignmentType"],
            "where": [{"table": "assignment", "column": "assignmentStatus", "operator": "=", "value": "A"}],
            "group_by": ["assignmentType"],
            "aggregations": [{"function": "count", "column": "assignmentIdExternal", "alias": "count"}],
            "order_by": [{"column": "count", "direction": "desc"}],
            "business_context": "Count of active assignments grouped by employment type",
        },
    ),
]


def _rule_based_plan(query: str) -> dict | None:
    """Return a canned plan if the query matches a known keyword pattern."""
    q = query.lower()
    for keywords, plan in KEYWORD_RULES:
        if all(kw in q for kw in keywords):
            return {**plan, "raw_query": query}
    return None


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "llm_configured": bool(OPENAI_API_KEY)}


class NLPResponse(BaseModel):
    query_plan: dict[str, Any]
    source: str  # "llm" | "rule_based"


@app.post("/process", response_model=NLPResponse)
def process_query(req: NLPRequest):
    """
    Convert a natural-language HR query into a structured query plan.
    Uses LLM if API key is configured, otherwise falls back to rule-based matching.
    """
    query = req.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query must not be empty")

    # Try rule-based first (fast, no API cost)
    plan = _rule_based_plan(query)
    source = "rule_based"

    if plan is None and OPENAI_API_KEY:
        try:
            plan = _call_llm(query)
            plan["raw_query"] = query
            source = "llm"
        except Exception as e:
            logger.error("LLM call failed: %s", e)
            raise HTTPException(status_code=502, detail=f"LLM processing failed: {e}")

    if plan is None:
        raise HTTPException(
            status_code=422,
            detail=(
                "Could not interpret query. No OPENAI_API_KEY is set and the query did not "
                "match any known HR patterns. Try queries like: 'active employees', "
                "'headcount by division', 'average tenure by department'."
            ),
        )

    return NLPResponse(query_plan=plan, source=source)


@app.get("/supported-intents")
def supported_intents():
    return {
        "intents": [
            "workforce_analytics",
            "organizational_analysis",
            "assignment_analysis",
            "management_hierarchy",
        ]
    }


@app.get("/example-queries")
def example_queries():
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
        "cross_table": [
            "Active employees in Technology division with primary assignments",
            "Manager hierarchy with direct report counts",
        ],
    }


if __name__ == "__main__":
    port = int(os.getenv("SERVICE_PORT", 8002))
    uvicorn.run(app, host="0.0.0.0", port=port)
