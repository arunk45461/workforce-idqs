"""
HR Metadata Service
Parses Workforce and Assignment CSN files into a searchable catalog
with HR business glossary mappings.
"""

import json
import logging
import os
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="HR Metadata Service", version="1.0.0")

# ---------------------------------------------------------------------------
# HR Business Glossary: natural-language term → technical field / rule
# ---------------------------------------------------------------------------
HR_BUSINESS_GLOSSARY = {
    # Workforce terms
    "headcount": {"table": "workforce", "expression": "count(personIdExternal)", "description": "Total number of unique employees"},
    "active employees": {"table": "workforce", "filter": "status = 'A'", "description": "Employees with active status"},
    "tenure": {"table": "workforce", "expression": "datediff(current_date(), startDate) / 365.25", "description": "Years since hire date"},
    "hire date": {"table": "workforce", "column": "startDate", "description": "Employee start date"},
    "manager": {"table": "workforce", "column": "managerId", "description": "Direct manager identifier"},
    "division": {"table": "workforce", "column": "division", "description": "Organizational division"},
    "department": {"table": "workforce", "column": "department", "description": "Organizational department"},
    "location": {"table": "workforce", "column": "location", "description": "Work location"},
    "employment status": {"table": "workforce", "column": "status", "description": "A=Active, I=Inactive, T=Terminated"},

    # Assignment terms
    "primary assignment": {"table": "assignment", "filter": "isPrimary = true", "description": "Each employee's main assignment"},
    "active assignment": {"table": "assignment", "filter": "assignmentStatus = 'A'", "description": "Currently active job assignment"},
    "full-time": {"table": "assignment", "filter": "assignmentType = 'FULL-TIME'", "description": "Full-time employment type"},
    "part-time": {"table": "assignment", "filter": "assignmentType = 'PART-TIME'", "description": "Part-time employment type"},
    "standard hours": {"table": "assignment", "column": "standardHours", "description": "Weekly standard hours for assignment"},
    "pay grade": {"table": "assignment", "column": "payGrade", "description": "Compensation grade level"},
    "job code": {"table": "assignment", "column": "jobCode", "description": "Job classification code"},
    "flsa status": {"table": "assignment", "column": "flsaStatus", "description": "FLSA exempt/non-exempt classification"},
}

# Organizational hierarchy levels (ordered from broad to specific)
ORG_HIERARCHY = ["division", "department", "location"]

# ---------------------------------------------------------------------------
# In-memory catalog (populated at startup)
# ---------------------------------------------------------------------------
catalog: dict[str, Any] = {}


def parse_csn_file(path: str, table_name: str) -> dict:
    """Parse a CSN (Core Schema Notation) JSON file into catalog format."""
    with open(path) as f:
        csn = json.load(f)

    columns = {}
    # CSN definitions live under top-level "definitions" key
    definitions = csn.get("definitions", {})
    for entity_name, entity_def in definitions.items():
        if entity_def.get("kind") != "entity":
            continue
        elements = entity_def.get("elements", {})
        for col_name, col_def in elements.items():
            col_type = col_def.get("type", "cds.String")
            columns[col_name] = {
                "type": col_type,
                "label": col_def.get("@label", col_name),
                "description": col_def.get("@description", ""),
                "is_key": col_def.get("key", False),
            }

    # Collect business terms applicable to this table
    applicable_terms = {
        term: info
        for term, info in HR_BUSINESS_GLOSSARY.items()
        if info.get("table") == table_name
    }

    return {
        "table_name": table_name,
        "columns": columns,
        "business_terms": applicable_terms,
        "organizational_hierarchy": ORG_HIERARCHY if table_name == "workforce" else [],
        "relationships": (
            {"workforce": "personIdExternal"} if table_name == "assignment" else {}
        ),
    }


@app.on_event("startup")
def load_catalog():
    """Load and parse CSN metadata files at service startup."""
    global catalog

    workforce_path = os.getenv("WORKFORCE_METADATA_PATH", "/app/metadata/workforce.json")
    assignment_path = os.getenv("ASSIGNMENT_METADATA_PATH", "/app/metadata/assignment.json")

    try:
        catalog["workforce"] = parse_csn_file(workforce_path, "workforce")
        logger.info("Loaded workforce metadata: %d columns", len(catalog["workforce"]["columns"]))
    except Exception as e:
        logger.error("Failed to load workforce metadata: %s", e)
        # Fall back to a minimal stub so the service still starts
        catalog["workforce"] = _minimal_workforce_stub()

    try:
        catalog["assignment"] = parse_csn_file(assignment_path, "assignment")
        logger.info("Loaded assignment metadata: %d columns", len(catalog["assignment"]["columns"]))
    except Exception as e:
        logger.error("Failed to load assignment metadata: %s", e)
        catalog["assignment"] = _minimal_assignment_stub()

    logger.info("HR Metadata catalog ready.")


def _minimal_workforce_stub() -> dict:
    columns = {
        "personIdExternal": {"type": "cds.String", "label": "Employee ID", "is_key": True},
        "startDate": {"type": "cds.Date", "label": "Hire Date"},
        "status": {"type": "cds.String", "label": "Employment Status"},
        "division": {"type": "cds.String", "label": "Division"},
        "department": {"type": "cds.String", "label": "Department"},
        "location": {"type": "cds.String", "label": "Location"},
        "managerId": {"type": "cds.String", "label": "Manager ID"},
    }
    return {
        "table_name": "workforce",
        "columns": columns,
        "business_terms": {k: v for k, v in HR_BUSINESS_GLOSSARY.items() if v.get("table") == "workforce"},
        "organizational_hierarchy": ORG_HIERARCHY,
        "relationships": {},
    }


def _minimal_assignment_stub() -> dict:
    columns = {
        "assignmentIdExternal": {"type": "cds.String", "label": "Assignment ID", "is_key": True},
        "personIdExternal": {"type": "cds.String", "label": "Employee ID"},
        "assignmentStatus": {"type": "cds.String", "label": "Assignment Status"},
        "isPrimary": {"type": "cds.Boolean", "label": "Is Primary"},
        "assignmentType": {"type": "cds.String", "label": "Assignment Type"},
        "standardHours": {"type": "cds.Decimal", "label": "Standard Hours"},
        "jobCode": {"type": "cds.String", "label": "Job Code"},
        "payGrade": {"type": "cds.String", "label": "Pay Grade"},
        "flsaStatus": {"type": "cds.String", "label": "FLSA Status"},
    }
    return {
        "table_name": "assignment",
        "columns": columns,
        "business_terms": {k: v for k, v in HR_BUSINESS_GLOSSARY.items() if v.get("table") == "assignment"},
        "organizational_hierarchy": [],
        "relationships": {"workforce": "personIdExternal"},
    }


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "tables_loaded": list(catalog.keys())}


@app.get("/catalog")
def get_full_catalog():
    """Return the full HR metadata catalog."""
    return catalog


@app.get("/catalog/{table_name}")
def get_table_catalog(table_name: str):
    """Return metadata for a specific HR table."""
    if table_name not in catalog:
        raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found in catalog")
    return catalog[table_name]


@app.get("/catalog/{table_name}/columns")
def get_columns(table_name: str):
    if table_name not in catalog:
        raise HTTPException(status_code=404, detail=f"Table '{table_name}' not found")
    return catalog[table_name]["columns"]


@app.get("/glossary")
def get_full_glossary():
    """Return the complete HR business glossary."""
    return HR_BUSINESS_GLOSSARY


@app.get("/glossary/search")
def search_glossary(term: str):
    """Search business glossary for a given natural-language term."""
    term_lower = term.lower()
    matches = {k: v for k, v in HR_BUSINESS_GLOSSARY.items() if term_lower in k.lower()}
    if not matches:
        raise HTTPException(status_code=404, detail=f"No glossary terms matching '{term}'")
    return matches


@app.get("/hierarchy")
def get_org_hierarchy():
    """Return the organizational hierarchy levels."""
    return {"hierarchy": ORG_HIERARCHY}


@app.get("/relationships")
def get_relationships():
    """Return table relationship definitions."""
    return {
        "workforce_to_assignment": {
            "join_key": "personIdExternal",
            "type": "one-to-many",
            "description": "One employee can have multiple assignments; use isPrimary to select primary",
        }
    }


class TermResolutionRequest(BaseModel):
    terms: list[str]


@app.post("/resolve-terms")
def resolve_terms(req: TermResolutionRequest):
    """
    Resolve a list of natural-language HR terms to their technical mappings.
    Used by the NLP processor to ground extracted entities.
    """
    resolved = {}
    unresolved = []
    for term in req.terms:
        term_lower = term.lower()
        match = HR_BUSINESS_GLOSSARY.get(term_lower)
        if match:
            resolved[term] = match
        else:
            # Fuzzy: check if any glossary key contains the term
            fuzzy = {k: v for k, v in HR_BUSINESS_GLOSSARY.items() if term_lower in k}
            if fuzzy:
                resolved[term] = list(fuzzy.values())[0]
            else:
                unresolved.append(term)
    return {"resolved": resolved, "unresolved": unresolved}


if __name__ == "__main__":
    port = int(os.getenv("SERVICE_PORT", 8001))
    uvicorn.run(app, host="0.0.0.0", port=port)
