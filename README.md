# Workforce IDQS — Intelligent Data Querying System

An end-to-end prototype that translates **natural language HR queries** into
PySpark operations against Workforce and Assignment parquet datasets, using
CSN metadata catalogs with a comprehensive business glossary.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│  User / Notebook                                                 │
└───────────────────────────┬──────────────────────────────────────┘
                            │ POST /query  { "query": "..." }
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│  hr-api-gateway  :8000                                           │
│  (FastAPI orchestrator)                                          │
└────────┬──────────────────────────────┬─────────────────────────┘
         │                              │
         ▼                              ▼
┌─────────────────────┐    ┌────────────────────────────────────┐
│ hr-metadata-service │    │  workforce-query-processor         │
│ :8001               │    │  :8002  (Spark engine)             │
│                     │    │  :8003  (NLP processor, internal)  │
│ • CSN parser        │    │                                    │
│ • Business glossary │    │ • OpenAI / rule-based NLP          │
│ • Org hierarchy     │    │ • PySpark DataFrame operations     │
│ • Term resolution   │    │ • Multi-table JOIN logic           │
└─────────────────────┘    └────────────────────────────────────┘
```

---

## Quick Start

### Prerequisites
- Docker ≥ 24 and Docker Compose ≥ 2
- (Optional) OpenAI API key for LLM-powered queries

### 1 — Configure environment

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY if you have one
```

### 2 — Start the stack

```bash
docker-compose up --build
```

All three services start with health checks. The API gateway becomes
available at **http://localhost:8000**.

### 3 — Run a query

```bash
curl -s -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Show headcount by division"}' | python -m json.tool
```

### 4 — Open the demo notebook

```bash
pip install jupyter httpx pandas
jupyter notebook demo_hr_analytics.ipynb
```

---

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/health` | Health status of all services |
| `POST` | `/query` | Main: NL query → results |
| `GET`  | `/examples` | Example HR queries by category |
| `GET`  | `/metadata/catalog` | Full HR metadata catalog |
| `GET`  | `/metadata/glossary` | HR business glossary |
| `GET`  | `/metadata/glossary/search?term=headcount` | Glossary search |
| `GET`  | `/data/preview/{table}` | Preview table rows |
| `GET`  | `/data/schema/{table}` | Spark schema + row count |

---

## Example Queries

### Basic Workforce
- `"How many active employees do we have?"`
- `"Show headcount by division"`
- `"List employees hired in the last 3 months"`

### Assignment Analysis
- `"Count of active assignments by employment type"`
- `"Average standard hours by department for full-time assignments"`

### Cross-Table Analytics
- `"Active employees in Technology division with primary assignments"`
- `"Manager hierarchy with direct report counts"`

### Tenure & Org
- `"Average tenure by department for full-time employees"`
- `"Show workforce distribution by organizational structure"`

---

## Project Structure

```
workforce-idqs/
├── docker-compose.yml
├── Dockerfile.metadata          # HR Metadata Service
├── Dockerfile.spark             # NLP + Query Engine (PySpark)
├── Dockerfile.api               # API Gateway
├── entrypoint_spark.sh
├── requirements.txt
├── src/
│   ├── hr_metadata_service.py   # CSN parser + business glossary (FastAPI)
│   ├── workforce_nlp_processor.py  # HR NLP: LLM + rule-based fallback
│   ├── hr_query_engine.py       # PySpark multi-table query executor
│   └── workforce_api.py         # API gateway / orchestrator
├── data/
│   ├── workforce_data.parquet/  # 400 employee records
│   ├── assignment_data.parquet/ # 600 assignment records
│   ├── workforce_csn.json       # Workforce schema definition
│   └── assignment_csn.json      # Assignment schema definition
├── demo_hr_analytics.ipynb      # Interactive demo notebook
└── README.md
```

---

## HR Business Rules Implemented

| Rule | Implementation |
|------|---------------|
| Active employees | `status = 'A'` in workforce |
| Active assignments | `assignmentStatus = 'A'` in assignment |
| Primary assignment | `isPrimary = true` per employee |
| Headcount | `countDistinct(personIdExternal)` |
| Tenure | `datediff(current_date(), startDate) / 365.25` |
| Full-time | `assignmentType = 'FULL-TIME'` |
| Employee–Assignment join | `personIdExternal` (FK) |

---

## Technical Decisions

**Why three services?**  
Separating metadata, NLP, and execution allows independent scaling and makes
the system easier to test in isolation. The gateway keeps the client API stable
regardless of internal changes.

**LLM + rule-based fallback**  
The NLP processor tries a set of keyword-matched canned plans first (zero
latency, no API cost). If none match and `OPENAI_API_KEY` is set it calls
`gpt-4o-mini` with a SuccessFactors-aware system prompt. This makes the demo
runnable without an API key.

**PySpark over plain pandas**  
The exercise requires PySpark. The engine uses lazy evaluation and caches
DataFrames across requests so each query benefits from the same in-memory
state. Spark shuffle partitions are kept at 8 to avoid over-partitioning on
the small sample datasets.

**CSN parsing**  
The metadata service parses the `definitions` section of the CSN JSON files,
extracting entity elements and their types. A hardcoded glossary bridges
SuccessFactors terminology (e.g. "headcount", "isPrimary") to technical
expressions. This avoids the complexity of a full CAP/CDS runtime.

---

## Scaling Considerations

- Replace the in-process Spark session with a remote Spark cluster
  (set `SPARK_MASTER_URL`).
- Add Redis caching for NLP results on repeated queries.
- Move the metadata catalog to a real graph DB (e.g. Neo4j) for richer
  org hierarchy traversal.
- Add authentication (OAuth2) to the API gateway for PII protection.

---

## Environment Variables

| Variable | Service | Default | Description |
|----------|---------|---------|-------------|
| `OPENAI_API_KEY` | hr-api-gateway | *(empty)* | Enables LLM-powered NLP via gpt-4o-mini. If unset, all queries fall back to rule-based matching. |
| `SERVICE_PORT` | all | `8000` / `8001` / `8002` | Uvicorn listen port — set per-container in docker-compose.yml. |
| `METADATA_SERVICE_URL` | hr-api-gateway, workforce-query-processor | `http://hr-metadata-service:8001` | Internal URL for the HR metadata catalog. Used by the gateway for proxied catalog/glossary calls and by the NLP processor for column hint fetching. |
| `NLP_PROCESSOR_URL` | hr-api-gateway | `http://workforce-query-processor:8003` | Internal URL for the NLP processor endpoint. Routes POST /process calls from the gateway. |
| `QUERY_ENGINE_URL` | hr-api-gateway | `http://workforce-query-processor:8002` | Internal URL for the Spark query engine endpoint. Routes POST /execute calls from the gateway. |
| `WORKFORCE_DATA_PATH` | workforce-query-processor | `/app/data/workforce_data.parquet` | Path to the workforce parquet directory inside the container. Mapped from `./data/workforce_data.parquet` via volume mount. |
| `ASSIGNMENT_DATA_PATH` | workforce-query-processor | `/app/data/assignment_data.parquet` | Path to the assignment parquet directory inside the container. Mapped from `./data/assignment_data.parquet` via volume mount. |
| `WORKFORCE_METADATA_PATH` | hr-metadata-service | `/app/metadata/workforce.json` | Path to the workforce CSN file inside the container. Mapped from `./data/workforce_csn.json` via volume mount. |
| `ASSIGNMENT_METADATA_PATH` | hr-metadata-service | `/app/metadata/assignment.json` | Path to the assignment CSN file inside the container. Mapped from `./data/assignment_csn.json` via volume mount. |
