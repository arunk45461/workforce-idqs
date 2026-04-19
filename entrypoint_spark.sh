#!/bin/bash
# Start NLP processor on port 8003 (internal) and query engine on port 8002

uvicorn workforce_nlp_processor:app --host 0.0.0.0 --port 8003 &
uvicorn hr_query_engine:app --host 0.0.0.0 --port 8002

wait
