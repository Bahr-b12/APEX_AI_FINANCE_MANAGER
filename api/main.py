"""APEX ML API - serves the winning credit-risk model, SHAP explanations, warehouse analytics,
the AI Analyst and Airflow control to the APEX dashboard.

    GET  /api/health              liveness + whether a model artifact exists
    GET  /api/dashboard           JSON written by the publish_dashboard task
    GET  /api/warehouse           live star-schema analytics (Supabase / Postgres / SQLite)
    POST /api/predict             default probability for one client profile + local SHAP
    POST /api/ai-query            AI Analyst: question -> safe SQL -> rows + narrative
    POST /api/ai-sql-exec         re-run a (validated, read-only) SQL statement
    GET  /api/pipeline/status     latest DAG run and every task's state (Airflow REST API)
    POST /api/pipeline/run        trigger a DAG run
    GET  /api/plots/<file>.png    report figures
"""
from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from functools import lru_cache

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from apex_ml import config
from apex_ml.evaluate import risk_tier
from apex_ml.explain import shap_values_for, split_pipeline, to_probability
from apex_ml.features import pretty_feature

from . import analyst

app = FastAPI(title="APEX ML API", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
config.PLOT_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/api/plots", StaticFiles(directory=config.PLOT_DIR), name="plots")

AIRFLOW_URL = os.getenv("AIRFLOW_API_URL", "http://localhost:8080/api/v1").rstrip("/")
AIRFLOW_AUTH = base64.b64encode(
    f"{os.getenv('AIRFLOW_API_USER', 'airflow')}:{os.getenv('AIRFLOW_API_PASSWORD', 'airflow')}".encode()).decode()
BEST_MODEL = config.MODEL_DIR / "best_model.joblib"
SELECTION = config.REPORT_DIR / "model_selection.json"
DASHBOARD = config.ARTIFACT_DIR / "dashboard.json"


class Client(BaseModel):
    credit_limit: float = Field(120_000, gt=0, le=2_000_000)
    sex: int = Field(2, ge=1, le=2)
    education: int = Field(2, ge=1, le=4)
    marriage: int = Field(2, ge=1, le=3)
    age: int = Field(32, ge=18, le=100)
    pay_status: list[int] = Field(default=[0, 0, 0, 0, 0, 0], min_length=6, max_length=6,
                                  description="Sep..Apr: -2 no use, -1 paid in full, 0 revolving, k = k months late")
    bill_amt: list[float] = Field(default=[40_000, 38_000, 36_000, 34_000, 32_000, 30_000], min_length=6, max_length=6)
    pay_amt: list[float] = Field(default=[2_000, 2_000, 2_000, 2_000, 2_000, 2_000], min_length=6, max_length=6)


class Question(BaseModel):
    question: str = Field(..., min_length=1, max_length=400)


class Sql(BaseModel):
    sql: str = Field(..., min_length=1, max_length=4000)


@lru_cache(maxsize=2)
def _load_model(mtime: float):
    import joblib
    pipeline = joblib.load(BEST_MODEL)
    background_path = config.MODEL_DIR / "shap_background.csv"
    background = pd.read_csv(background_path) if background_path.exists() else None
    threshold = json.loads(SELECTION.read_text())["threshold"] if SELECTION.exists() else 0.5
    return pipeline, background, threshold


def model():
    if not BEST_MODEL.exists():
        raise HTTPException(503, "No trained model yet - run the Airflow DAG first.")
    return _load_model(BEST_MODEL.stat().st_mtime)


@app.get("/api/health")
def health():
    return {"status": "ok", "model_ready": BEST_MODEL.exists(), "dashboard_ready": DASHBOARD.exists(),
            "ai_llm": bool(os.getenv("GROQ_API_KEY"))}


@app.get("/api/dashboard")
def dashboard():
    if not DASHBOARD.exists():
        raise HTTPException(503, "No results yet - run the Airflow DAG first.")
    return json.loads(DASHBOARD.read_text(encoding="utf-8"))


@app.get("/api/warehouse")
def warehouse():
    from apex_ml.warehouse import analytics
    try:
        return analytics()
    except Exception as exc:
        raise HTTPException(503, f"Warehouse unavailable: {exc}") from exc


@app.post("/api/predict")
def predict(client: Client):
    pipeline, background, threshold = model()
    row = pd.DataFrame([{
        "credit_limit": client.credit_limit, "sex": client.sex, "education": client.education,
        "marriage": client.marriage, "age": client.age,
        **{f"pay_status_{m}": client.pay_status[m - 1] for m in range(1, 7)},
        **{f"bill_amt_{m}": client.bill_amt[m - 1] for m in range(1, 7)},
        **{f"pay_amt_{m}": client.pay_amt[m - 1] for m in range(1, 7)},
    }])[config.MODEL_INPUT_COLUMNS]
    probability = float(pipeline.predict_proba(row)[0, 1])
    pre, estimator = split_pipeline(pipeline)
    matrix = pre.transform(row)
    values, base, unit = shap_values_for(estimator, matrix, background)
    values = values[0]
    order = np.argsort(-np.abs(values))
    return {
        "probability": probability,
        "predicted_default": probability >= threshold,
        "threshold": threshold,
        "risk_tier": risk_tier(probability),
        "unit": unit,
        "base_value": base,
        "base_probability": to_probability(base) if unit == "log-odds" else base,
        "contributions": [{"feature": pretty_feature(matrix.columns[i]), "shap": float(values[i])} for i in order[:10]],
        "other_features": float(values[order[10:]].sum()),
    }


@app.post("/api/ai-query")
def ai_query(body: Question):
    try:
        return analyst.ask(body.question)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, f"AI Analyst failed: {exc}") from exc


@app.post("/api/ai-sql-exec")
def ai_sql_exec(body: Sql):
    try:
        sql = analyst.validate_sql(body.sql)
        frame = analyst.run_sql(sql)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, f"Query failed: {exc}") from exc
    return {"sql": sql, "rowCount": len(frame), "rows": json.loads(frame.round(4).to_json(orient="records", date_format="iso"))}


def _airflow(path: str, method: str = "GET", body: dict | None = None):
    request = urllib.request.Request(
        f"{AIRFLOW_URL}{path}", method=method, data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Basic {AIRFLOW_AUTH}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=4) as response:
            return json.loads(response.read() or b"{}")
    except urllib.error.HTTPError as exc:
        raise HTTPException(exc.code, f"Airflow: {exc.read().decode(errors='ignore')[:300]}") from exc
    except Exception as exc:
        raise HTTPException(503, f"Airflow unreachable at {AIRFLOW_URL}: {exc}") from exc


@app.get("/api/pipeline/status")
def pipeline_status():
    runs = _airflow(f"/dags/{config.DAG_ID}/dagRuns?order_by=-execution_date&limit=5").get("dag_runs", [])
    if not runs:
        return {"connected": True, "run": None, "tasks": [], "recent_runs": []}
    latest = runs[0]
    tasks = _airflow(f"/dags/{config.DAG_ID}/dagRuns/{latest['dag_run_id']}/taskInstances?limit=100")
    return {
        "connected": True,
        "run": {k: latest.get(k) for k in ("dag_run_id", "state", "start_date", "end_date", "run_type")},
        "tasks": [{"task_id": t["task_id"], "map_index": t.get("map_index", -1), "state": t.get("state"),
                   "duration": t.get("duration"), "try_number": t.get("try_number")}
                  for t in tasks.get("task_instances", [])],
        "recent_runs": [{k: r.get(k) for k in ("dag_run_id", "state", "start_date", "end_date")} for r in runs],
    }


@app.post("/api/pipeline/run")
def pipeline_run():
    _airflow(f"/dags/{config.DAG_ID}", method="PATCH", body={"is_paused": False})
    run = _airflow(f"/dags/{config.DAG_ID}/dagRuns", method="POST", body={"conf": {"triggered_from": "apex-dashboard"}})
    return {"dag_run_id": run.get("dag_run_id"), "state": run.get("state")}
