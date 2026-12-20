"""APEX AI Analyst - natural-language questions answered from the warehouse.

Ported from APEX Finance's sqlAgent: a question is first matched to a known intent with a
pre-written, safe SQL query over the analytics views (works with no API key). Anything else
goes to Groq (OpenAI-compatible API) to draft a read-only SELECT, which is validated against
an allow-list before it runs. Groq also writes the narrative when GROQ_API_KEY is set.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

import pandas as pd
import sqlalchemy as sa

from apex_ml.warehouse import get_engine, schema_for

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_ROWS = 200

ALLOWED_RELATIONS = {
    "dim_client", "dim_month", "dim_repayment_status", "dim_limit_band", "fact_statement", "fact_credit_account",
    "dim_ml_model", "dim_pipeline_run", "fact_model_evaluation", "fact_risk_score", "fact_feature_importance",
    "v_statements", "v_monthly_portfolio", "v_default_by_segment", "v_risk_tiers", "v_model_leaderboard",
}
FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|grant|revoke|truncate|copy|execute|call|do|"
                       r"vacuum|attach|pragma|set|lock|comment|pg_\w+|information_schema|sqlite_\w+)\b", re.I)

SCHEMA_DOC = """Star schema (credit-card clients in Taiwan, statements Apr-Sep 2005; amounts in NT$):
dim_client(client_id, sex, education, marriage, age, age_band)
dim_month(month_id 1=Sep 2005..6=Apr 2005, full_date, month_label, month, year)
dim_repayment_status(status_id -2..9, status_label, is_delinquent)
dim_limit_band(limit_band_id, band_label, min_limit, max_limit)
fact_statement(client_id, month_id, status_id, limit_band_id, bill_amount, paid_amount, utilization)
fact_credit_account(client_id, limit_band_id, credit_limit, defaulted_next_month, in_test_set)
dim_ml_model(model_key, label, family, is_baseline)
dim_pipeline_run(run_key, executed_at, data_source, n_train, n_test, threshold, winner_model_key)
fact_model_evaluation(run_key, model_key, cv_roc_auc, test_roc_auc, test_pr_auc, test_f1, test_precision, test_recall, is_winner)
fact_risk_score(run_key, client_id, limit_band_id, probability, predicted_default, actual_default, risk_tier, outcome TP/TN/FP/FN)
fact_feature_importance(run_key, method 'shap'|'permutation', feature, model_key, importance, rank)
Views: v_statements, v_monthly_portfolio(full_date, month_label, avg_bill, avg_paid, avg_utilization, delinquency_rate),
v_default_by_segment(dimension, segment, clients, default_rate), v_risk_tiers(run_key, risk_tier, clients, avg_probability,
observed_default_rate), v_model_leaderboard(run_key, executed_at, model, family, cv_roc_auc, test_roc_auc, test_pr_auc, test_f1,
test_recall, test_precision, is_winner). The latest run is the max executed_at in dim_pipeline_run."""

LATEST = "(SELECT run_key FROM dim_pipeline_run ORDER BY executed_at DESC LIMIT 1)"
INTENTS = [
    ("greeting", r"^(hi|hello|hey|yo|good (morning|evening|afternoon))\b", None),
    ("capabilities", r"what can you do|help|capabilit", None),
    ("default_by_education", r"(default|risk).*(education|degree|school)|(education|school).*(default|risk)",
     "SELECT segment AS education, clients, default_rate FROM v_default_by_segment WHERE dimension = 'education' ORDER BY default_rate DESC"),
    ("default_by_age", r"(default|risk).*\bage\b|\bage\b.*(default|risk)|young|older",
     "SELECT segment AS age_band, clients, default_rate FROM v_default_by_segment WHERE dimension = 'age_band' ORDER BY segment"),
    ("default_by_marriage", r"marri|single",
     "SELECT segment AS marriage, clients, default_rate FROM v_default_by_segment WHERE dimension = 'marriage' ORDER BY default_rate DESC"),
    ("default_by_limit", r"limit|credit line",
     "SELECT segment AS limit_band, clients, default_rate FROM v_default_by_segment WHERE dimension = 'limit_band' ORDER BY default_rate DESC"),
    ("default_by_status", r"\blate\b|delay|repayment status|delinquen|overdue|months? behind",
     "SELECT segment AS september_status, clients, default_rate FROM v_default_by_segment WHERE dimension = 'sep_status' ORDER BY default_rate DESC"),
    ("monthly", r"month|trend|utili[sz]ation|bill|payment|portfolio",
     "SELECT month_label, avg_bill, avg_paid, avg_utilization, delinquency_rate FROM v_monthly_portfolio ORDER BY full_date"),
    ("leaderboard", r"model|auc|leaderboard|accura|xgboost|forest|lightgbm|logistic|best|winner",
     f"SELECT model, family, cv_roc_auc, test_roc_auc, test_pr_auc, test_f1, test_recall, is_winner FROM v_model_leaderboard WHERE run_key = {LATEST} ORDER BY test_roc_auc DESC"),
    ("tiers", r"tier|high risk|segment.*risk|risk band",
     f"SELECT risk_tier, clients, avg_probability, observed_default_rate FROM v_risk_tiers WHERE run_key = {LATEST} ORDER BY avg_probability"),
    ("features", r"feature|shap|driv|why|important|explain|influenc",
     f"SELECT feature, importance, rank FROM fact_feature_importance WHERE method = 'shap' AND run_key = {LATEST} ORDER BY rank LIMIT 10"),
    ("missed", r"miss|false negative|fn\b|wrong|error",
     f"SELECT outcome, COUNT(*) AS clients, AVG(probability) AS avg_probability FROM fact_risk_score WHERE run_key = {LATEST} GROUP BY outcome ORDER BY outcome"),
    ("riskiest", r"riskiest|top.*risk|most likely|highest probability",
     f"SELECT r.client_id, r.probability, r.risk_tier, c.age, c.education, a.credit_limit, r.actual_default "
     f"FROM fact_risk_score r JOIN dim_client c ON c.client_id = r.client_id JOIN fact_credit_account a ON a.client_id = r.client_id "
     f"WHERE r.run_key = {LATEST} ORDER BY r.probability DESC LIMIT 10"),
    ("overview", r"how many|count|total|overall|default rate|summary|overview",
     "SELECT COUNT(*) AS clients, AVG(CASE WHEN defaulted_next_month THEN 1.0 ELSE 0.0 END) AS default_rate, "
     "AVG(credit_limit) AS avg_credit_limit FROM fact_credit_account"),
]

CAPABILITIES = ("I answer questions from the APEX credit-risk warehouse, for example:\n"
                "- Which education level defaults the most?\n- How did utilisation and delinquency trend by month?\n"
                "- Which model won the latest run, and by how much?\n- Who are the riskiest clients?\n"
                "- What drives the model's predictions?")


def _groq(messages: list[dict], max_tokens: int = 500) -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GROQ_API_KEY not set")
    body = json.dumps({"model": GROQ_MODEL, "messages": messages, "temperature": 0.1, "max_tokens": max_tokens}).encode()
    request = urllib.request.Request(GROQ_URL, data=body, method="POST",
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())["choices"][0]["message"]["content"].strip()


def validate_sql(sql: str) -> str:
    """Allow one read-only SELECT over the warehouse relations; add a LIMIT."""
    sql = re.sub(r"^```(?:sql)?|```$", "", sql.strip(), flags=re.I | re.M).strip().rstrip(";").strip()
    if ";" in sql:
        raise ValueError("Only one statement is allowed.")
    if not re.match(r"^(select|with)\b", sql, re.I):
        raise ValueError("Only SELECT queries are allowed.")
    if FORBIDDEN.search(sql):
        raise ValueError("The query uses a keyword that is not allowed.")
    relations = {m.lower() for m in re.findall(r"\b(?:from|join)\s+([a-z_][a-z0-9_\.]*)", sql, re.I)}
    ctes = {m.lower() for m in re.findall(r"\b([a-z_][a-z0-9_]*)\s+as\s*\(", sql, re.I)}
    unknown = {r.split(".")[-1] for r in relations} - ALLOWED_RELATIONS - ctes
    if unknown:
        raise ValueError(f"Unknown table(s): {', '.join(sorted(unknown))}")
    if not re.search(r"\blimit\s+\d+\s*$", sql, re.I):
        sql = f"{sql}\nLIMIT {MAX_ROWS}"
    return sql


def run_sql(sql: str) -> pd.DataFrame:
    engine = get_engine()
    schema = schema_for(engine)
    with engine.connect() as conn:
        if engine.dialect.name == "postgresql":
            conn.execute(sa.text("SET TRANSACTION READ ONLY"))
            conn.execute(sa.text(f'SET LOCAL search_path TO "{schema}"'))
            conn.execute(sa.text("SET LOCAL statement_timeout = 8000"))
        frame = pd.read_sql(sa.text(sql), conn)
        conn.rollback()
    return frame.head(MAX_ROWS)


def _template_narrative(intent: str, frame: pd.DataFrame) -> str:
    if frame.empty:
        return "The warehouse returned no rows for that question. Run the pipeline first if the ML tables are empty."
    first = frame.iloc[0]
    if "default_rate" in frame.columns and len(frame.columns) <= 3:
        label = frame.columns[0]
        if intent == "overview":
            return (f"{int(first['clients']):,} clients, {first['default_rate']:.1%} defaulted the next month; "
                    f"average credit limit NT${first['avg_credit_limit']:,.0f}.")
        top, low = frame.sort_values("default_rate").iloc[-1], frame.sort_values("default_rate").iloc[0]
        return (f"Highest default rate: {top[label]} at {top['default_rate']:.1%} ({int(top['clients']):,} clients). "
                f"Lowest: {low[label]} at {low['default_rate']:.1%}.")
    if intent == "leaderboard":
        win = frame[frame["is_winner"].astype(bool)].iloc[0] if frame["is_winner"].astype(bool).any() else first
        return (f"{win['model']} won the latest run with test ROC-AUC {win['test_roc_auc']:.3f} "
                f"(CV {win['cv_roc_auc']:.3f}), F1 {win['test_f1']:.3f} and recall {win['test_recall']:.1%}.")
    if intent == "monthly":
        last, firstm = frame.iloc[-1], frame.iloc[0]
        return (f"From {firstm['month_label']} to {last['month_label']} average utilisation moved "
                f"{firstm['avg_utilization']:.1%} -> {last['avg_utilization']:.1%} and the delinquency rate "
                f"{firstm['delinquency_rate']:.1%} -> {last['delinquency_rate']:.1%}.")
    if intent == "features":
        return "Top drivers of the winning model: " + ", ".join(frame["feature"].head(5)) + "."
    if intent == "tiers":
        return "; ".join(f"{r.risk_tier}: {int(r.clients):,} clients, {r.observed_default_rate:.1%} defaulted"
                         for r in frame.itertuples()) + "."
    return f"Returned {len(frame)} row(s)."


def ask(question: str) -> dict:
    q = question.lower().strip()
    intent, sql = "unknown", None
    for name, pattern, template in INTENTS:
        if re.search(pattern, q):
            intent, sql = name, template
            break
    if intent == "greeting":
        return {"answer": "Hi! I'm APEX AI. " + CAPABILITIES, "sql": "", "rows": [], "rowCount": 0, "source": "built-in"}
    if intent == "capabilities":
        return {"answer": CAPABILITIES, "sql": "", "rows": [], "rowCount": 0, "source": "built-in"}

    source = "built-in"
    if sql is None:
        try:
            sql = _groq([
                {"role": "system", "content": "You write one read-only SQL SELECT for this warehouse. Use only these "
                 "tables and views, unqualified names, no comments, no semicolon. Return SQL only.\n" + SCHEMA_DOC},
                {"role": "user", "content": question},
            ], max_tokens=400)
            source = f"Groq · {GROQ_MODEL}"
        except RuntimeError:
            return {"answer": "I can answer that once GROQ_API_KEY is set. Without a key I handle questions about "
                    "default rates by segment, monthly trends, models, risk tiers and drivers.\n" + CAPABILITIES,
                    "sql": "", "rows": [], "rowCount": 0, "source": "built-in"}
    sql = validate_sql(sql)
    frame = run_sql(sql)
    rows = json.loads(frame.round(4).to_json(orient="records", date_format="iso"))
    narrative = _template_narrative(intent, frame)
    if os.getenv("GROQ_API_KEY"):
        try:
            narrative = _groq([
                {"role": "system", "content": "You are APEX AI, a concise credit-risk analyst. Answer in 2-4 short "
                 "sentences using only the rows given; quote numbers as percentages where they are rates."},
                {"role": "user", "content": f"Question: {question}\nRows (JSON): {json.dumps(rows[:40])}"},
            ], max_tokens=300)
        except Exception:
            pass
    return {"answer": narrative, "sql": sql, "rows": rows[:50], "rowCount": len(rows), "source": source, "intent": intent}
