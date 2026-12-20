"""Stage 7 - star-schema warehouse on Supabase Postgres (local Postgres or SQLite as fallbacks).

Modelled after the APEX Finance warehouse (dim_date / dim_category / dim_account ->
fact_transactions), extended with the ML results of every pipeline run:

    Statement star   fact_statement        -> dim_client, dim_month, dim_repayment_status, dim_limit_band
    Account star     fact_credit_account   -> dim_client, dim_limit_band
    ML-results star  fact_model_evaluation -> dim_pipeline_run, dim_ml_model
                     fact_risk_score       -> dim_pipeline_run, dim_client, dim_limit_band
                     fact_feature_importance -> dim_pipeline_run, dim_ml_model

Analytics views (v_statements, v_monthly_portfolio, v_default_by_segment, v_risk_tiers,
v_model_leaderboard) mirror APEX's v_transactions / v_analytics_* views and are what the
AI Analyst queries.

Point WAREHOUSE_URL at the Supabase connection string to load into Supabase. Loads are
idempotent: dimensions are rewritten from the same deterministic keys, and a run's ML facts
are deleted before they are re-inserted, so Airflow retries are safe.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import sqlalchemy as sa

from . import config
from .evaluate import TIERS
from .features import EDUCATION, MARRIAGE, SEX
from .utils import jsonable, load_json, log

MONTH_INFO = {1: ("2005-09-01", "Sep 2005"), 2: ("2005-08-01", "Aug 2005"), 3: ("2005-07-01", "Jul 2005"),
              4: ("2005-06-01", "Jun 2005"), 5: ("2005-05-01", "May 2005"), 6: ("2005-04-01", "Apr 2005")}
STATUS_LABELS = {-2: "No consumption", -1: "Paid in full", 0: "Revolving credit", 1: "1 month late",
                 2: "2 months late", 3: "3 months late", 4: "4 months late", 5: "5 months late",
                 6: "6 months late", 7: "7 months late", 8: "8 months late", 9: "9+ months late"}
LIMIT_BANDS = [(1, "Up to 50k", 0, 50_000), (2, "50k-100k", 50_000, 100_000), (3, "100k-200k", 100_000, 200_000),
               (4, "200k-400k", 200_000, 400_000), (5, "Over 400k", 400_000, 10_000_000)]
AGE_BANDS = [(0, 25, "25 or younger"), (25, 35, "26-35"), (35, 45, "36-45"), (45, 55, "46-55"), (55, 200, "56+")]


def warehouse_url() -> str:
    url = os.getenv("WAREHOUSE_URL", "").strip()
    if not url:
        return f"sqlite:///{(config.ARTIFACT_DIR / 'warehouse.db').as_posix()}"
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            url = "postgresql+psycopg2://" + url[len(prefix):]
    return url


def backend_name(url: str | None = None) -> str:
    url = url or warehouse_url()
    if url.startswith("sqlite"):
        return "SQLite (local file)"
    return "Supabase Postgres" if "supabase" in url else "Postgres"


def get_engine() -> sa.engine.Engine:
    url = warehouse_url()
    args = {"sslmode": "require"} if "supabase" in url and "sslmode" not in url else {}
    return sa.create_engine(url, connect_args=args, pool_pre_ping=True, future=True)


def schema_for(engine) -> str | None:
    return None if engine.dialect.name == "sqlite" else os.getenv("WAREHOUSE_SCHEMA", "apex_dw")


def build_metadata(schema: str | None) -> sa.MetaData:
    md = sa.MetaData(schema=schema)
    p = f"{schema}." if schema else ""

    def fk(table, column, **kw):
        return sa.ForeignKey(f"{p}{table}.{column}", **kw)

    C = sa.Column
    sa.Table("dim_client", md,
             C("client_id", sa.BigInteger, primary_key=True, autoincrement=False),
             C("sex", sa.Text), C("education", sa.Text), C("marriage", sa.Text),
             C("age", sa.Integer, nullable=False), C("age_band", sa.Text, nullable=False),
             comment="Card holder demographics (UCI client id)")
    sa.Table("dim_month", md,
             C("month_id", sa.Integer, primary_key=True, autoincrement=False),
             C("full_date", sa.Date, nullable=False), C("month_label", sa.Text, nullable=False),
             C("month", sa.Integer, nullable=False), C("year", sa.Integer, nullable=False),
             C("months_before_target", sa.Integer, nullable=False),
             comment="Statement month (1 = Sep 2005 ... 6 = Apr 2005), the dim_date of this warehouse")
    sa.Table("dim_repayment_status", md,
             C("status_id", sa.Integer, primary_key=True, autoincrement=False),
             C("status_label", sa.Text, nullable=False), C("is_delinquent", sa.Boolean, nullable=False),
             comment="UCI repayment status codes")
    sa.Table("dim_limit_band", md,
             C("limit_band_id", sa.Integer, primary_key=True, autoincrement=False),
             C("band_label", sa.Text, nullable=False), C("min_limit", sa.BigInteger), C("max_limit", sa.BigInteger),
             comment="Credit-limit bands (NT$)")
    sa.Table("fact_statement", md,
             C("client_id", sa.BigInteger, fk("dim_client", "client_id"), primary_key=True, autoincrement=False),
             C("month_id", sa.Integer, fk("dim_month", "month_id"), primary_key=True, autoincrement=False),
             C("status_id", sa.Integer, fk("dim_repayment_status", "status_id"), nullable=False, index=True),
             C("limit_band_id", sa.Integer, fk("dim_limit_band", "limit_band_id"), nullable=False, index=True),
             C("bill_amount", sa.Numeric(14, 2), nullable=False), C("paid_amount", sa.Numeric(14, 2), nullable=False),
             C("utilization", sa.Float),
             comment="Grain: one client's monthly statement (the fact_transactions of this warehouse)")
    sa.Table("fact_credit_account", md,
             C("client_id", sa.BigInteger, fk("dim_client", "client_id"), primary_key=True, autoincrement=False),
             C("limit_band_id", sa.Integer, fk("dim_limit_band", "limit_band_id"), nullable=False, index=True),
             C("credit_limit", sa.Numeric(14, 2), nullable=False),
             C("defaulted_next_month", sa.Boolean, nullable=False), C("in_test_set", sa.Boolean, nullable=False),
             comment="Grain: one credit-card account and its October 2005 outcome")
    sa.Table("dim_ml_model", md,
             C("model_key", sa.Text, primary_key=True), C("label", sa.Text, nullable=False),
             C("family", sa.Text, nullable=False), C("is_baseline", sa.Boolean, nullable=False),
             comment="Candidate model families")
    sa.Table("dim_pipeline_run", md,
             C("run_key", sa.Text, primary_key=True), C("executed_at", sa.Text, nullable=False),
             C("data_source", sa.Text), C("raw_rows", sa.Integer), C("n_train", sa.Integer), C("n_test", sa.Integer),
             C("cv_folds", sa.Integer), C("search_iter", sa.Integer), C("threshold", sa.Float),
             C("winner_model_key", sa.Text, fk("dim_ml_model", "model_key")),
             comment="One Airflow DAG run")
    sa.Table("fact_model_evaluation", md,
             C("run_key", sa.Text, fk("dim_pipeline_run", "run_key"), primary_key=True),
             C("model_key", sa.Text, fk("dim_ml_model", "model_key"), primary_key=True),
             C("cv_roc_auc", sa.Float), C("cv_roc_auc_std", sa.Float), C("cv_average_precision", sa.Float),
             C("test_roc_auc", sa.Float), C("test_pr_auc", sa.Float), C("test_f1", sa.Float),
             C("test_precision", sa.Float), C("test_recall", sa.Float), C("test_brier", sa.Float),
             C("search_seconds", sa.Float), C("best_params", sa.Text), C("is_winner", sa.Boolean, nullable=False),
             comment="Grain: one model family in one run")
    sa.Table("fact_risk_score", md,
             C("run_key", sa.Text, fk("dim_pipeline_run", "run_key"), primary_key=True),
             C("client_id", sa.BigInteger, fk("dim_client", "client_id"), primary_key=True, autoincrement=False),
             C("limit_band_id", sa.Integer, fk("dim_limit_band", "limit_band_id"), index=True),
             C("probability", sa.Float, nullable=False), C("predicted_default", sa.Boolean, nullable=False),
             C("actual_default", sa.Boolean, nullable=False), C("risk_tier", sa.Text, nullable=False),
             C("outcome", sa.Text, nullable=False),
             comment="Grain: one held-out client scored by the winning model in one run")
    sa.Table("fact_feature_importance", md,
             C("run_key", sa.Text, fk("dim_pipeline_run", "run_key"), primary_key=True),
             C("method", sa.Text, primary_key=True), C("feature", sa.Text, primary_key=True),
             C("model_key", sa.Text, fk("dim_ml_model", "model_key"), nullable=False),
             C("importance", sa.Float), C("importance_std", sa.Float), C("rank", sa.Integer),
             comment="Grain: one feature under one importance method in one run")
    return md


def view_sql(schema: str | None) -> dict[str, str]:
    """Analytics views; portable SQL so they work on Postgres/Supabase and SQLite."""
    s = f"{schema}." if schema else ""
    return {
        "v_statements": f"""
            SELECT fs.client_id, dm.full_date, dm.month_label, rs.status_label, rs.is_delinquent,
                   lb.band_label AS limit_band, dc.education, dc.marriage, dc.age_band,
                   fs.bill_amount, fs.paid_amount, fs.utilization, fa.defaulted_next_month
            FROM {s}fact_statement fs
            JOIN {s}dim_month dm ON dm.month_id = fs.month_id
            JOIN {s}dim_repayment_status rs ON rs.status_id = fs.status_id
            JOIN {s}dim_limit_band lb ON lb.limit_band_id = fs.limit_band_id
            JOIN {s}dim_client dc ON dc.client_id = fs.client_id
            JOIN {s}fact_credit_account fa ON fa.client_id = fs.client_id""",
        "v_monthly_portfolio": f"""
            SELECT dm.full_date, dm.month_label, COUNT(*) AS statements,
                   AVG(fs.bill_amount) AS avg_bill, AVG(fs.paid_amount) AS avg_paid,
                   AVG(fs.utilization) AS avg_utilization,
                   AVG(CASE WHEN rs.is_delinquent THEN 1.0 ELSE 0.0 END) AS delinquency_rate
            FROM {s}fact_statement fs
            JOIN {s}dim_month dm ON dm.month_id = fs.month_id
            JOIN {s}dim_repayment_status rs ON rs.status_id = fs.status_id
            GROUP BY dm.full_date, dm.month_label""",
        "v_default_by_segment": f"""
            SELECT 'education' AS dimension, COALESCE(dc.education, 'unknown') AS segment, COUNT(*) AS clients,
                   AVG(CASE WHEN fa.defaulted_next_month THEN 1.0 ELSE 0.0 END) AS default_rate
            FROM {s}fact_credit_account fa JOIN {s}dim_client dc ON dc.client_id = fa.client_id
            GROUP BY COALESCE(dc.education, 'unknown')
            UNION ALL
            SELECT 'marriage', COALESCE(dc.marriage, 'unknown'), COUNT(*),
                   AVG(CASE WHEN fa.defaulted_next_month THEN 1.0 ELSE 0.0 END)
            FROM {s}fact_credit_account fa JOIN {s}dim_client dc ON dc.client_id = fa.client_id
            GROUP BY COALESCE(dc.marriage, 'unknown')
            UNION ALL
            SELECT 'age_band', dc.age_band, COUNT(*), AVG(CASE WHEN fa.defaulted_next_month THEN 1.0 ELSE 0.0 END)
            FROM {s}fact_credit_account fa JOIN {s}dim_client dc ON dc.client_id = fa.client_id
            GROUP BY dc.age_band
            UNION ALL
            SELECT 'limit_band', lb.band_label, COUNT(*), AVG(CASE WHEN fa.defaulted_next_month THEN 1.0 ELSE 0.0 END)
            FROM {s}fact_credit_account fa JOIN {s}dim_limit_band lb ON lb.limit_band_id = fa.limit_band_id
            GROUP BY lb.band_label
            UNION ALL
            SELECT 'sep_status', rs.status_label, COUNT(*), AVG(CASE WHEN fa.defaulted_next_month THEN 1.0 ELSE 0.0 END)
            FROM {s}fact_credit_account fa
            JOIN {s}fact_statement fs ON fs.client_id = fa.client_id AND fs.month_id = 1
            JOIN {s}dim_repayment_status rs ON rs.status_id = fs.status_id
            GROUP BY rs.status_label""",
        "v_risk_tiers": f"""
            SELECT r.run_key, r.risk_tier, COUNT(*) AS clients, AVG(r.probability) AS avg_probability,
                   AVG(CASE WHEN r.actual_default THEN 1.0 ELSE 0.0 END) AS observed_default_rate
            FROM {s}fact_risk_score r GROUP BY r.run_key, r.risk_tier""",
        "v_model_leaderboard": f"""
            SELECT pr.run_key, pr.executed_at, m.label AS model, m.family, e.cv_roc_auc, e.test_roc_auc,
                   e.test_pr_auc, e.test_f1, e.test_recall, e.test_precision, e.is_winner
            FROM {s}fact_model_evaluation e
            JOIN {s}dim_ml_model m ON m.model_key = e.model_key
            JOIN {s}dim_pipeline_run pr ON pr.run_key = e.run_key""",
    }


def ensure_schema(engine) -> sa.MetaData:
    schema = schema_for(engine)
    if schema:
        with engine.begin() as conn:
            conn.execute(sa.text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
    md = build_metadata(schema)
    md.create_all(engine)
    postgres = engine.dialect.name == "postgresql"
    with engine.begin() as conn:
        if postgres:
            # Supabase hardening: RLS on (the loader connects as owner and bypasses it); views run as the caller.
            for table in md.sorted_tables:
                conn.execute(sa.text(f"ALTER TABLE {schema}.{table.name} ENABLE ROW LEVEL SECURITY"))
        for name, body in view_sql(schema).items():
            qualified = f"{schema}.{name}" if schema else name
            options = " WITH (security_invoker = true)" if postgres else ""
            conn.execute(sa.text(f"DROP VIEW IF EXISTS {qualified}"))
            conn.execute(sa.text(f"CREATE VIEW {qualified}{options} AS {body}"))
    return md


def _records(frame: pd.DataFrame) -> list[dict]:
    frame = frame.astype(object).where(pd.notna(frame), None)
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()} for row in frame.to_dict("records")]


def _insert(conn, table: sa.Table, frame: pd.DataFrame, chunk: int = 5000) -> None:
    records = _records(frame)
    for start in range(0, len(records), chunk):
        conn.execute(table.insert(), records[start:start + chunk])


def limit_band_id(limit: float) -> int:
    return next(i for i, _, lo, hi in LIMIT_BANDS if lo < limit <= hi)


def age_band(age: float) -> str:
    return next(label for lo, hi, label in AGE_BANDS if lo < age <= hi)


def load_star_schema(prep: dict) -> dict:
    """(Re)load the dimensions, fact_statement (6 rows per client) and fact_credit_account."""
    engine = get_engine()
    md = ensure_schema(engine)
    t = {name.split(".")[-1]: table for name, table in md.tables.items()}
    frame = pd.read_csv(prep["clean_path"])
    test_ids = set(pd.read_csv(prep["test_path"], usecols=[config.ID_COLUMN])[config.ID_COLUMN])

    clients = pd.DataFrame({
        "client_id": frame[config.ID_COLUMN].astype(int),
        "sex": frame["sex"].map(SEX), "education": frame["education"].map(EDUCATION),
        "marriage": frame["marriage"].map(MARRIAGE), "age": frame["age"].astype(int),
        "age_band": frame["age"].map(age_band),
    })
    months = pd.DataFrame([{"month_id": m, "full_date": pd.Timestamp(d).date(), "month_label": label,
                            "month": pd.Timestamp(d).month, "year": pd.Timestamp(d).year,
                            "months_before_target": m} for m, (d, label) in MONTH_INFO.items()])
    statuses = pd.DataFrame([{"status_id": k, "status_label": v, "is_delinquent": k > 0} for k, v in STATUS_LABELS.items()])
    bands = pd.DataFrame([{"limit_band_id": i, "band_label": label, "min_limit": lo, "max_limit": hi}
                          for i, label, lo, hi in LIMIT_BANDS])
    band = frame["credit_limit"].map(limit_band_id)
    statements = pd.concat([
        pd.DataFrame({"client_id": frame[config.ID_COLUMN].astype(int), "month_id": m,
                      "status_id": frame[f"pay_status_{m}"].clip(-2, 9).astype(int), "limit_band_id": band,
                      "bill_amount": frame[f"bill_amt_{m}"], "paid_amount": frame[f"pay_amt_{m}"],
                      "utilization": (frame[f"bill_amt_{m}"] / frame["credit_limit"]).round(4)})
        for m in range(1, config.MONTHS + 1)], ignore_index=True)
    accounts = pd.DataFrame({"client_id": frame[config.ID_COLUMN].astype(int), "limit_band_id": band,
                             "credit_limit": frame["credit_limit"],
                             "defaulted_next_month": frame[config.TARGET].astype(bool),
                             "in_test_set": frame[config.ID_COLUMN].isin(test_ids)})

    with engine.begin() as conn:
        # Children first: ML facts reference dim_client, so only rewrite clients when no scores exist yet.
        for name in ("fact_statement", "fact_credit_account"):
            conn.execute(t[name].delete())
        scored = conn.execute(sa.select(sa.func.count()).select_from(t["fact_risk_score"])).scalar()
        if scored:
            existing = set(pd.read_sql(sa.select(t["dim_client"].c.client_id), conn)["client_id"])
            _insert(conn, t["dim_client"], clients[~clients["client_id"].isin(existing)])
        else:
            conn.execute(t["dim_client"].delete())
            _insert(conn, t["dim_client"], clients)
        for name, rows, key in (("dim_month", months, "month_id"), ("dim_repayment_status", statuses, "status_id"),
                                ("dim_limit_band", bands, "limit_band_id")):
            existing = set(pd.read_sql(sa.select(t[name].c[key]), conn)[key])
            _insert(conn, t[name], rows[~rows[key].isin(existing)])
        _insert(conn, t["fact_credit_account"], accounts)
        _insert(conn, t["fact_statement"], statements)
    counts = table_counts(engine, md)
    log.info("Statement star loaded into %s: %s", backend_name(), counts)
    return jsonable({"backend": backend_name(), "schema": md.schema, "counts": counts})


def load_ml_results(run_key: str, prep: dict, selection: dict, evaluation: dict, explanation: dict,
                    manifest: dict) -> dict:
    """Load one pipeline run into the ML-results star. Safe to re-run for the same run_key."""
    engine = get_engine()
    md = ensure_schema(engine)
    t = {name.split(".")[-1]: table for name, table in md.tables.items()}
    eval_report = load_json(evaluation["report_path"])
    explain_report = load_json(explanation["report_path"])
    scores = pd.read_csv(eval_report["predictions_path"])

    with engine.begin() as conn:
        for name in ("fact_feature_importance", "fact_risk_score", "fact_model_evaluation"):
            conn.execute(t[name].delete().where(t[name].c.run_key == run_key))
        conn.execute(t["dim_pipeline_run"].delete().where(t["dim_pipeline_run"].c.run_key == run_key))

        known = set(pd.read_sql(sa.select(t["dim_ml_model"].c.model_key), conn)["model_key"])
        new_models = [{"model_key": e["model"], "label": e["label"], "family": e["family"],
                       "is_baseline": e["is_baseline"]} for e in selection["leaderboard"] if e["model"] not in known]
        if new_models:
            conn.execute(t["dim_ml_model"].insert(), new_models)
        conn.execute(t["dim_pipeline_run"].insert(), [{
            "run_key": run_key, "executed_at": selection["selected_at"], "data_source": manifest.get("source"),
            "raw_rows": manifest.get("rows"), "n_train": prep["n_train"], "n_test": prep["n_test"],
            "cv_folds": config.CV_FOLDS, "search_iter": config.SEARCH_ITER, "threshold": selection["threshold"],
            "winner_model_key": selection["winner"],
        }])
        test_scores = {row["model"]: row for row in eval_report["comparison"]}
        conn.execute(t["fact_model_evaluation"].insert(), [{
            "run_key": run_key, "model_key": e["model"], "cv_roc_auc": e["cv_roc_auc"],
            "cv_roc_auc_std": e["cv_roc_auc_std"], "cv_average_precision": e["cv_average_precision"],
            **{f"test_{k}": test_scores[e["model"]][k] for k in ("roc_auc", "pr_auc", "f1", "precision", "recall", "brier")},
            "search_seconds": e["search_seconds"], "best_params": json.dumps(e["best_params"]),
            "is_winner": e["model"] == selection["winner"],
        } for e in selection["leaderboard"]])
        _insert(conn, t["fact_risk_score"], pd.DataFrame({
            "run_key": run_key, "client_id": scores[config.ID_COLUMN].astype(int),
            "limit_band_id": scores["credit_limit"].map(limit_band_id),
            "probability": scores["probability"].round(5), "predicted_default": scores["predicted"].astype(bool),
            "actual_default": scores["actual"].astype(bool), "risk_tier": scores["risk_tier"], "outcome": scores["outcome"],
        }))
        importance = [{"run_key": run_key, "method": "shap", "feature": r["feature"], "model_key": selection["winner"],
                       "importance": r["mean_abs_shap"], "importance_std": None, "rank": int(r["rank"])}
                      for r in explain_report["global_shap"]]
        importance += [{"run_key": run_key, "method": "permutation", "feature": r["feature"],
                        "model_key": selection["winner"], "importance": r["importance_mean"],
                        "importance_std": r["importance_std"], "rank": i + 1}
                       for i, r in enumerate(explain_report["permutation_importance"])]
        conn.execute(t["fact_feature_importance"].insert(), importance)
    counts = table_counts(engine, md)
    log.info("ML results for %s loaded: %s", run_key, counts)
    return jsonable({"run_key": run_key, "backend": backend_name(), "schema": md.schema, "counts": counts})


def table_counts(engine, md: sa.MetaData | None = None) -> dict:
    md = md or build_metadata(schema_for(engine))
    with engine.connect() as conn:
        return {name.split(".")[-1]: int(conn.execute(sa.select(sa.func.count()).select_from(table)).scalar())
                for name, table in md.tables.items()}


# ---------------------------------------------------------------- analytics for the API / dashboard

def query(sql: str, engine=None, params: dict | None = None) -> pd.DataFrame:
    """Run SQL with {s} expanded to the warehouse schema prefix."""
    engine = engine or get_engine()
    schema = schema_for(engine)
    with engine.connect() as conn:
        return pd.read_sql(sa.text(sql.replace("{s}", f"{schema}." if schema else "")), conn, params=params)


def analytics(engine=None) -> dict:
    engine = engine or get_engine()
    monthly = query("SELECT * FROM {s}v_monthly_portfolio ORDER BY full_date", engine)
    segments = query("SELECT * FROM {s}v_default_by_segment", engine)
    status_mix = query("""
        SELECT rs.status_label, COUNT(*) AS statements FROM {s}fact_statement fs
        JOIN {s}dim_repayment_status rs ON rs.status_id = fs.status_id
        WHERE fs.month_id = 1 GROUP BY rs.status_label ORDER BY statements DESC""", engine)
    latest = query("SELECT run_key FROM {s}dim_pipeline_run ORDER BY executed_at DESC LIMIT 1", engine)
    tiers, runs = pd.DataFrame(), pd.DataFrame()
    if len(latest):
        tiers = query("SELECT risk_tier, clients, avg_probability, observed_default_rate FROM {s}v_risk_tiers "
                      "WHERE run_key = :run", engine, {"run": latest.iloc[0]["run_key"]})
        order = {label: i for i, (_, _, label) in enumerate(TIERS)}
        tiers = tiers.sort_values("risk_tier", key=lambda s: s.map(order))
        runs = query("SELECT run_key, executed_at, model, test_roc_auc, test_f1 FROM {s}v_model_leaderboard "
                     "WHERE is_winner ORDER BY executed_at DESC LIMIT 10", engine)
    return jsonable({
        "backend": backend_name(), "dialect": engine.dialect.name, "schema": schema_for(engine),
        "counts": table_counts(engine),
        "monthly_portfolio": monthly.assign(full_date=monthly["full_date"].astype(str)).round(4).to_dict(orient="records"),
        "default_by_segment": segments.round(4).to_dict(orient="records"),
        "status_mix": status_mix.to_dict(orient="records"),
        "risk_tiers": tiers.round(4).to_dict(orient="records"),
        "runs": runs.round(4).to_dict(orient="records"),
    })
