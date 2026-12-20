"""APEX ML - end-to-end credit-default risk pipeline, orchestrated by Apache Airflow (TaskFlow API).

    ingest >> validate >> preprocess >> train_model[x4] >> select_best >> [evaluate, explain] >> load_ml_results >> publish
                                     \\>> load_star_schema --------------------------------------^

* Each task is a thin wrapper around one module in ``apex_ml`` (plain, testable Python).
* Tasks pass small JSON manifests through XCom (paths, counts, metrics); the heavy
  artifacts (CSV splits, fitted pipelines, plots) live on the shared ./data and
  ./artifacts volumes.
* ``train_model`` uses dynamic task mapping: one mapped task instance per model family,
  so the four searches show up (and retry) independently in the Graph view.
* ``load_star_schema`` runs in parallel with training, loading the statement star schema
  into the warehouse (Supabase when WAREHOUSE_URL points at it).
* Dataset: UCI "Default of Credit Card Clients" (30,000 real card holders, Taiwan 2005).
"""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow.decorators import dag, task
from airflow.operators.python import get_current_context

from apex_ml import config

DEFAULT_ARGS = {
    "owner": "apex-ml",
    "retries": 2,
    "retry_delay": timedelta(seconds=30),
    "retry_exponential_backoff": True,
    "max_retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(minutes=45),
}


@dag(
    dag_id=config.DAG_ID,
    description="Credit-card default risk: ingest -> validate -> preprocess -> tune 4 models -> evaluate -> SHAP -> Supabase star schema",
    schedule="@weekly",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["apex", "credit-risk", "xgboost", "shap", "supabase"],
    doc_md=__doc__,
)
def apex_credit_risk_pipeline():

    @task
    def ingest() -> dict:
        """Download the UCI credit-default dataset (UCI archive -> committed snapshot)."""
        from apex_ml.ingest import ingest as run
        return run()

    @task
    def validate(manifest: dict) -> dict:
        """Data-quality gate: schema, row count, target, ranges, uniqueness. Raises on failure."""
        from apex_ml.quality import validate as run
        return run(manifest)

    @task
    def preprocess(manifest: dict, quality: dict) -> dict:
        """Clean, stratified split, fit the feature-engineering ColumnTransformer on train only."""
        from apex_ml.preprocess import preprocess as run
        return run(manifest, quality)

    @task(retries=1)
    def load_star_schema(prep: dict) -> dict:
        """Load dim_client / dim_month / dim_repayment_status / dim_limit_band, fact_statement, fact_credit_account."""
        from apex_ml.warehouse import load_star_schema as run
        return run(prep)

    @task(max_active_tis_per_dag=2, execution_timeout=timedelta(minutes=60))
    def train_model(model_name: str, prep: dict) -> dict:
        """RandomizedSearchCV over StratifiedKFold (ROC-AUC) for one model family; saves the tuned pipeline."""
        from apex_ml.train import train_model as run
        return run(model_name, prep)

    @task
    def select_best(results: list[dict], prep: dict) -> dict:
        """Pick the highest CV ROC-AUC, tune the F1 threshold out-of-fold, save best_model.joblib."""
        from apex_ml.train import select_best as run
        return run(list(results), prep)

    @task
    def evaluate(selection: dict, prep: dict) -> dict:
        """Held-out ROC-AUC / PR-AUC / F1 for every model, ROC & PR curves, confusion matrix, error analysis."""
        from apex_ml.evaluate import evaluate as run
        return run(selection, prep)

    @task
    def explain(selection: dict, prep: dict) -> dict:
        """SHAP global/local explanations and permutation importance."""
        from apex_ml.explain import explain as run
        return run(selection, prep)

    @task(retries=1)
    def load_ml_results(prep: dict, selection: dict, evaluation: dict, explanation: dict, manifest: dict,
                        star: dict) -> dict:
        """Write this run's evaluation, predictions and feature importance into the ML-results star."""
        from apex_ml.warehouse import load_ml_results as run
        run_key = get_current_context()["run_id"]
        return run(run_key, prep, selection, evaluation, explanation, manifest)

    @task
    def publish_dashboard(manifest: dict, prep: dict, selection: dict, evaluation: dict, explanation: dict,
                          warehouse: dict) -> dict:
        """Refresh artifacts/dashboard.json for the APEX ML dashboard."""
        from apex_ml.publish import publish_dashboard as run
        run_key = get_current_context()["run_id"]
        return run(run_key, manifest, prep, selection, evaluation, explanation, warehouse)

    manifest = ingest()
    quality = validate(manifest)
    prep = preprocess(manifest, quality)
    star = load_star_schema(prep)
    results = train_model.partial(prep=prep).expand(model_name=config.MODEL_NAMES)
    selection = select_best(results, prep)
    evaluation = evaluate(selection, prep)
    explanation = explain(selection, prep)
    warehouse = load_ml_results(prep, selection, evaluation, explanation, manifest, star)
    publish_dashboard(manifest, prep, selection, evaluation, explanation, warehouse)


apex_credit_risk_pipeline()
