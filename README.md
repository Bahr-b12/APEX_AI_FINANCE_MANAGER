# APEX ML: Automated, Explainable Credit-Risk Pipeline

**Advanced Data Science Practical Lab.** An end-to-end ML pipeline orchestrated by **Apache Airflow in Docker**. It ingests real credit-card data, cleans it, engineers features in a leak-free **scikit-learn Pipeline**, tunes four models, explains the winner with **SHAP**, loads everything into a **Supabase star schema**, and serves it through an interactive dashboard adapted from [APEX AI Finance Manager](https://github.com/Bahr-b12/APEX_AI_FINANCE_MANAGER).

| | |
|---|---|
| **Dataset** | *Default of Credit Card Clients* (Yeh & Lien, 2009), [UCI ML Repository #350](https://archive.ics.uci.edu/dataset/350): 30,000 real card holders in Taiwan, six monthly statements (Apr–Sep 2005), target = default in Oct 2005 (22.1%) |
| **Task** | Binary classification: probability that a client defaults on next month's payment |
| **Stack** | Python 3.12 · Docker Compose · Airflow 2.10 (TaskFlow, LocalExecutor) · scikit-learn · XGBoost · LightGBM · SHAP · Postgres/Supabase · FastAPI · React + Vite + Tailwind + Motion + Recharts |
| **Best model** | **XGBoost**: test ROC-AUC **0.781**, PR-AUC **0.569**, F1 **0.540** at the tuned threshold |

---

## 1. Architecture

```mermaid
flowchart LR
  subgraph Docker["docker compose"]
    PG[(postgres<br/>Airflow metadata<br/>+ local warehouse)]
    WS[airflow-webserver :8080]
    SCH[airflow-scheduler<br/>LocalExecutor]
    API[FastAPI :8000<br/>model · SHAP · AI Analyst]
    UI[React dashboard :3000<br/>nginx]
  end
  UCI[(UCI archive)] --> SCH
  SCH -->|DAG tasks| ART[(./data · ./artifacts<br/>splits, models, plots, reports)]
  SCH -->|star schema| SB[(Supabase Postgres<br/>schema apex_dw)]
  SCH -.fallback.-> PG
  ART --> API
  SB --> API
  API -->|REST: trigger + status| WS
  UI -->|/api| API
```

### The DAG: `apex_credit_risk_pipeline` (`dags/apex_credit_risk_dag.py`)

```mermaid
flowchart LR
  ingest --> validate --> preprocess
  preprocess --> train["train_model ×4<br/>(dynamic task mapping)"] --> select_best
  preprocess --> load_star_schema
  select_best --> evaluate & explain
  evaluate & explain & load_star_schema --> load_ml_results --> publish_dashboard
```

| Task | What it does | Module |
|---|---|---|
| `ingest` | Downloads the UCI zip (xls); falls back to the committed snapshot `data/raw/credit_default_snapshot.csv` so the DAG also runs offline | `apex_ml/ingest.py` |
| `validate` | Data-quality gate: 10 checks (schema, row count, nulls, binary target, plausible default rate, unique ids, positive limits, adult ages, valid status codes, non-negative payments). **Raises on failure**, so Airflow retries | `apex_ml/quality.py` |
| `preprocess` | Row-level cleaning, stratified 80/20 split, fits the preprocessing pipeline **on train only**, writes encoded matrices and a report | `apex_ml/preprocess.py` |
| `train_model` ×4 | One mapped task per family: `RandomizedSearchCV` (10 candidates × 4-fold `StratifiedKFold`, refit on ROC-AUC) over the **whole** pipeline | `apex_ml/train.py` |
| `select_best` | Highest CV ROC-AUC wins; decision threshold = max **out-of-fold** F1 on the training set (the test set is never used for selection) | `apex_ml/train.py` |
| `evaluate` | Held-out metrics for every model, ROC/PR curves, confusion matrix, calibration, score distribution, error analysis by segment | `apex_ml/evaluate.py` |
| `explain` | SHAP TreeExplainer (global beeswarm/bar/dependence + 3 local waterfalls), permutation importance on raw inputs | `apex_ml/explain.py` |
| `load_star_schema` | Loads the statement star (runs **in parallel** with training) | `apex_ml/warehouse.py` |
| `load_ml_results` | Appends the run's evaluation, risk scores and feature importance (idempotent per `run_id`) | `apex_ml/warehouse.py` |
| `publish_dashboard` | Writes `artifacts/dashboard.json` for the UI | `apex_ml/publish.py` |

**Orchestration details.** TaskFlow API, `retries=2` with exponential back-off, per-task `execution_timeout`, `max_active_runs=1`, weekly schedule (`catchup=False`). Tasks pass **small JSON manifests through XCom** (paths, counts, metrics). Heavy artifacts live on the shared `./data` and `./artifacts` volumes. Every task is a thin wrapper around a plain-Python module, so `scripts/run_pipeline_local.py` runs the identical stages without Airflow.

---

## 2. Quick start (Docker)

Requirements: **Docker Desktop** (Compose v2.24+), about 6 GB free RAM for Docker.

```powershell
cd D:\APEX-ML
Copy-Item .env.example .env        # optional: add SUPABASE_DB_URL and GROQ_API_KEY
docker compose up -d --build       # first build takes a few minutes
docker compose ps                  # wait until webserver/scheduler/api are "healthy"
```

| Service | URL | Login |
|---|---|---|
| Airflow UI | http://localhost:8080 | `airflow` / `airflow` |
| APEX ML dashboard | http://localhost:3000 | – |
| API docs (Swagger) | http://localhost:8000/docs | – |

The DAG is unpaused on creation, so the scheduler starts a run straight away. You can also trigger it from the Airflow UI (▶), from the dashboard's **Run pipeline** button, or with:

```powershell
docker compose exec airflow-scheduler airflow dags trigger apex_credit_risk_pipeline
```

A full run takes about **10 minutes** (Random Forest's search is the slowest task). For a quick demo set `APEX_SEARCH_ITER=3` and `APEX_CV_FOLDS=3` in `.env`, then run `docker compose up -d`.

Stop: `docker compose down` (add `-v` to also delete the Postgres volume).

### Supabase star schema
1. In Supabase: *Project Settings → Database → Connection string → Session pooler (URI)*.
2. Put it in `.env`: `SUPABASE_DB_URL=postgresql://postgres.<ref>:<password>@aws-0-<region>.pooler.supabase.com:5432/postgres`
3. `docker compose up -d`. The DAG creates schema `apex_dw` (tables, keys, indexes, row-level security, views) and loads it. Without the variable, the same schema is loaded into the local `warehouse` Postgres database.

> Use the **Session pooler** URI (`postgres.<ref>@aws-0-<region>.pooler.supabase.com`), not the direct `db.<ref>.supabase.co` host: the direct host is IPv6-only, and most home networks and Docker Desktop cannot reach it.
> To push an existing local run without Airflow: `.venv\Scripts\python scripts\load_supabase.py` (`--check` only tests the connection).
> The schema is not exposed to the Supabase Data API, and RLS is enabled on every table, so the `anon`/`authenticated` keys cannot read it. Only the pipeline's database connection can.

To create the schema up front, run [`sql/supabase_star_schema.sql`](sql/supabase_star_schema.sql) in the Supabase SQL editor (generated from the code by `scripts/export_ddl.py`).

### AI Analyst (optional LLM)
Set `GROQ_API_KEY` in `.env`. Without it, the analyst still answers its built-in questions (default rates by segment, monthly trends, models, risk tiers, drivers, riskiest clients) with vetted SQL. With it, Groq drafts SQL for free-form questions; every statement is validated (single read-only `SELECT`, allow-listed tables, forced `LIMIT`, read-only transaction) before it runs.

### Without Docker (development)
```powershell
python -m venv .venv; .venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python scripts\run_pipeline_local.py          # same stages as the DAG (SQLite warehouse)
$env:PYTHONPATH="dags;."; .venv\Scripts\python -m uvicorn api.main:app --port 8000
cd frontend; npm install; npm run dev                         # http://127.0.0.1:5173
.venv\Scripts\python -m pytest -q                             # 12 tests
```
Airflow itself does not run natively on Windows; use Docker for the DAG.

---

## 3. Data cleaning, EDA and feature engineering (Part B)

Full analysis: [`notebooks/01_eda_and_evaluation.ipynb`](notebooks/01_eda_and_evaluation.ipynb) (executed, with outputs).

**Cleaning (systematic, documented in `artifacts/reports/data_quality.json` and `preprocess_report.json`)**
- **Missing values hidden as codes:** `education ∈ {0,5,6}` (345 rows) and `marriage = 0` (54 rows) are undocumented, so they become `NaN` and are imputed inside the pipeline. Ratio features with no prior bill (e.g. `pay_ratio_latest`, 10.5%) are also `NaN`, imputed by median **plus a missing-indicator column**.
- **Duplicates:** 35 identical client profiles removed.
- **Outliers:** bill amounts (skew about 3) and payments (skew 11–30) have long genuine tails, and 3,932 bill cells are negative (credit balances). Nothing is deleted: a **signed `log1p`** keeps the sign, then `IQRClipper` caps values at Q1 − 3·IQR / Q3 + 3·IQR, with fences **fitted on training folds only**.

**Leak-free preprocessing.** One `sklearn.pipeline.Pipeline`, tuned end to end by `RandomizedSearchCV`:

```
CreditFeatureEngineer      stateless domain features (36 columns)
ColumnTransformer
 ├─ continuous: IQRClipper → SimpleImputer(median, add_indicator) → StandardScaler
 ├─ ordinal:    SimpleImputer(median) → StandardScaler           (repayment status, delay counts)
 └─ nominal:    SimpleImputer(most_frequent) → OneHotEncoder      (sex, education, marriage)
VarianceThreshold          drop constant columns
SelectKBest(f_classif)     k ∈ {15, 25, 35, all}, tuned by CV
Estimator
```
Because every stateful step is inside the pipeline, each CV fold refits imputers, fences, scaler, encoder and selector on that fold's training rows only, and the test set is only ever transformed. `client_id` and the target are excluded from inputs (`config.LEAKAGE_COLUMNS`, asserted in code and tests).

**Engineered domain features:** credit utilisation (latest, mean, max, trend), bill growth, repayment ratio (payment ÷ previous bill), total paid ÷ billed, months delayed, worst delay, delay trend, months paid in full, months without use, signed-log amounts, log credit limit. **Dimensionality reduction:** PCA in the notebook shows the six near-collinear bill columns compress into a few components. The production pipeline keeps interpretable features and lets `SelectKBest` choose `k` by cross-validation.

---

## 4. Models, tuning and interpretability (Part C)

| Model | CV ROC-AUC (4-fold) | Test ROC-AUC | Test PR-AUC | Test F1 | Test recall | Search time |
|---|---|---|---|---|---|---|
| **XGBoost** ★ | **0.789 ± 0.008** | **0.781** | **0.569** | **0.540** | 0.545 | 118 s |
| LightGBM | 0.789 ± 0.008 | 0.780 | 0.566 | 0.465 | 0.356 | 91 s |
| Random Forest | 0.788 ± 0.007 | 0.778 | 0.561 | 0.469 | 0.358 | 314 s |
| Logistic regression (baseline) | 0.770 ± 0.008 | 0.765 | 0.512 | 0.515 | 0.618 | 27 s |

*(The winner is scored at its tuned threshold of 0.305. The others are scored at 0.5, which explains the F1 and recall differences. ROC-AUC and PR-AUC are threshold-free. No-skill PR-AUC = 0.221.)*

Winning hyper-parameters: `max_depth=4, n_estimators=254, learning_rate=0.027, subsample=0.62, colsample_bytree=0.65, min_child_weight=12, reg_lambda=18.3, scale_pos_weight=1, SelectKBest k=35`. The best model artifact is saved to `artifacts/models/best_model.joblib`.

**Held-out test (5,993 clients) at threshold 0.305:** TN 4,039 · FP 628 · FN 603 · TP 723. Accuracy 0.795, precision 0.535, recall 0.545, Brier 0.134 (well calibrated). Probability-based **risk tiers are monotonic**: Low 6.6% → Guarded 16.1% → Elevated 35.8% → High 67.8% observed default.

**Interpretability:** SHAP (log-odds) top drivers are `pay_status_1` (September repayment status), `months_delayed`, `max_delay`, `log_bill_1` and `log_credit_limit`. Permutation importance on raw columns agrees (`pay_status_1` costs 0.064 AUC when shuffled, `credit_limit` 0.023). Local waterfall plots explain a caught defaulter, a missed defaulter and a reliable payer. All figures are in `artifacts/plots/`.

### Key analytical findings
1. **Recent repayment behaviour is the signal.** Clients 2+ months late in September default about 70% of the time, against about 13% for revolving or paid-in-full clients. Demographics add little.
2. **The ensembles beat the linear baseline (+0.020 CV AUC) but tie each other** (±0.001). The dataset's ceiling is about 0.78–0.79 AUC, consistent with published results on this data.
3. **Threshold tuning matters more than model choice** for the business metric: moving from 0.5 to the out-of-fold-F1 threshold lifts recall from 35% to 55% (F1 0.47 to 0.54).
4. **The hardest errors are silent defaulters:** clients who paid in full or revolved normally in September and still defaulted (recall only 13–20% in those segments). Six months of statements carry no warning for them; better coverage needs new signals (income, other debts).

---

## 5. Star schema (Supabase)

APEX Finance's `dim_*` / `fact_*` warehouse, rebuilt for credit risk (`apex_ml/warehouse.py`, DDL in `sql/supabase_star_schema.sql`):

```mermaid
erDiagram
  fact_statement }o--|| dim_client : client_id
  fact_statement }o--|| dim_month : month_id
  fact_statement }o--|| dim_repayment_status : status_id
  fact_statement }o--|| dim_limit_band : limit_band_id
  fact_credit_account ||--|| dim_client : client_id
  fact_credit_account }o--|| dim_limit_band : limit_band_id
  fact_risk_score }o--|| dim_pipeline_run : run_key
  fact_risk_score }o--|| dim_client : client_id
  fact_model_evaluation }o--|| dim_pipeline_run : run_key
  fact_model_evaluation }o--|| dim_ml_model : model_key
  fact_feature_importance }o--|| dim_pipeline_run : run_key
  fact_feature_importance }o--|| dim_ml_model : model_key
```

`fact_statement` (179,790 rows, grain client × month) plays the role of APEX's `fact_transactions`. Analytics views `v_statements`, `v_monthly_portfolio`, `v_default_by_segment`, `v_risk_tiers` and `v_model_leaderboard` mirror APEX's `v_transactions` / `v_analytics_*`, and the AI Analyst queries them. Loads are idempotent (re-running a task never duplicates rows).

---

## 6. Dashboard (adapted from APEX AI Finance Manager)

Same stack and design language as APEX Finance: React 18 + Vite + Tailwind, Motion animations, Lucide icons, the background video and "liquid glass" panels, Instrument Serif and Inter type, APEX red `#ff4533`. Sections:

- **Pipeline Control:** live Airflow DAG graph (task states via the Airflow REST API, mapped-task progress bars), a *Run pipeline* trigger, KPI cards.
- **Portfolio Analytics:** warehouse-backed charts with a segment filter (default rate by segment, utilisation and delinquency trend, bill vs payment, status mix, risk-tier donut).
- **Model Comparison:** leaderboard, ROC and PR curves, CV vs test AUC, confusion matrix, score distribution, calibration, error analysis by segment, missed defaulters.
- **Why the model decides:** global SHAP, permutation importance, three local explanations, the report-figure gallery.
- **Risk Scorer:** what-if client profile → live probability, risk tier, decision and local SHAP reasons (replaces APEX's "Smart Budgeting").
- **APEX AI Analyst:** APEX's chat, ported to FastAPI and pointed at the credit-risk warehouse, with "View generated SQL" and "Run SQL".
- **Data Warehouse:** star-schema diagram with live row counts, views and run history.

---

## 7. Repository layout

```
APEX-ML/
├── docker-compose.yml          Airflow (webserver, scheduler, init) + Postgres + API + dashboard
├── Dockerfile                  apache/airflow:2.10.5-python3.12 + ML stack (requirements.txt)
├── .env.example                Supabase URL, Groq key, search budget
├── dags/
│   ├── apex_credit_risk_dag.py     the DAG (TaskFlow)
│   └── apex_ml/                    one module per stage (plain Python, unit-tested)
├── api/                        FastAPI service + AI Analyst (analyst.py)
├── frontend/                   React dashboard (Vite/Tailwind/Motion/Recharts), nginx Dockerfile
├── notebooks/01_eda_and_evaluation.ipynb
├── sql/supabase_star_schema.sql
├── scripts/                    run_pipeline_local.py · export_ddl.py · package_submission.ps1
├── tests/test_pipeline.py      leakage, feature, SQL-guard and DAG-wiring tests
├── data/raw/                   committed UCI snapshot (offline fallback)
├── artifacts/                  models/, plots/, reports/, dashboard.json (written by the DAG)
└── docs/screenshots/           execution evidence (Part D)
```

## 8. Execution evidence (Part D)
See [`docs/screenshots/README.md`](docs/screenshots/README.md) for the list of screenshots (Docker containers, green Graph view, task logs, dashboard) and the commands that produce them.

---
*Data: I-Cheng Yeh & Che-hui Lien (2009), "The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients", Expert Systems with Applications 36(2). UI design adapted from [APEX AI Finance Manager](https://github.com/Bahr-b12/APEX_AI_FINANCE_MANAGER).*
