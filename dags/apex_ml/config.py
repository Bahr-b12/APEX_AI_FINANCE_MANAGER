"""Central configuration for the APEX ML credit-risk pipeline.

Dataset: "Default of Credit Card Clients" (Yeh & Lien, 2009), UCI Machine Learning
Repository id 350. 30,000 real credit-card holders in Taiwan, April-September 2005:
credit limit, demographics, six months of repayment status, bill and payment amounts,
and whether the client defaulted on the next month's payment.

Every path can be overridden with an environment variable so the same code runs
inside the Airflow containers (paths under /opt/airflow) and on a laptop.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(os.getenv("APEX_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.getenv("APEX_DATA_DIR", PROJECT_ROOT / "data"))
ARTIFACT_DIR = Path(os.getenv("APEX_ARTIFACT_DIR", PROJECT_ROOT / "artifacts"))

RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = ARTIFACT_DIR / "models"
REPORT_DIR = ARTIFACT_DIR / "reports"
PLOT_DIR = ARTIFACT_DIR / "plots"

RAW_FILE = RAW_DIR / "credit_default.csv"
SNAPSHOT_FILE = RAW_DIR / "credit_default_snapshot.csv"

# Ingestion tries the UCI archive first and falls back to the committed snapshot,
# so a DAG run still succeeds offline or while the archive is down.
DATA_SOURCES = [
    ("uci_archive", "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"),
]
OFFLINE = os.getenv("APEX_OFFLINE", "0") == "1"

TARGET = "default_next_month"
ID_COLUMN = "client_id"
MONTHS = 6  # statement months, 1 = September 2005 (most recent) ... 6 = April 2005
STATUS_COLUMNS = [f"pay_status_{m}" for m in range(1, MONTHS + 1)]
BILL_COLUMNS = [f"bill_amt_{m}" for m in range(1, MONTHS + 1)]
PAYMENT_COLUMNS = [f"pay_amt_{m}" for m in range(1, MONTHS + 1)]

# UCI header -> tidy snake_case names used everywhere downstream.
RENAME = {
    "ID": ID_COLUMN, "LIMIT_BAL": "credit_limit", "SEX": "sex", "EDUCATION": "education",
    "MARRIAGE": "marriage", "AGE": "age", "default payment next month": TARGET,
    "PAY_0": "pay_status_1", **{f"PAY_{m}": f"pay_status_{m}" for m in range(2, 7)},
    **{f"BILL_AMT{m}": f"bill_amt_{m}" for m in range(1, 7)},
    **{f"PAY_AMT{m}": f"pay_amt_{m}" for m in range(1, 7)},
}

# What the model sees: everything known at the September 2005 statement.
MODEL_INPUT_COLUMNS = (
    ["credit_limit", "sex", "education", "marriage", "age"] + STATUS_COLUMNS + BILL_COLUMNS + PAYMENT_COLUMNS
)
# The client id carries no information and the target must never be an input.
LEAKAGE_COLUMNS = [ID_COLUMN, TARGET]

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = int(os.getenv("APEX_CV_FOLDS", "4"))
SEARCH_ITER = int(os.getenv("APEX_SEARCH_ITER", "10"))
N_JOBS = int(os.getenv("APEX_N_JOBS", "-1"))

MODEL_NAMES = ["logistic_baseline", "random_forest", "xgboost", "lightgbm"]
SELECTION_METRIC = "roc_auc"

DAG_ID = "apex_credit_risk_pipeline"


def ensure_dirs() -> None:
    for path in (RAW_DIR, PROCESSED_DIR, MODEL_DIR, REPORT_DIR, PLOT_DIR):
        path.mkdir(parents=True, exist_ok=True)
