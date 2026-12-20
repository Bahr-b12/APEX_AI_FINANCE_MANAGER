"""Load the latest local pipeline results into the Supabase star schema (no Airflow needed).

Reads SUPABASE_DB_URL from .env, creates schema apex_dw (tables, keys, indexes, RLS, views)
and loads the statement star plus the ML results of the last run in artifacts/.

    python scripts/load_supabase.py            # load
    python scripts/load_supabase.py --check    # only test the connection and list apex_dw tables
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dags"))


def read_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    url = os.getenv("SUPABASE_DB_URL", "").strip()
    if not url:
        sys.exit("SUPABASE_DB_URL is empty in .env (Supabase > Connect > Session pooler URI).")
    os.environ["WAREHOUSE_URL"] = url


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    read_env()

    import sqlalchemy as sa
    from apex_ml import config
    from apex_ml.utils import load_json
    from apex_ml.warehouse import backend_name, get_engine, load_ml_results, load_star_schema, schema_for

    engine = get_engine()
    with engine.connect() as conn:
        host = engine.url.host
        version = conn.execute(sa.text("select version()")).scalar().split(",")[0]
        print(f"Connected to {backend_name()} at {host}: {version}")
        if args.check:
            rows = conn.execute(sa.text("select table_name from information_schema.tables where table_schema = :s order by 1"),
                                {"s": schema_for(engine)}).scalars().all()
            print(f"{schema_for(engine)} tables:", rows or "none yet")
            return

    R, P = config.REPORT_DIR, config.PROCESSED_DIR
    selection = load_json(R / "model_selection.json")
    manifest = load_json(R / "ingest_manifest.json")
    prep_report = load_json(R / "preprocess_report.json")
    prep = {"clean_path": str(P / "clean.csv"), "train_path": str(P / "train.csv"), "test_path": str(P / "test.csv"),
            "n_train": prep_report["n_train"], "n_test": prep_report["n_test"]}
    run_key = load_json(config.ARTIFACT_DIR / "dashboard.json")["run_key"]

    print("Loading statement star ...")
    print(load_star_schema(prep)["counts"])
    print(f"Loading ML results for {run_key} ...")
    result = load_ml_results(run_key, prep, selection, {"report_path": str(R / "evaluation.json")},
                             {"report_path": str(R / "explainability.json")}, manifest)
    print(result["counts"])


if __name__ == "__main__":
    main()
