"""Run every DAG stage in order without Airflow (same functions the Airflow tasks call).

    python scripts/run_pipeline_local.py                # full run
    python scripts/run_pipeline_local.py --fast         # 3 candidates x 3 folds, for a quick smoke test

Useful on Windows, where Airflow itself cannot run natively, and in CI.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dags"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="tiny search for a smoke test")
    parser.add_argument("--offline", action="store_true", help="skip downloads, use the committed snapshot")
    args = parser.parse_args()
    if args.fast:
        os.environ.setdefault("APEX_SEARCH_ITER", "3")
        os.environ.setdefault("APEX_CV_FOLDS", "3")
    if args.offline:
        os.environ["APEX_OFFLINE"] = "1"

    from apex_ml import config
    from apex_ml.evaluate import evaluate
    from apex_ml.explain import explain
    from apex_ml.ingest import ingest
    from apex_ml.preprocess import preprocess
    from apex_ml.publish import publish_dashboard
    from apex_ml.quality import validate
    from apex_ml.train import select_best, train_model
    from apex_ml.warehouse import load_ml_results, load_star_schema

    run_key = "local__" + datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    timings = {}

    def stage(name, fn, *a):
        start = time.perf_counter()
        print(f"\n=== {name} ===", flush=True)
        out = fn(*a)
        timings[name] = round(time.perf_counter() - start, 1)
        return out

    manifest = stage("ingest", ingest)
    quality = stage("validate", validate, manifest)
    prep = stage("preprocess", preprocess, manifest, quality)
    star = stage("load_star_schema", load_star_schema, prep)
    results = [stage(f"train_model[{name}]", train_model, name, prep) for name in config.MODEL_NAMES]
    selection = stage("select_best", select_best, results, prep)
    evaluation = stage("evaluate", evaluate, selection, prep)
    explanation = stage("explain", explain, selection, prep)
    warehouse = stage("load_ml_results", load_ml_results, run_key, prep, selection, evaluation, explanation,
                      manifest)
    stage("publish_dashboard", publish_dashboard, run_key, manifest, prep, selection, evaluation, explanation,
          warehouse)

    print("\nStage timings (s):", timings)
    print("Winner:", selection["winner"], "| test:", evaluation["test_metrics"])
    print("Warehouse:", warehouse["counts"])


if __name__ == "__main__":
    main()
