"""Stage 8 - publish one compact JSON document the APEX dashboard reads."""
from __future__ import annotations

import pandas as pd

from . import config
from .features import FEATURE_GLOSSARY
from .utils import jsonable, load_json, log, save_json, utc_now
from .warehouse import analytics, get_engine


def publish_dashboard(run_key: str, manifest: dict, prep: dict, selection: dict, evaluation: dict,
                      explanation: dict, warehouse: dict | None = None) -> dict:
    quality = load_json(config.REPORT_DIR / "data_quality.json")
    prep_report = load_json(config.REPORT_DIR / "preprocess_report.json")
    eval_report = load_json(evaluation["report_path"])
    explain_report = load_json(explanation["report_path"])
    try:
        warehouse_view = analytics(get_engine())
    except Exception as exc:  # the dashboard still renders model results if the warehouse is unreachable
        log.warning("Warehouse analytics unavailable: %s", exc)
        warehouse_view = {"error": str(exc)}

    scored = pd.read_csv(eval_report["predictions_path"])
    histogram = pd.cut(scored["probability"], bins=[i / 20 for i in range(21)], include_lowest=True)
    distribution = (scored.groupby([histogram, "actual"], observed=False).size().unstack(fill_value=0)
                    .reindex(columns=[0, 1], fill_value=0))
    test_metrics = eval_report["test_metrics"]

    dashboard = {
        "generated_at": utc_now(),
        "run_key": run_key,
        "dataset": {
            "name": "Default of Credit Card Clients (UCI #350)",
            "source": manifest["source"], "raw_rows": manifest["rows"], "raw_columns": manifest["columns"],
            "clean_rows": prep_report["cleaning_steps"]["clean_rows"], "cleaning_steps": prep_report["cleaning_steps"],
            "default_rate": manifest["default_rate"], "n_train": prep["n_train"], "n_test": prep["n_test"],
            "n_engineered_features": prep_report["n_engineered_features"],
            "n_encoded_features": prep_report["n_encoded_features"],
            "quality_checks": quality["checks"], "undocumented_codes": quality["undocumented_category_codes"],
            "negative_bill_cells": quality["negative_bill_cells"],
        },
        "pipeline": {"dag_id": config.DAG_ID, "cv_folds": config.CV_FOLDS, "search_iter": config.SEARCH_ITER,
                     "selection_rule": selection["selection_rule"]},
        "winner": {"model": selection["winner"], "label": selection["winner_label"],
                   "auc_gain_vs_baseline": selection["auc_gain_vs_baseline"], **test_metrics,
                   "confusion_matrix": eval_report["confusion_matrix"],
                   "at_0_5": eval_report["test_metrics_at_0_5"]},
        "leaderboard": [
            {**{k: e[k] for k in ("model", "label", "family", "is_baseline", "cv_roc_auc", "cv_roc_auc_std",
                                    "cv_average_precision", "search_seconds", "best_params")},
             **{f"test_{k}": v for k, v in next(c for c in eval_report["comparison"] if c["model"] == e["model"]).items()
                if k in ("roc_auc", "pr_auc", "f1", "precision", "recall", "brier")}}
            for e in selection["leaderboard"]
        ],
        "prevalence": eval_report["prevalence"],
        "curves": eval_report["curves"],
        "calibration": eval_report["calibration"],
        "score_distribution": [{"bin": f"{max(iv.left, 0):.2f}-{iv.right:.2f}", "paid": int(r[0]), "defaulted": int(r[1])}
                               for iv, r in distribution.iterrows()],
        "risk_tiers": eval_report["risk_tiers"],
        "error_by_segment": eval_report["error_by_segment"],
        "missed_defaulters": eval_report["missed_defaulters"],
        "false_alarms": eval_report["false_alarms"],
        "shap_unit": explain_report["unit"],
        "global_shap": explain_report["global_shap"][:15],
        "permutation_importance": explain_report["permutation_importance"],
        "local_explanations": explain_report["local_explanations"],
        "glossary": FEATURE_GLOSSARY,
        "warehouse": warehouse_view,
    }
    path = save_json(dashboard, config.ARTIFACT_DIR / "dashboard.json")
    log.info("Dashboard data published to %s", path)
    return jsonable({"path": str(path), "winner": selection["winner"]})
