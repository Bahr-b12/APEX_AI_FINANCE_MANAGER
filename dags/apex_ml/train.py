"""Stage 4 - tune one model family with RandomizedSearchCV over StratifiedKFold, then pick the winner."""
from __future__ import annotations

import shutil
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier

from . import config
from .features import build_model_pipeline
from .utils import jsonable, log, save_json, utc_now

MODEL_INFO = {
    "logistic_baseline": {"label": "Logistic regression", "family": "Linear", "is_baseline": True},
    "random_forest": {"label": "Random Forest", "family": "Bagged trees", "is_baseline": False},
    "xgboost": {"label": "XGBoost", "family": "Gradient boosting", "is_baseline": False},
    "lightgbm": {"label": "LightGBM", "family": "Gradient boosting", "is_baseline": False},
}
SCORING = {"roc_auc": "roc_auc", "average_precision": "average_precision", "f1": "f1",
           "neg_brier": "neg_brier_score"}


def _k_options(n_features: int) -> list:
    return [k for k in (15, 25, 35) if k < n_features] + ["all"]


def model_space(name: str, n_features: int, pos_weight: float):
    """Estimator and search space for one family; keys address steps of the full pipeline."""
    ks = _k_options(n_features)
    jobs = config.N_JOBS
    if name == "logistic_baseline":
        return LogisticRegression(max_iter=2000, solver="lbfgs"), {
            "select__k": ks, "model__C": loguniform(1e-3, 1e2), "model__class_weight": [None, "balanced"]}
    if name == "random_forest":
        return RandomForestClassifier(random_state=config.RANDOM_STATE, n_jobs=jobs), {
            "select__k": ks,
            "model__class_weight": [None, "balanced_subsample"],
            "model__n_estimators": randint(200, 450),
            "model__max_depth": [6, 10, 14, None],
            "model__min_samples_leaf": randint(5, 60),
            "model__max_features": [0.2, 0.35, 0.5, "sqrt"],
        }
    if name == "xgboost":
        return XGBClassifier(random_state=config.RANDOM_STATE, n_jobs=jobs, tree_method="hist",
                             eval_metric="logloss", verbosity=0), {
            "select__k": ks,
            "model__n_estimators": randint(200, 700),
            "model__learning_rate": loguniform(0.01, 0.15),
            "model__max_depth": randint(2, 7),
            "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.5, 0.5),
            "model__min_child_weight": randint(1, 20),
            "model__reg_lambda": loguniform(0.1, 20),
            # Class imbalance (22% defaults) is handled by the tuned decision threshold; re-weighting
            # stays a hyper-parameter so the search can trade calibration for recall.
            "model__scale_pos_weight": [1.0, 1.0, float(np.sqrt(pos_weight)), float(pos_weight)],
        }
    if name == "lightgbm":
        return LGBMClassifier(random_state=config.RANDOM_STATE, n_jobs=jobs, verbose=-1), {
            "select__k": ks,
            "model__n_estimators": randint(200, 700),
            "model__learning_rate": loguniform(0.01, 0.15),
            "model__num_leaves": randint(8, 64),
            "model__min_child_samples": randint(20, 150),
            "model__subsample": uniform(0.6, 0.4),
            "model__subsample_freq": [1],
            "model__colsample_bytree": uniform(0.5, 0.5),
            "model__reg_lambda": loguniform(0.01, 20),
            "model__class_weight": [None, "balanced"],
        }
    raise ValueError(f"Unknown model {name}")


def _cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)


def train_model(name: str, prep: dict) -> dict:
    """Tune one family. Called once per family by Airflow dynamic task mapping."""
    config.ensure_dirs()
    train = pd.read_csv(prep["train_path"])
    X, y = train[config.MODEL_INPUT_COLUMNS], train[config.TARGET]
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))

    estimator, space = model_space(name, prep["n_encoded_features"], pos_weight)
    search = RandomizedSearchCV(
        build_model_pipeline(estimator), param_distributions=space, n_iter=config.SEARCH_ITER, cv=_cv(),
        scoring=SCORING, refit=config.SELECTION_METRIC, random_state=config.RANDOM_STATE,
        n_jobs=1, error_score="raise", return_train_score=True,
    )
    started = time.perf_counter()
    log.info("Tuning %s: %d candidates x %d stratified folds", name, config.SEARCH_ITER, config.CV_FOLDS)
    search.fit(X, y)
    seconds = time.perf_counter() - started

    best, cv = search.best_index_, search.cv_results_
    result = {
        "model": name, **MODEL_INFO[name],
        "cv_roc_auc": float(cv["mean_test_roc_auc"][best]),
        "cv_roc_auc_std": float(cv["std_test_roc_auc"][best]),
        "cv_average_precision": float(cv["mean_test_average_precision"][best]),
        "cv_f1_at_0_5": float(cv["mean_test_f1"][best]),
        "cv_brier": float(-cv["mean_test_neg_brier"][best]),
        "train_roc_auc": float(cv["mean_train_roc_auc"][best]),
        "best_params": {k: (v if isinstance(v, (int, float, str)) or v is None else str(v))
                        for k, v in search.best_params_.items()},
        "n_candidates": int(len(cv["params"])),
        "search_seconds": round(seconds, 1),
        "model_path": str(config.MODEL_DIR / f"{name}.joblib"),
        "trained_at": utc_now(),
    }
    joblib.dump(search.best_estimator_, result["model_path"])
    pd.DataFrame({
        "params": [str(p) for p in cv["params"]], "cv_roc_auc": cv["mean_test_roc_auc"],
        "cv_roc_auc_std": cv["std_test_roc_auc"], "cv_average_precision": cv["mean_test_average_precision"],
        "fit_seconds": cv["mean_fit_time"],
    }).sort_values("cv_roc_auc", ascending=False).to_csv(config.REPORT_DIR / f"cv_trials_{name}.csv", index=False)
    save_json(result, config.REPORT_DIR / f"cv_result_{name}.json")
    log.info("%s best CV ROC-AUC %.4f (+/- %.4f) in %.0fs", name, result["cv_roc_auc"], result["cv_roc_auc_std"], seconds)
    return jsonable(result)


def tune_threshold(model_path: str, prep: dict) -> dict:
    """Pick the decision threshold that maximises F1 on out-of-fold training predictions (never the test set)."""
    train = pd.read_csv(prep["train_path"])
    pipeline = joblib.load(model_path)
    proba = cross_val_predict(pipeline, train[config.MODEL_INPUT_COLUMNS], train[config.TARGET], cv=_cv(),
                              method="predict_proba", n_jobs=1)[:, 1]
    precision, recall, thresholds = precision_recall_curve(train[config.TARGET], proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-9, None)
    best = int(np.nanargmax(f1[:-1]))
    return {"threshold": float(thresholds[best]), "oof_f1": float(f1[best]),
            "oof_f1_at_0_5": float(f1_score(train[config.TARGET], proba >= 0.5))}


def select_best(results: list[dict], prep: dict) -> dict:
    """Winner = highest mean CV ROC-AUC. The test set is not consulted for selection or the threshold."""
    results = sorted(results, key=lambda r: r["cv_roc_auc"], reverse=True)
    winner = results[0]
    baseline = next((r for r in results if r.get("is_baseline")), None)
    best_path = config.MODEL_DIR / "best_model.joblib"
    shutil.copyfile(winner["model_path"], best_path)
    threshold = tune_threshold(str(best_path), prep)
    card = {
        "winner": winner["model"],
        "winner_label": winner["label"],
        "best_model_path": str(best_path),
        "cv_roc_auc": winner["cv_roc_auc"],
        "threshold": threshold["threshold"],
        "threshold_detail": threshold,
        "auc_gain_vs_baseline": float(winner["cv_roc_auc"] - baseline["cv_roc_auc"]) if baseline else None,
        "leaderboard": results,
        "selected_at": utc_now(),
        "selection_rule": f"highest mean ROC-AUC over {config.CV_FOLDS}-fold stratified CV; "
                          "decision threshold maximises out-of-fold F1 on the training set",
    }
    save_json(card, config.REPORT_DIR / "model_selection.json")
    log.info("Winner: %s (CV ROC-AUC %.4f), threshold %.3f", winner["model"], winner["cv_roc_auc"], card["threshold"])
    return jsonable(card)
