"""Stage 5 - score every tuned model on the held-out test set and analyse the winner's errors."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)

from . import config
from .features import EDUCATION, MARRIAGE
from .plotting import ACCENT, INK_2, MUTED, SERIES, apply_style, plt, save
from .utils import jsonable, log, save_json

TIERS = [(0.0, 0.10, "Low"), (0.10, 0.25, "Guarded"), (0.25, 0.50, "Elevated"), (0.50, 1.01, "High")]


def risk_tier(probability: float) -> str:
    return next(label for lo, hi, label in TIERS if lo <= probability < hi)


def metrics(y_true, proba, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "brier": float(brier_score_loss(y_true, proba)),
        "threshold": float(threshold),
    }


def _downsample(x, y, points=120):
    idx = np.unique(np.linspace(0, len(x) - 1, min(points, len(x))).astype(int))
    return [{"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)} for i in idx]


def segments(test: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "education": test["education"].map(EDUCATION).fillna("unknown"),
        "marriage": test["marriage"].map(MARRIAGE).fillna("unknown"),
        "age_band": pd.cut(test["age"], [0, 25, 35, 45, 55, 120], labels=["<=25", "26-35", "36-45", "46-55", "56+"]).astype(str),
        "limit_band": pd.cut(test["credit_limit"], [0, 50_000, 100_000, 200_000, 400_000, 10_000_000],
                             labels=["<=50k", "50-100k", "100-200k", "200-400k", ">400k"]).astype(str),
        "latest_status": test["pay_status_1"].clip(-2, 3).map(
            {-2: "no use", -1: "paid in full", 0: "revolving", 1: "1 month late", 2: "2 months late", 3: "3+ months late"}),
    }, index=test.index)


def evaluate(selection: dict, prep: dict) -> dict:
    config.ensure_dirs()
    apply_style()
    test = pd.read_csv(prep["test_path"])
    X_test, y_test = test[config.MODEL_INPUT_COLUMNS], test[config.TARGET].to_numpy()
    threshold = selection["threshold"]

    comparison, curves = [], {}
    prevalence = float(y_test.mean())
    comparison.append({"model": "no_skill", "label": "No-skill reference", "cv_roc_auc": None,
                       "roc_auc": 0.5, "pr_auc": prevalence})
    for entry in selection["leaderboard"]:
        proba_m = joblib.load(entry["model_path"]).predict_proba(X_test)[:, 1]
        comparison.append({"model": entry["model"], "label": entry["label"], "cv_roc_auc": entry["cv_roc_auc"],
                           **metrics(y_test, proba_m, threshold if entry["model"] == selection["winner"] else 0.5)})
        fpr, tpr, _ = roc_curve(y_test, proba_m)
        prec, rec, _ = precision_recall_curve(y_test, proba_m)
        curves[entry["model"]] = {"label": entry["label"], "roc": _downsample(fpr, tpr),
                                  "pr": _downsample(rec[::-1], prec[::-1])}

    best = joblib.load(selection["best_model_path"])
    proba = best.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    test_metrics = metrics(y_test, proba, threshold)
    test_metrics_at_0_5 = metrics(y_test, proba, 0.5)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

    seg = segments(test)
    scored = pd.concat([test[[config.ID_COLUMN, "credit_limit", "age", "pay_status_1"]].reset_index(drop=True),
                        seg.reset_index(drop=True)], axis=1)
    scored["actual"] = y_test
    scored["probability"] = proba
    scored["predicted"] = pred
    scored["risk_tier"] = [risk_tier(p) for p in proba]
    scored["outcome"] = np.select(
        [(pred == 1) & (y_test == 1), (pred == 0) & (y_test == 0), (pred == 1) & (y_test == 0)],
        ["TP", "TN", "FP"], "FN")
    scored.to_csv(config.REPORT_DIR / "test_predictions.csv", index=False)

    def by(column):
        g = scored.groupby(column)
        frame = pd.DataFrame({
            "n": g.size(), "default_rate": g["actual"].mean(), "mean_probability": g["probability"].mean(),
            "recall": g.apply(lambda d: (d["predicted"][d["actual"] == 1] == 1).mean() if (d["actual"] == 1).any() else np.nan),
            "false_positive_rate": g.apply(lambda d: (d["predicted"][d["actual"] == 0] == 1).mean()),
        }).reset_index().rename(columns={column: "segment"})
        return frame.round(4).to_dict(orient="records")

    error_by_segment = {c: by(c) for c in ("education", "age_band", "limit_band", "latest_status", "marriage")}
    tier_order = [t[2] for t in TIERS]
    tiers = (scored.groupby("risk_tier").agg(n=("actual", "size"), default_rate=("actual", "mean"),
                                              mean_probability=("probability", "mean"))
             .reindex(tier_order).dropna(how="all").reset_index().round(4))
    missed = scored[scored["outcome"] == "FN"].nsmallest(8, "probability").round(4)
    false_alarms = scored[scored["outcome"] == "FP"].nlargest(8, "probability").round(4)
    frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10, strategy="quantile")

    plots = {}
    # 1. ROC curves of every model.
    fig, ax = plt.subplots(figsize=(5.4, 5))
    for i, (name, curve) in enumerate(curves.items()):
        winner = name == selection["winner"]
        auc = next(c["roc_auc"] for c in comparison if c["model"] == name)
        ax.plot([p["x"] for p in curve["roc"]], [p["y"] for p in curve["roc"]],
                color=ACCENT if winner else SERIES[i % len(SERIES)], lw=2.4 if winner else 1.4,
                label=f"{curve['label']} (AUC {auc:.3f})", alpha=1 if winner else 0.8)
    ax.plot([0, 1], [0, 1], color=INK_2, ls="--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves - held-out test set")
    ax.legend(loc="lower right", fontsize=8)
    plots["roc_curves"] = save(fig, config.PLOT_DIR / "roc_curves.png")

    # 2. Precision-recall curves.
    fig, ax = plt.subplots(figsize=(5.4, 5))
    for i, (name, curve) in enumerate(curves.items()):
        winner = name == selection["winner"]
        ap = next(c["pr_auc"] for c in comparison if c["model"] == name)
        ax.plot([p["x"] for p in curve["pr"]], [p["y"] for p in curve["pr"]],
                color=ACCENT if winner else SERIES[i % len(SERIES)], lw=2.4 if winner else 1.4,
                label=f"{curve['label']} (AP {ap:.3f})", alpha=1 if winner else 0.8)
    ax.axhline(prevalence, color=INK_2, ls="--", lw=1)
    ax.text(0.99, prevalence + 0.01, f"no skill = default rate {prevalence:.2f}", ha="right", fontsize=8, color=INK_2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curves")
    ax.legend(loc="upper right", fontsize=8)
    plots["pr_curves"] = save(fig, config.PLOT_DIR / "pr_curves.png")

    # 3. Confusion matrix of the winner at the tuned threshold.
    fig, ax = plt.subplots(figsize=(4.4, 3.9))
    matrix = np.array([[tn, fp], [fn, tp]])
    ax.imshow(matrix, cmap="Oranges")
    for (r, c), value in np.ndenumerate(matrix):
        ax.text(c, r, f"{value:,}\n{value / matrix.sum():.1%}", ha="center", va="center",
                color="white" if value > matrix.max() / 2 else "#191919", fontsize=11, fontweight="bold")
    ax.set_xticks([0, 1], ["Predicted: pays", "Predicted: defaults"])
    ax.set_yticks([0, 1], ["Actual: pays", "Actual: defaults"])
    ax.grid(False)
    ax.set_title(f"Confusion matrix (threshold {threshold:.2f})")
    plots["confusion_matrix"] = save(fig, config.PLOT_DIR / "confusion_matrix.png")

    # 4. Calibration.
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.plot([0, 1], [0, 1], color=INK_2, ls="--", lw=1, label="perfect calibration")
    ax.plot(mean_pred, frac_pos, marker="o", color=ACCENT, lw=2, label=selection["winner_label"])
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed default rate")
    ax.set_title(f"Calibration (Brier {test_metrics['brier']:.3f})")
    ax.legend(fontsize=8)
    plots["calibration"] = save(fig, config.PLOT_DIR / "calibration.png")

    # 5. Model comparison: CV vs test ROC-AUC.
    table = pd.DataFrame([c for c in comparison if c["model"] != "no_skill"]).sort_values("roc_auc")
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ypos = np.arange(len(table))
    colors = [ACCENT if m == selection["winner"] else MUTED for m in table["model"]]
    ax.barh(ypos + 0.18, table["cv_roc_auc"], height=0.34, color=colors, alpha=0.45, label="Stratified CV ROC-AUC")
    ax.barh(ypos - 0.18, table["roc_auc"], height=0.34, color=colors, label="Held-out test ROC-AUC")
    for y, value in zip(ypos - 0.18, table["roc_auc"]):
        ax.text(value + 0.003, y, f"{value:.3f}", va="center", fontsize=8, color=INK_2)
    ax.set_xlim(0.5, max(table["roc_auc"].max(), table["cv_roc_auc"].max()) + 0.04)
    ax.set_yticks(ypos, table["label"])
    ax.set_xlabel("ROC-AUC (higher is better; 0.5 = coin flip)")
    ax.set_title("Model comparison")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    plots["model_comparison"] = save(fig, config.PLOT_DIR / "model_comparison.png")

    # 6. Score distribution by actual outcome.
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bins = np.linspace(0, 1, 41)
    ax.hist(proba[y_test == 0], bins=bins, color=MUTED, alpha=0.8, label="Paid (actual)")
    ax.hist(proba[y_test == 1], bins=bins, color=ACCENT, alpha=0.75, label="Defaulted (actual)")
    ax.axvline(threshold, color=INK_2, ls="--", lw=1)
    ax.text(threshold + 0.01, ax.get_ylim()[1] * 0.9, f"threshold {threshold:.2f}", fontsize=8, color=INK_2)
    ax.set_xlabel("Predicted probability of default")
    ax.set_ylabel("Clients")
    ax.set_title("Score distribution by actual outcome")
    ax.legend(fontsize=8)
    plots["score_distribution"] = save(fig, config.PLOT_DIR / "score_distribution.png")

    # 7. Recall (share of defaulters caught) by latest repayment status.
    status = pd.DataFrame(error_by_segment["latest_status"])
    order = ["no use", "paid in full", "revolving", "1 month late", "2 months late", "3+ months late"]
    status = status.set_index("segment").reindex([o for o in order if o in set(status["segment"])])
    fig, ax = plt.subplots(figsize=(7, 3.3))
    ax.bar(status.index, status["default_rate"], color=MUTED, width=0.55, label="Actual default rate")
    ax.plot(status.index, status["recall"], color=ACCENT, marker="o", lw=2, label="Recall (defaulters caught)")
    ax.set_ylim(0, 1)
    ax.set_title("Error analysis by September repayment status")
    ax.legend(fontsize=8, loc="upper left")
    ax.tick_params(axis="x", labelsize=8)
    plots["error_by_status"] = save(fig, config.PLOT_DIR / "error_by_status.png")

    report = {
        "winner": selection["winner"], "winner_label": selection["winner_label"],
        "test_metrics": test_metrics, "test_metrics_at_0_5": test_metrics_at_0_5,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "comparison": comparison, "curves": curves, "prevalence": prevalence,
        "calibration": [{"x": round(float(a), 4), "y": round(float(b), 4)} for a, b in zip(mean_pred, frac_pos)],
        "error_by_segment": error_by_segment, "risk_tiers": tiers.to_dict(orient="records"),
        "missed_defaulters": missed.to_dict(orient="records"),
        "false_alarms": false_alarms.to_dict(orient="records"),
        "predictions_path": str(config.REPORT_DIR / "test_predictions.csv"), "plots": plots,
    }
    save_json(report, config.REPORT_DIR / "evaluation.json")
    log.info("Test ROC-AUC %.4f | PR-AUC %.4f | F1 %.4f | recall %.3f @ %.3f",
             test_metrics["roc_auc"], test_metrics["pr_auc"], test_metrics["f1"], test_metrics["recall"], threshold)
    return jsonable({"report_path": str(config.REPORT_DIR / "evaluation.json"), "test_metrics": test_metrics,
                     "predictions_path": report["predictions_path"]})
