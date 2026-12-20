"""Stage 6 - global and local interpretability: SHAP + permutation importance."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from . import config
from .features import pretty_feature
from .plotting import ACCENT, INK_2, MUTED, apply_style, plt, save
from .utils import jsonable, log, save_json

SHAP_SAMPLE = 1000
PERM_SAMPLE = 3000


def split_pipeline(pipeline):
    """(everything before the estimator, the estimator)."""
    return pipeline[:-1], pipeline[-1]


def _positive_class(values, base):
    values = values[1] if isinstance(values, list) else values
    values = np.asarray(values)
    if values.ndim == 3:  # (n, p, classes)
        values = values[..., 1]
    base = np.ravel(base)
    return values, float(base[-1])


def shap_values_for(model, matrix: pd.DataFrame, background: pd.DataFrame | None = None):
    """Return (values [n, p], base value, unit) for the positive (default) class."""
    name = type(model).__name__
    if name == "LogisticRegression":
        explainer = shap.LinearExplainer(model, background if background is not None else matrix)
        values, base = _positive_class(explainer.shap_values(matrix), explainer.expected_value)
        return values, base, "log-odds"
    try:
        explainer = shap.TreeExplainer(model)
        values, base = _positive_class(explainer.shap_values(matrix, check_additivity=False), explainer.expected_value)
        return values, base, "probability" if name == "RandomForestClassifier" else "log-odds"
    except Exception as exc:  # shap / booster version mismatch: use the booster's own TreeSHAP
        log.warning("shap.TreeExplainer failed (%s); using native contributions", exc)
        if name == "XGBClassifier":
            import xgboost as xgb
            contribs = model.get_booster().predict(xgb.DMatrix(matrix), pred_contribs=True)
        elif name == "LGBMClassifier":
            contribs = model.predict(matrix, pred_contrib=True)
        else:
            raise
        return np.asarray(contribs[:, :-1]), float(contribs[0, -1]), "log-odds"


def to_probability(log_odds: float) -> float:
    return float(1 / (1 + np.exp(-log_odds)))


def local_explanation(values_row, base_value, unit, feature_names, data_row, top=8) -> dict:
    order = np.argsort(-np.abs(values_row))
    output = base_value + float(np.sum(values_row))
    return {
        "unit": unit,
        "base_value": float(base_value),
        "output": output,
        "base_probability": to_probability(base_value) if unit == "log-odds" else float(base_value),
        "probability": to_probability(output) if unit == "log-odds" else output,
        "contributions": [{"feature": pretty_feature(feature_names[i]), "value": _display(data_row[i]),
                           "shap": float(values_row[i])} for i in order[:top]],
        "other_features": float(np.sum(values_row[order[top:]])),
    }


def _display(value):
    try:
        return round(float(value), 3)
    except (TypeError, ValueError):
        return str(value)


def explain(selection: dict, prep: dict, evaluation: dict | None = None) -> dict:
    config.ensure_dirs()
    apply_style()
    pipeline = joblib.load(selection["best_model_path"])
    pre, model = split_pipeline(pipeline)
    train = pd.read_csv(prep["train_path"])
    test = pd.read_csv(prep["test_path"])

    sample = test.sample(min(SHAP_SAMPLE, len(test)), random_state=config.RANDOM_STATE)
    matrix = pre.transform(sample[config.MODEL_INPUT_COLUMNS])
    background = pre.transform(train.sample(min(500, len(train)), random_state=1)[config.MODEL_INPUT_COLUMNS])
    background.to_csv(config.MODEL_DIR / "shap_background.csv", index=False)
    values, base_value, unit = shap_values_for(model, matrix, background)
    names = [pretty_feature(c) for c in matrix.columns]

    global_shap = (pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(axis=0),
                                 "mean_shap": values.mean(axis=0)})
                   .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    global_shap["rank"] = np.arange(1, len(global_shap) + 1)
    explanation = shap.Explanation(values=values, base_values=np.full(len(values), base_value),
                                   data=matrix.to_numpy(dtype=float), feature_names=names)

    plots = {}
    plt.figure()
    shap.plots.beeswarm(explanation, max_display=15, show=False)
    plt.title(f"SHAP summary - push towards default ({unit})", loc="left", fontweight="bold")
    plots["shap_beeswarm"] = save(plt.gcf(), config.PLOT_DIR / "shap_beeswarm.png")

    top = global_shap.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(top["feature"], top["mean_abs_shap"], color=[MUTED] * (len(top) - 3) + [ACCENT] * 3, height=0.6)
    ax.set_xlabel(f"Mean |SHAP value| ({unit})")
    ax.set_title("Global feature importance (SHAP)")
    ax.grid(axis="y", visible=False)
    plots["shap_bar"] = save(fig, config.PLOT_DIR / "shap_bar.png")

    for rank in (0, 1):
        feature = global_shap.iloc[rank]["feature"]
        column = names.index(feature)
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.scatter(matrix.iloc[:, column], values[:, column], s=10, alpha=0.4, color=ACCENT, edgecolors="none")
        ax.axhline(0, color=INK_2, lw=1)
        ax.set_xlabel(f"{feature} (standardised)")
        ax.set_ylabel(f"SHAP value ({unit})")
        ax.set_title(f"Dependence: {feature}")
        plots[f"shap_dependence_{rank + 1}"] = save(fig, config.PLOT_DIR / f"shap_dependence_{rank + 1}.png")

    # Local explanations: a caught defaulter, a missed defaulter, and a confidently good client.
    output = base_value + values.sum(axis=1)
    actual = sample[config.TARGET].to_numpy()
    threshold_out = np.log(selection["threshold"] / (1 - selection["threshold"])) if unit == "log-odds" else selection["threshold"]
    cases = {}
    defaulters, payers = np.where(actual == 1)[0], np.where(actual == 0)[0]
    cases["caught_defaulter"] = int(defaulters[np.argmax(output[defaulters])])
    missed = defaulters[output[defaulters] < threshold_out]
    cases["missed_defaulter"] = int(missed[np.argmin(output[missed])]) if len(missed) else int(defaulters[np.argmin(output[defaulters])])
    cases["reliable_payer"] = int(payers[np.argmin(output[payers])])
    local = []
    for label, row in cases.items():
        client = sample.iloc[row]
        plt.figure()
        shap.plots.waterfall(explanation[row], max_display=10, show=False)
        plt.title(f"{label.replace('_', ' ').title()} - client #{int(client[config.ID_COLUMN])}"
                  f" (actual: {'default' if client[config.TARGET] else 'paid'})", loc="left", fontsize=10)
        plots[f"shap_waterfall_{label}"] = save(plt.gcf(), config.PLOT_DIR / f"shap_waterfall_{label}.png")
        local.append({"case": label, "client_id": int(client[config.ID_COLUMN]), "actual": int(client[config.TARGET]),
                      "credit_limit": float(client["credit_limit"]), "age": int(client["age"]),
                      **local_explanation(values[row], base_value, unit, list(matrix.columns), matrix.iloc[row].to_numpy())})

    perm_rows = test.sample(min(PERM_SAMPLE, len(test)), random_state=7)
    perm = permutation_importance(pipeline, perm_rows[config.MODEL_INPUT_COLUMNS], perm_rows[config.TARGET],
                                  scoring="roc_auc", n_repeats=5, random_state=config.RANDOM_STATE, n_jobs=1)
    permutation = (pd.DataFrame({"feature": config.MODEL_INPUT_COLUMNS, "importance_mean": perm.importances_mean,
                                 "importance_std": perm.importances_std})
                   .sort_values("importance_mean", ascending=False).reset_index(drop=True))
    fig, ax = plt.subplots(figsize=(7, 4.6))
    shown = permutation.head(12).iloc[::-1]
    ax.barh(shown["feature"], shown["importance_mean"], xerr=shown["importance_std"], color=ACCENT, height=0.6,
            error_kw={"ecolor": INK_2, "lw": 1})
    ax.set_xlabel("ROC-AUC drop when the column is shuffled")
    ax.set_title("Permutation importance (raw inputs, test set)")
    ax.grid(axis="y", visible=False)
    plots["permutation_importance"] = save(fig, config.PLOT_DIR / "permutation_importance.png")

    report = {
        "winner": selection["winner"], "explainer": type(model).__name__, "unit": unit,
        "base_value": base_value, "shap_sample": int(len(sample)),
        "global_shap": global_shap.head(25).to_dict(orient="records"),
        "permutation_importance": permutation.to_dict(orient="records"),
        "local_explanations": local, "plots": plots,
    }
    save_json(report, config.REPORT_DIR / "explainability.json")
    log.info("Top SHAP features: %s", ", ".join(global_shap.head(5)["feature"]))
    return jsonable({"report_path": str(config.REPORT_DIR / "explainability.json"),
                     "top_features": global_shap.head(5)["feature"].tolist()})
