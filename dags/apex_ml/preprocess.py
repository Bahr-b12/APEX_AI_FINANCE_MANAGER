"""Stage 3 - clean, stratified split, and fit the preprocessing pipeline on training rows only."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config
from .features import build_preprocessor, pretty_feature
from .utils import jsonable, log, save_json


def clean(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Row-level cleaning that learns nothing from the data, so it is safe before the split."""
    steps = {"raw_rows": int(len(frame))}
    frame = frame.drop_duplicates(subset=config.ID_COLUMN).copy()
    steps["after_id_dedup"] = int(len(frame))

    # Undocumented category codes become missing values; the pipeline imputes them later
    # with statistics learned on the training folds only.
    steps["education_codes_set_missing"] = int(frame["education"].isin([0, 5, 6]).sum())
    steps["marriage_codes_set_missing"] = int((frame["marriage"] == 0).sum())
    frame["education"] = frame["education"].where(frame["education"].isin([1, 2, 3, 4]))
    frame["marriage"] = frame["marriage"].where(frame["marriage"].isin([1, 2, 3]))

    # Identical clients with identical outcomes add no information and would straddle the split.
    duplicated = frame.duplicated(subset=config.MODEL_INPUT_COLUMNS + [config.TARGET])
    steps["exact_duplicate_profiles_removed"] = int(duplicated.sum())
    frame = frame[~duplicated].reset_index(drop=True)
    steps["clean_rows"] = int(len(frame))
    steps["default_rate"] = float(frame[config.TARGET].mean())
    return frame, steps


def preprocess(manifest: dict, quality: dict | None = None) -> dict:
    config.ensure_dirs()
    frame, steps = clean(pd.read_csv(manifest["path"]))

    train, test = train_test_split(frame, test_size=config.TEST_SIZE, stratify=frame[config.TARGET],
                                   random_state=config.RANDOM_STATE)
    assert not set(train[config.ID_COLUMN]) & set(test[config.ID_COLUMN]), "client in both splits"
    assert not set(config.LEAKAGE_COLUMNS) & set(config.MODEL_INPUT_COLUMNS), "leakage column in model input"

    paths = {name: config.PROCESSED_DIR / f"{name}.csv" for name in ("clean", "train", "test")}
    frame.to_csv(paths["clean"], index=False)
    train.to_csv(paths["train"], index=False)
    test.to_csv(paths["test"], index=False)

    # Fit on the training rows ONLY, then apply to both sets.
    preprocessor = build_preprocessor()
    train_matrix = preprocessor.fit_transform(train[config.MODEL_INPUT_COLUMNS], train[config.TARGET])
    test_matrix = preprocessor.transform(test[config.MODEL_INPUT_COLUMNS])
    joblib.dump(preprocessor, config.MODEL_DIR / "preprocessor.joblib")
    train_matrix.assign(**{config.TARGET: train[config.TARGET].values}).to_csv(
        config.PROCESSED_DIR / "train_features.csv", index=False)
    test_matrix.assign(**{config.TARGET: test[config.TARGET].values}).to_csv(
        config.PROCESSED_DIR / "test_features.csv", index=False)

    clipper = preprocessor.named_steps["columns"].named_transformers_["num"].named_steps["clip"]
    engineered = preprocessor.named_steps["engineer"].transform(train[config.MODEL_INPUT_COLUMNS])
    values = engineered[list(clipper.feature_names_in_)].to_numpy(dtype=float)
    clipped = np.sum((values < clipper.lower_) | (values > clipper.upper_), axis=0)
    report = {
        "cleaning_steps": steps,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "train_default_rate": float(train[config.TARGET].mean()),
        "test_default_rate": float(test[config.TARGET].mean()),
        "n_raw_inputs": len(config.MODEL_INPUT_COLUMNS),
        "n_engineered_features": int(engineered.shape[1]),
        "n_encoded_features": int(train_matrix.shape[1]),
        "encoded_features": [pretty_feature(c) for c in train_matrix.columns],
        "missing_after_engineering_pct": engineered.isna().mean().mul(100).round(2)
        .loc[lambda s: s > 0].sort_values(ascending=False).to_dict(),
        "iqr_fences": {n: [float(lo), float(hi)] for n, lo, hi in
                       zip(clipper.feature_names_in_, clipper.lower_, clipper.upper_)},
        "clipped_values_train": {n: int(c) for n, c in zip(clipper.feature_names_in_, clipped) if c},
    }
    save_json(report, config.REPORT_DIR / "preprocess_report.json")
    log.info("Train %d / test %d rows (default %.1f%% / %.1f%%); %d engineered -> %d encoded features",
             len(train), len(test), 100 * report["train_default_rate"], 100 * report["test_default_rate"],
             engineered.shape[1], train_matrix.shape[1])
    return jsonable({
        "clean_path": str(paths["clean"]), "train_path": str(paths["train"]), "test_path": str(paths["test"]),
        "preprocessor_path": str(config.MODEL_DIR / "preprocessor.joblib"),
        "n_train": len(train), "n_test": len(test), "n_encoded_features": int(train_matrix.shape[1]),
    })
