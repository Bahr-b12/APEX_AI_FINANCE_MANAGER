"""Stage 2 - data-quality gate. A failed check raises, so Airflow marks the task failed and retries."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .utils import jsonable, log, save_json


def validate(manifest: dict) -> dict:
    frame = pd.read_csv(manifest["path"])
    expected = set(config.RENAME.values())
    status = frame[config.STATUS_COLUMNS]
    amounts = frame[config.BILL_COLUMNS + config.PAYMENT_COLUMNS]

    checks = {
        "schema_complete": expected.issubset(frame.columns),
        "enough_rows": len(frame) >= 25_000,
        "no_null_cells": bool(frame.notna().all().all()),
        "target_binary": set(frame[config.TARGET].unique()) <= {0, 1},
        "default_rate_plausible": 0.05 <= float(frame[config.TARGET].mean()) <= 0.5,
        "ids_unique": bool(frame[config.ID_COLUMN].is_unique),
        "credit_limit_positive": bool((frame["credit_limit"] > 0).all()),
        "age_adult": bool(frame["age"].between(18, 100).all()),
        "status_codes_in_range": bool(status.isin(range(-2, 10)).all().all()),
        "payments_non_negative": bool((frame[config.PAYMENT_COLUMNS] >= 0).all().all()),
    }

    undocumented = {
        "education_codes_0_5_6": int(frame["education"].isin([0, 5, 6]).sum()),
        "marriage_code_0": int((frame["marriage"] == 0).sum()),
    }
    q1, q3 = amounts.quantile(0.25), amounts.quantile(0.75)
    iqr = q3 - q1
    outliers = ((amounts < q1 - 3 * iqr) | (amounts > q3 + 3 * iqr)).sum()
    report = {
        "rows": int(len(frame)),
        "columns": int(frame.shape[1]),
        "checks": checks,
        "passed": all(checks.values()),
        "default_rate": float(frame[config.TARGET].mean()),
        "undocumented_category_codes": undocumented,
        "negative_bill_cells": int((frame[config.BILL_COLUMNS] < 0).sum().sum()),
        "duplicate_feature_rows": int(frame.duplicated(subset=config.MODEL_INPUT_COLUMNS).sum()),
        "extreme_outliers_3iqr": outliers.to_dict(),
        "skewness": amounts.skew().round(2).replace({np.nan: None}).to_dict(),
        "leakage_columns_excluded": config.LEAKAGE_COLUMNS,
    }
    save_json(report, config.REPORT_DIR / "data_quality.json")
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"Data-quality checks failed: {failed}")
    log.info("All %d data-quality checks passed; undocumented codes %s", len(checks), undocumented)
    return jsonable({"report_path": str(config.REPORT_DIR / "data_quality.json"), "checks": checks})
