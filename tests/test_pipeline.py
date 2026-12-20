"""Fast checks for the pipeline's leak-free design, feature engineering, SQL guard and DAG wiring.

    python -m pytest -q
"""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "dags"), str(ROOT)]

from apex_ml import config  # noqa: E402
from apex_ml.features import ENGINEERED_COLUMNS, CreditFeatureEngineer, IQRClipper, build_model_pipeline  # noqa: E402
from apex_ml.preprocess import clean  # noqa: E402


def make_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        config.ID_COLUMN: np.arange(1, n + 1), "credit_limit": rng.integers(1, 50, n) * 10_000,
        "sex": rng.integers(1, 3, n), "education": rng.integers(0, 7, n), "marriage": rng.integers(0, 4, n),
        "age": rng.integers(21, 70, n),
        **{c: rng.integers(-2, 4, n) for c in config.STATUS_COLUMNS},
        **{c: rng.normal(40_000, 30_000, n).round() for c in config.BILL_COLUMNS},
        **{c: np.abs(rng.normal(3_000, 4_000, n)).round() for c in config.PAYMENT_COLUMNS},
    })
    frame[config.TARGET] = (frame["pay_status_1"] > 0).astype(int) | (rng.random(n) < 0.1)
    return frame


def test_engineer_is_stateless_and_complete():
    frame = make_frame()
    a = CreditFeatureEngineer().fit(frame.iloc[:50]).transform(frame[config.MODEL_INPUT_COLUMNS])
    b = CreditFeatureEngineer().transform(frame[config.MODEL_INPUT_COLUMNS])
    assert list(a.columns) == ENGINEERED_COLUMNS
    pd.testing.assert_frame_equal(a, b)
    assert not np.isinf(a.select_dtypes("number").to_numpy()).any()


def test_undocumented_codes_become_missing():
    frame = make_frame()
    cleaned, steps = clean(frame)
    assert cleaned["education"].dropna().isin([1, 2, 3, 4]).all()
    assert cleaned["marriage"].dropna().isin([1, 2, 3]).all()
    assert steps["education_codes_set_missing"] == int(frame["education"].isin([0, 5, 6]).sum())


def test_iqr_clipper_learns_fences_from_fit_data_only():
    train = pd.DataFrame({"x": [1.0, 2, 3, 4, 5, 6, 7, 8]})
    clipper = IQRClipper(factor=1.0).fit(train)
    out = clipper.transform(pd.DataFrame({"x": [1000.0, -1000.0, np.nan]}))
    assert out["x"].iloc[0] == clipper.upper_[0] and out["x"].iloc[1] == clipper.lower_[0]
    assert np.isnan(out["x"].iloc[2])


def test_model_pipeline_trains_and_scores_unseen_rows():
    from sklearn.linear_model import LogisticRegression
    frame = clean(make_frame())[0]
    pipe = build_model_pipeline(LogisticRegression(max_iter=500), k_best=10)
    pipe.fit(frame[config.MODEL_INPUT_COLUMNS].iloc[:300], frame[config.TARGET].iloc[:300])
    proba = pipe.predict_proba(frame[config.MODEL_INPUT_COLUMNS].iloc[300:])[:, 1]
    assert proba.shape[0] == len(frame) - 300 and ((proba >= 0) & (proba <= 1)).all()


def test_no_leakage_columns_in_model_input():
    assert not set(config.LEAKAGE_COLUMNS) & set(config.MODEL_INPUT_COLUMNS)


@pytest.mark.parametrize("sql", ["DELETE FROM dim_client", "select * from pg_user", "select 1; drop table x",
                                 "select * from secrets", "update fact_risk_score set probability = 0"])
def test_sql_guard_blocks_unsafe_queries(sql):
    from api.analyst import validate_sql
    with pytest.raises(ValueError):
        validate_sql(sql)


def test_sql_guard_allows_selects_and_adds_limit():
    from api.analyst import validate_sql
    out = validate_sql("SELECT segment, default_rate FROM v_default_by_segment WHERE dimension = 'education'")
    assert out.rstrip().endswith("LIMIT 200")


def test_dag_wiring():
    source = (ROOT / "dags" / "apex_credit_risk_dag.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    tasks = {f.name for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)
             and any(getattr(d, "id", getattr(getattr(d, "func", None), "id", None)) == "task" for d in f.decorator_list)}
    assert {"ingest", "validate", "preprocess", "train_model", "select_best", "evaluate", "explain",
            "load_star_schema", "load_ml_results", "publish_dashboard"} <= tasks
    assert "train_model.partial(prep=prep).expand(model_name=config.MODEL_NAMES)" in source
    assert '"retries": 2' in source
