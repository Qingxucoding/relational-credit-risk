"""Fixed CPU Logistic pipeline, training-only preprocessing and audit helpers."""
from pathlib import Path
import os
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / ".runtime/logistic_cpu"))
sys.path.insert(0, str(ROOT / "stage2"))
sys.path.insert(0, str(ROOT / "stage3/B0_v1"))
import hashlib
import json
import ctypes
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, log_loss, average_precision_score, brier_score_loss
from protocol_guards import check_training_scope, check_predictor_schema, authorize_labels, ProtocolViolation


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def rows_digest(rows):
    return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def object_nan(data):
    """Row-local representation conversion; no vocabulary/statistic fit."""
    array = np.asarray(data, dtype=object).copy()
    array[pd.isna(array)] = np.nan
    return array


def make_preprocessor(numeric, categorical):
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("median", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("standardize", StandardScaler(with_mean=True, with_std=True, copy=False)),
        ]), numeric),
        ("categorical", Pipeline([
            ("object_nan", FunctionTransformer(object_nan, feature_names_out="one-to-one")),
            ("missing", SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True)),
            ("onehot", OneHotEncoder(min_frequency=0.001, handle_unknown="infrequent_if_exist", sparse_output=True, dtype=np.float64)),
        ]), categorical),
    ], remainder="drop", sparse_threshold=1.0, n_jobs=1, verbose_feature_names_out=True)


def state(preprocessor):
    num = preprocessor.named_transformers_["numeric"]
    cat = preprocessor.named_transformers_["categorical"]
    imputer = num.named_steps["median"]; scaler = num.named_steps["standardize"]
    encoder = cat.named_steps["onehot"]
    return {
        "numeric_medians": imputer.statistics_.tolist(),
        "missing_indicator_input_indices": imputer.indicator_.features_.tolist(),
        "standardization_mean": scaler.mean_.tolist(),
        "standardization_variance": scaler.var_.tolist(),
        "standardization_scale": scaler.scale_.tolist(),
        "scaler_training_rows": int(scaler.n_samples_seen_),
        "categorical_categories": [x.tolist() for x in encoder.categories_],
        "categorical_infrequent_categories": [None if x is None else x.tolist() for x in encoder.infrequent_categories_],
        "output_feature_names": preprocessor.get_feature_names_out().tolist(),
        "sparse_output": bool(preprocessor.sparse_output_),
    }


def state_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def independent_training_state_check(preprocessor, train_x, numeric, categorical):
    """Compute expected fitted state directly from this training X, no y."""
    learned = state(preprocessor)
    values = train_x[numeric].to_numpy(dtype=np.float64, copy=True)
    medians = np.nanmedian(values, axis=0)
    medians[np.isnan(medians)] = 0
    np.testing.assert_allclose(learned["numeric_medians"], medians, rtol=0, atol=0)
    indicators = np.flatnonzero(np.isnan(values).any(axis=0))
    np.testing.assert_array_equal(learned["missing_indicator_input_indices"], indicators)
    for j in range(values.shape[1]):
        missing = np.isnan(values[:, j]); values[missing, j] = medians[j]
    expected_mean = np.r_[values.mean(axis=0), train_x[numeric].isna().to_numpy()[:, indicators].mean(axis=0)]
    expected_var = np.r_[values.var(axis=0), train_x[numeric].isna().to_numpy()[:, indicators].var(axis=0)]
    np.testing.assert_allclose(learned["standardization_mean"], expected_mean, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(learned["standardization_variance"], expected_var, rtol=1e-9, atol=1e-10)
    assert learned["scaler_training_rows"] == len(train_x)
    threshold = 0.001 * len(train_x)
    for j, name in enumerate(categorical):
        s = train_x[name].fillna("__MISSING__")
        counts = s.value_counts()
        assert learned["categorical_categories"][j] == sorted(counts.index.tolist())
        expected_infrequent = sorted(counts[counts < threshold].index.tolist())
        assert sorted(learned["categorical_infrequent_categories"][j] or []) == expected_infrequent
    return learned


def metrics(y, probability):
    return {"roc_auc": float(roc_auc_score(y, probability)), "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "average_precision": float(average_precision_score(y, probability)), "brier_score": float(brier_score_loss(y, probability))}


def memory_mib():
    if os.name != "nt": return {}
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [(name, ctypes.c_size_t) for name in ["peak_working_set", "working_set", "peak_paged_pool", "paged_pool", "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile"]]
    counters = Counters(); counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.windll.kernel32; kernel.GetCurrentProcess.restype = ctypes.c_void_p
    success = ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(kernel.GetCurrentProcess()), ctypes.byref(counters), counters.cb)
    return {"working_set_MiB": counters.working_set / 1024**2, "peak_working_set_MiB": counters.peak_working_set / 1024**2} if success else {}


def validate_feature_fit(train_rows, allowed_rows, columns, y=None):
    if y is not None: raise ProtocolViolation("No labels may be passed to preprocessing.")
    check_training_scope(train_rows, allowed_rows)
    check_predictor_schema(list(columns))


def preflight(numeric, categorical):
    failures = []
    def rejects(name, operation):
        try: operation()
        except ProtocolViolation: failures.append({"case": name, "rejected": True}); return
        raise AssertionError(name)
    rejects("validation_row_in_preprocess_fit", lambda: validate_feature_fit([0, 2], [0, 1], numeric + categorical))
    rejects("labels_in_preprocess_fit", lambda: validate_feature_fit([0], [0], numeric + categorical, y=[1]))
    rejects("TARGET_predictor", lambda: check_predictor_schema(["app__TARGET"]))
    rejects("coverage_predictor", lambda: check_predictor_schema(["eval_domain"]))
    rejects("ID_predictor", lambda: check_predictor_schema(["app__SK_ID_CURR"]))
    rejects("outer_labels_in_inner_scoring", lambda: authorize_labels([3], "predeclared_candidate_selection", [0, 1], [2], [3]))
    rejects("outer_labels_in_estimator_training", lambda: authorize_labels([3], "estimator_fit", [0, 1], [2], [3]))
    n = 1001
    fixture = pd.DataFrame({name: np.linspace(-1, 1, n) for name in numeric})
    fixture.loc[0, numeric[0]] = np.nan
    for name in categorical:
        fixture[name] = pd.Series(["common"] * 999 + ["rare", pd.NA], dtype="string")
    a = make_preprocessor(numeric, categorical)
    transformed = a.fit_transform(fixture)
    before = state_digest(state(a))
    poison = fixture.iloc[:3].copy(); poison.loc[:, numeric] = 1e9
    for name in categorical: poison[name] = "__UNSEEN_VALIDATION_ONLY__"
    unseen = a.transform(poison)
    assert sparse.issparse(transformed) and sparse.issparse(unseen)
    assert np.isfinite(transformed.data).all() and np.isfinite(unseen.data).all()
    assert before == state_digest(state(a))
    for categories in a.named_transformers_["categorical"].named_steps["onehot"].infrequent_categories_:
        assert set(categories) == {"rare", "__MISSING__"}
    assert a.named_transformers_["categorical"].named_steps["missing"].fill_value == "__MISSING__"
    return {"status": "passed", "rejection_tests": failures,
        "synthetic_preprocessor_only_no_model": True, "fractional_min_frequency_training_threshold_verified": True,
        "validation_poison_did_not_change_fitted_state": True, "unknown_categories_transform_without_refit": True}
