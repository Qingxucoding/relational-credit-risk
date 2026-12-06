"""Deterministic row-local B0 transformation and schema/lineage checks.

This module has no label argument, learned state, category vocabulary or model.
"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

EMP = "app__DAYS_EMPLOYED"
FLAG = "app__DAYS_EMPLOYED_ANOMALY"
RESERVED = ("target", "sk_id_", "coverage", "cohort", "domain", "breadth", "row_index", "outer_fold", "inner_fold", "validation_fold")


class B0Violation(ValueError):
    pass


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def read_snapshot(path_or_buffer, dtype_map=None):
    """TARGET values are excluded by the CSV reader, not dropped after loading."""
    dtypes = None
    if dtype_map:
        dtypes = {k: pd.StringDtype(storage="python") if v == "string" else v for k, v in dtype_map.items()}
    raw = pd.read_csv(path_or_buffer, usecols=lambda c: c != "TARGET", dtype=dtypes,
        keep_default_na=False, na_values=[""], float_precision="round_trip")
    for col in raw:
        if pd.api.types.is_string_dtype(raw[col].dtype): raw[col] = raw[col].astype(pd.StringDtype(storage="python"))
    return raw


def check_names(columns):
    if len(columns) != len(set(columns)): raise B0Violation("Duplicate feature names")
    for col in columns:
        lower = str(col).lower()
        if not lower.startswith("app__") or any(s in lower for s in RESERVED) or lower in {"y", "label", "labels"}:
            raise B0Violation(f"Forbidden/non-application predictor: {col}")


def make_b0(raw, expected_source_columns):
    if list(raw.columns) != list(expected_source_columns): raise B0Violation("Source schema/order mismatch or extra labels/metadata")
    if "TARGET" in raw or "SK_ID_CURR" not in raw: raise B0Violation("Missing key or TARGET in feature builder")
    if raw.SK_ID_CURR.isna().any() or raw.SK_ID_CURR.duplicated().any(): raise B0Violation("Application key missing/nonunique")
    if not pd.api.types.is_integer_dtype(raw.SK_ID_CURR.dtype): raise B0Violation("Application key must remain integer")
    keys = pd.DataFrame({"row_index": np.arange(len(raw), dtype=np.int64), "SK_ID_CURR": raw.SK_ID_CURR.to_numpy()})
    x = raw.drop(columns="SK_ID_CURR").copy()
    x.columns = ["app__" + c for c in x.columns]
    anomaly = x[EMP].eq(365243)
    x[EMP] = x[EMP].astype("float64").mask(anomaly)
    x[FLAG] = anomaly.astype("uint8")
    x = x.reset_index(drop=True)
    check_names(list(x.columns))
    return x, keys


def check_transformation(raw, x, keys, expected_source_columns):
    if list(raw.columns) != list(expected_source_columns): raise B0Violation("Unexpected source schema")
    expected_features = ["app__" + c for c in expected_source_columns if c != "SK_ID_CURR"] + [FLAG]
    check_names(list(x.columns))
    if list(x.columns) != expected_features or len(raw) != len(x) or len(keys) != len(raw): raise B0Violation("Feature schema or row count mismatch")
    if list(keys.columns) != ["row_index", "SK_ID_CURR"]: raise B0Violation("Key sidecar schema mismatch")
    if not np.array_equal(keys.row_index.to_numpy(), np.arange(len(raw))) or not np.array_equal(keys.SK_ID_CURR.to_numpy(), raw.SK_ID_CURR.to_numpy()):
        raise B0Violation("Key order mismatch")
    if keys.SK_ID_CURR.isna().any() or not keys.SK_ID_CURR.is_unique: raise B0Violation("Bad key sidecar")
    try:
        for col in expected_source_columns:
            if col == "SK_ID_CURR": continue
            expected = raw[col].reset_index(drop=True)
            if col == "DAYS_EMPLOYED": expected = expected.astype("float64").mask(expected.eq(365243))
            pd.testing.assert_series_equal(x["app__" + col].reset_index(drop=True), expected, check_names=False, check_exact=True)
        pd.testing.assert_series_equal(x[FLAG], raw.DAYS_EMPLOYED.eq(365243).reset_index(drop=True).astype("uint8"), check_names=False, check_exact=True)
    except AssertionError as exc: raise B0Violation("A source value/dtype changed outside the authorized rule") from exc


def check_lineage(entries, expected_features, allowed_source_columns, expected_source_file=None, expected_source_sha256=None):
    if [e["feature"] for e in entries] != list(expected_features): raise B0Violation("Incomplete or reordered per-column lineage")
    for e in entries:
        if expected_source_file is not None and Path(e["source_file"]).resolve() != Path(expected_source_file).resolve():
            raise B0Violation("Unexpected predictive source file")
        if expected_source_sha256 is not None and e["source_sha256"] != expected_source_sha256:
            raise B0Violation("Unexpected predictive source fingerprint")
        if e["source_table"] != "application_train" or e["source_column"] not in allowed_source_columns:
            raise B0Violation("Forbidden source in feature lineage")
        if e["source_column"] in {"TARGET", "SK_ID_CURR"} or e["history_source_dependencies"] or e["uses_TARGET"] or e["uses_coverage_labels"]:
            raise B0Violation("Label, ID, history or coverage dependency in B0")
        expected_col = "DAYS_EMPLOYED" if e["feature"] == FLAG else e["feature"][5:]
        if e["source_column"] != expected_col: raise B0Violation("Renamed source dependency mismatch")


def assert_file_hash(path, expected):
    if sha256(path) != expected: raise B0Violation(f"Frozen file hash mismatch: {Path(path).name}")


def load_b0(folder):
    """Load predictors only, preserving strings, missingness and exact float values.

    The separate key/evaluation tables are never merged by this loader.
    """
    folder = Path(folder)
    manifest = json.loads((folder / "freeze_manifest.json").read_text(encoding="utf-8"))
    for name in ["B0_features.csv.gz", "feature_schema.json"]:
        assert_file_hash(folder / name, manifest["artifacts"][name]["sha256"])
    schema = json.loads((folder / "feature_schema.json").read_text(encoding="utf-8"))
    dtype = {k: pd.StringDtype(storage="python") if v == "string" else v for k, v in schema["output_dtypes"].items()}
    x = pd.read_csv(folder / "B0_features.csv.gz", dtype=dtype, keep_default_na=False, na_values=[""], float_precision="round_trip")
    check_names(list(x.columns))
    if list(x.columns) != schema["feature_order"] or len(x) != schema["rows"]: raise B0Violation("Frozen table schema/shape mismatch")
    return x
