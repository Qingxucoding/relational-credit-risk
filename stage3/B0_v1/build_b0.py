"""Build application-only B0, with no label parsing or fitted preprocessing."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
import pandas as pd
from b0_contract import (EMP, FLAG, read_snapshot, make_b0, check_transformation,
    check_lineage, sha256, B0Violation)

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/raw/application_train.csv"
DICTIONARY = SOURCE.parent / "HomeCredit_columns_description.csv"
PARENT = ROOT / "stage2"


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def dtype_name(dtype):
    return "string" if pd.api.types.is_string_dtype(dtype) else str(dtype)


def main():
    if (OUT / "freeze_manifest.json").exists(): raise B0Violation("B0 already frozen; use a new version for any change")
    parent = json.loads((PARENT / "freeze_manifest.json").read_text(encoding="utf-8"))
    for name, entry in parent["artifacts"].items():
        if sha256(PARENT / name) != entry["sha256"]: raise B0Violation(f"Parent drift: {name}")
    for path in [SOURCE, DICTIONARY]:
        if sha256(path) != parent["sources"][path.name]["sha256"]: raise B0Violation(f"Raw source drift: {path.name}")
    protocol = {
        "version": "stage3_B0_v1", "freeze_date": "2026-11-14", "stage": "3_feature_freeze_only",
        "feature_build_authorized": True, "training_authorized": False,
        "inherits": {"directory": "stage2", "freeze_manifest_sha256": sha256(PARENT / "freeze_manifest.json"), "protocol_sha256": sha256(PARENT / "protocol.json"), "V2_folds_unchanged": True},
        "user_confirmed": {"bureau_pure_ID_bridge": "accepted; no late parent business values", "V3_challenge_type": "home_credit_only", "V3_execution_enabled": False, "H2_execution_enabled": False, "H3_execution_enabled": False, "main_evaluation": "V2", "B0_source": "application snapshot only", "DAYS_EMPLOYED_365243": "replace with missing and add anomaly flag", "categorical_columns": "preserve raw text values/missingness; no encoding"},
        "feature_policy": {"prefix": "app__", "raw_label_is_parsed": False, "no_history_features": True,
            "no_coverage_or_fold_features": True, "no_ID_predictors": True,
            "categorical_storage": "pandas string[python] / original CSV text; no global category vocabulary fitted",
            "numeric_coded_categories": "retain source numeric representation; do not infer categorical roles from low cardinality",
            "missing_token_policy": "only empty CSV fields are missing; preserve literal NA/NULL/nan/Unknown/XNA",
            "learned_preprocessing": False, "imputation_scaling_clipping_feature_selection": False,
            "row_local_only": True, "descriptive_full_population_statistics_are_not_training_parameters": True},
        "artifact_layout": {"predictors": "B0_features.csv.gz; predictors only, index=False", "keys": "B0_row_keys.csv; row_index and SK_ID_CURR only", "row_order": "unchanged original application_train.csv order", "dtype_schema": "feature_schema.json; must be used for lossless loading"},
        "remaining_before_training": ["explicit training authorization", "candidate models and hyperparameter/early-stopping budgets", "training-fold-only category vocabulary and unseen-category policy", "training-fold-only imputation/screening if later authorized"],
        "runtime": {"numpy": np.__version__, "pandas": pd.__version__},
    }
    write_json("protocol.json", protocol)
    raw = read_snapshot(SOURCE)
    expected = list(raw.columns)
    x, keys = make_b0(raw, expected)
    if len(x) != 307511: raise B0Violation("Population size changed")
    parent_keys = pd.read_csv(PARENT / "fold_assignments.csv", usecols=["row_index", "SK_ID_CURR"])
    pd.testing.assert_frame_equal(keys, parent_keys, check_exact=True)
    check_transformation(raw, x, keys, expected)
    schema = {"version": "B0_v1", "rows": len(x), "predictors": len(x.columns), "feature_order": list(x.columns),
        "output_dtypes": {c: dtype_name(x[c].dtype) for c in x},
        "source_read_dtypes": {c: dtype_name(raw[c].dtype) for c in raw},
        "expected_source_columns_excluding_TARGET": expected,
        "categorical_columns": [c for c in x if pd.api.types.is_string_dtype(x[c].dtype)],
        "keys_are_separate": True, "category_levels_fitted": False,
        "csv_null_token": "empty field", "csv_float_loader": "float_precision=round_trip",
        "forbidden_predictor_sources": ["TARGET", "SK_ID_CURR", "stage2/evaluation_coverage.csv", "stage2/fold_assignments.csv"]}
    write_json("feature_schema.json", schema)
    with DICTIONARY.open(encoding="cp1252", newline="") as f:
        descriptions = {r["Row"].strip(): r for r in csv.DictReader(f) if r["Table"].startswith("application_")}
    lineage = []
    summaries = []
    categorical_profiles = {}
    special = {"policy": "profile only; no additional values recoded", "categorical_tokens": {}, "numeric_365243": {}}
    for position, name in enumerate(x):
        col = "DAYS_EMPLOYED" if name == FLAG else name[5:]
        kind = "derived_binary_indicator" if name == FLAG else ("native_text_categorical" if name in schema["categorical_columns"] else "source_numeric")
        rule = "uint8(source == 365243)" if name == FLAG else ("source.astype(float64); replace exactly 365243 with missing" if name == EMP else "identity; preserve values and missingness")
        lineage.append({"position": position, "feature": name, "source_table": "application_train", "source_file": str(SOURCE), "source_sha256": parent["sources"][SOURCE.name]["sha256"], "source_column": col,
            "source_description": descriptions.get(col, {}).get("Description", ""), "source_dtype": dtype_name(raw[col].dtype), "output_dtype": dtype_name(x[name].dtype), "role": kind, "transformation": rule,
            "row_scope": "same current application only", "learned_state": None, "history_source_dependencies": [], "join_dependencies": [], "uses_TARGET": False, "uses_coverage_labels": False, "prediction_time_assumption": "provided current application snapshot; no upstream provenance proof"})
        series = x[name]; missing = int(series.isna().sum())
        entry = {"feature": name, "source_column": col, "dtype": dtype_name(series.dtype), "role": kind, "rows": len(x), "missing_count": missing, "missing_percent": 100 * missing / len(x), "cardinality_nonmissing": int(series.nunique(dropna=True)), "all_missing": missing == len(x), "constant_nonmissing": bool(series.nunique(dropna=True) <= 1), "zero_count": None, "negative_count": None, "minus_one_count": None, "sentinel_365243_count": None, "minimum": None, "maximum": None, "infinite_count": None}
        if name in schema["categorical_columns"]:
            vc = series.value_counts(dropna=True)
            categorical_profiles[name] = {"purpose": "descriptive audit only, not encoder vocabulary", "missing_count": missing, "nonmissing_values": [{"value": str(v), "count": int(c)} for v, c in vc.items()]}
            observed = {t: int(series.eq(t).fillna(False).sum()) for t in ["XNA", "XAP", "Unknown", "NA", "N/A", "NULL", "nan", ""]}
            special["categorical_tokens"][name] = {k: v for k, v in observed.items() if v}
        else:
            v = series.to_numpy(dtype=float)
            finite = v[np.isfinite(v)]
            entry.update({"zero_count": int(series.eq(0).sum()), "negative_count": int(series.lt(0).sum()), "minus_one_count": int(series.eq(-1).sum()), "sentinel_365243_count": int(series.eq(365243).sum()), "minimum": float(finite.min()) if len(finite) else None, "maximum": float(finite.max()) if len(finite) else None, "infinite_count": int(np.isinf(v).sum())})
            if entry["sentinel_365243_count"]: special["numeric_365243"][name] = entry["sentinel_365243_count"]
        summaries.append(entry)
    check_lineage(lineage, schema["feature_order"], set(expected) - {"SK_ID_CURR"}, SOURCE, parent["sources"][SOURCE.name]["sha256"])
    write_json("feature_lineage.json", {"features": lineage, "excluded_inputs": ["TARGET", "SK_ID_CURR", "all history tables", "all evaluation coverage and fold metadata"], "no_global_fit": True})
    pd.DataFrame(summaries).to_csv(OUT / "feature_summary.csv", index=False)
    write_json("categorical_profiles.json", {"purpose": "full-population audit only, never use as fitted vocabularies", "columns": categorical_profiles})
    special["employment"] = {"source_sentinel_rows": int(raw.DAYS_EMPLOYED.eq(365243).sum()), "source_missing": int(raw.DAYS_EMPLOYED.isna().sum()), "output_missing": int(x[EMP].isna().sum()), "flag_ones": int(x[FLAG].sum()), "flag_zeros": int(x[FLAG].eq(0).sum())}
    write_json("special_values.json", special)
    x.to_csv(OUT / "B0_features.csv.gz", index=False, na_rep="", compression={"method": "gzip", "compresslevel": 6, "mtime": 0})
    keys.to_csv(OUT / "B0_row_keys.csv", index=False)
    summary_frame = pd.DataFrame(summaries)
    summary = {"rows": len(x), "predictors": len(x.columns), "raw_predictors": len(expected) - 1, "new_indicators": 1, "native_text_categorical_count": len(schema["categorical_columns"]), "numeric_and_indicator_count": len(x.columns) - len(schema["categorical_columns"]), "dtype_counts": pd.Series(schema["output_dtypes"]).value_counts().to_dict(), "unique_application_keys": int(keys.SK_ID_CURR.nunique()), "key_missing": int(keys.SK_ID_CURR.isna().sum()), "missing_cells_before": int(raw.drop(columns="SK_ID_CURR").isna().sum().sum()), "missing_cells_after": int(x.isna().sum().sum()), "missing_added_by_approved_rule": int(raw.DAYS_EMPLOYED.eq(365243).sum()), "columns_with_missing": int(summary_frame.missing_count.gt(0).sum()), "all_missing_columns": summary_frame.loc[summary_frame.all_missing, "feature"].tolist(), "constant_nonmissing_columns": summary_frame.loc[summary_frame.constant_nonmissing, "feature"].tolist(), "highest_missing_columns": summary_frame.sort_values("missing_count", ascending=False).head(10)[["feature", "missing_count", "missing_percent"]].to_dict(orient="records"), "training_performed": False, "H2_executed": False, "H3_executed": False, "V3_challenge_type_recorded": "home_credit_only", "V3_split_created": False}
    write_json("build_summary.json", summary)
    artifact_names = ["protocol.json", "B0_features.csv.gz", "B0_row_keys.csv", "feature_schema.json", "feature_lineage.json", "feature_summary.csv", "categorical_profiles.json", "special_values.json", "build_summary.json", "b0_contract.py", "build_b0.py", "verify_b0.py"]
    parent_refs = ["freeze_manifest.json", "protocol.json", "fold_assignments.csv", "nested_fold_indices.npz", "evaluation_coverage.csv", "protocol_guards.py"]
    freeze = {"version": "B0_v1", "frozen_date": "2026-11-14", "source": {str(SOURCE): sha256(SOURCE), str(DICTIONARY): sha256(DICTIONARY)}, "parent_stage2": {name: sha256(PARENT / name) for name in parent_refs}, "artifacts": {name: {"sha256": sha256(OUT / name), "bytes": (OUT / name).stat().st_size} for name in artifact_names}, "raw_predictive_data_inputs": [str(SOURCE)], "source_columns_read": expected, "raw_TARGET_values_read_by_builder": False, "model_training_performed": False}
    write_json("freeze_manifest.json", freeze)
    print(json.dumps({"status": "built; independent verification required", "directory": str(OUT), "summary": summary, "employment": special["employment"]}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
