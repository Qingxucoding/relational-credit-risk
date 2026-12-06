"""Independent raw-to-output audit, round-trip tests and failure injections."""
from pathlib import Path
import ast
import copy
import csv
import io
import json
import sys
import tempfile
import numpy as np
import pandas as pd
from b0_contract import (B0Violation, EMP, FLAG, load_b0, read_snapshot, make_b0,
    check_names, check_transformation, check_lineage, assert_file_hash, sha256)

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/raw/application_train.csv"
PARENT = ROOT / "stage2"


def main():
    if sys.flags.optimize: raise RuntimeError("Run without -O; assertions must remain active")
    checks = []; failures = []
    def ok(name): checks.append({"check": name, "passed": True})
    def rejected(name, operation, errors=(B0Violation,)):
        try: operation()
        except errors: failures.append({"case": name, "rejected": True}); return
        raise AssertionError(f"Unsafe alteration accepted: {name}")
    manifest = json.loads((OUT / "freeze_manifest.json").read_text(encoding="utf-8"))
    schema = json.loads((OUT / "feature_schema.json").read_text(encoding="utf-8"))
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((OUT / "build_summary.json").read_text(encoding="utf-8"))
    lineage = json.loads((OUT / "feature_lineage.json").read_text(encoding="utf-8"))["features"]
    for path, digest in manifest["source"].items(): assert sha256(path) == digest
    for name, digest in manifest["parent_stage2"].items(): assert sha256(PARENT / name) == digest
    for name, info in manifest["artifacts"].items(): assert sha256(OUT / name) == info["sha256"]
    ok("frozen_outputs_raw_application_dictionary_and_parent_stage2_hashes")
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream: header = next(csv.reader(stream))
    expected_source = [c for c in header if c != "TARGET"]
    assert expected_source == schema["expected_source_columns_excluding_TARGET"] == manifest["source_columns_read"]
    raw_dtype = {c: pd.StringDtype(storage="python") if d == "string" else d for c, d in schema["source_read_dtypes"].items()}
    # Independent parser construction: source columns are an explicit whitelist.
    raw = pd.read_csv(SOURCE, usecols=expected_source, dtype=raw_dtype,
        keep_default_na=False, na_values=[""], float_precision="round_trip")
    x = load_b0(OUT)
    keys = pd.read_csv(OUT / "B0_row_keys.csv")
    assert x.shape == (307511, 121) and len(keys) == 307511
    assert keys.SK_ID_CURR.nunique() == 307511 and not keys.SK_ID_CURR.isna().any()
    np.testing.assert_array_equal(keys.SK_ID_CURR.to_numpy(), raw.SK_ID_CURR.to_numpy())
    np.testing.assert_array_equal(keys.row_index.to_numpy(), np.arange(len(raw)))
    parent_keys = pd.read_csv(PARENT / "fold_assignments.csv", usecols=["row_index", "SK_ID_CURR"])
    pd.testing.assert_frame_equal(keys, parent_keys, check_exact=True)
    ok("all_applications_preserved_unique_keys_original_order_and_frozen_fold_alignment")
    assert list(x) == ["app__" + c for c in expected_source if c != "SK_ID_CURR"] + [FLAG]
    assert not any("target" in c.lower() or "sk_id_" in c.lower() or "eval_" in c.lower() or "coverage" in c.lower() for c in x)
    assert all(e["source_table"] == "application_train" and not e["history_source_dependencies"] and not e["uses_TARGET"] and not e["uses_coverage_labels"] for e in lineage)
    allowed = set(expected_source) - {"SK_ID_CURR"}
    check_lineage(lineage, list(x), allowed, SOURCE, manifest["source"][str(SOURCE)])
    assert len(lineage) == len(x.columns) == 121
    ok("predictors_exclude_TARGET_ID_coverage_and_history_with_complete_column_lineage")
    sentinel = raw.DAYS_EMPLOYED.eq(365243)
    # Independently inspect each raw value, not just the build summary/lineage flags.
    for col in expected_source:
        if col == "SK_ID_CURR": continue
        actual = x["app__" + col]
        original = raw[col]
        if col == "DAYS_EMPLOYED":
            assert actual[sentinel].isna().all() and not actual.eq(365243).any()
            np.testing.assert_array_equal(actual[~sentinel].to_numpy(), original[~sentinel].to_numpy(dtype=float))
            assert actual.isna().sum() == original.isna().sum() + sentinel.sum()
        else: pd.testing.assert_series_equal(actual, original, check_names=False, check_exact=True)
    np.testing.assert_array_equal(x[FLAG].to_numpy(), sentinel.to_numpy(dtype=np.uint8))
    assert int(sentinel.sum()) == 55374 and int(x[FLAG].sum()) == 55374
    assert len(schema["categorical_columns"]) == 16 and all(str(x[c].dtype) == "string" for c in schema["categorical_columns"])
    assert x.isna().sum().sum() - raw.drop(columns="SK_ID_CURR").isna().sum().sum() == 55374
    check_transformation(raw, x, keys, expected_source)
    ok("lossless_typed_csv_roundtrip_all_source_values_preserved_except_authorized_employment_rule")
    profile = pd.read_csv(OUT / "feature_summary.csv", keep_default_na=False)
    assert profile.feature.tolist() == list(x)
    for record in profile.to_dict(orient="records"):
        s = x[record["feature"]]
        assert int(record["missing_count"]) == s.isna().sum()
        assert int(record["cardinality_nonmissing"]) == s.nunique(dropna=True)
        assert record["dtype"] == schema["output_dtypes"][record["feature"]]
    cat = json.loads((OUT / "categorical_profiles.json").read_text(encoding="utf-8"))["columns"]
    for col in schema["categorical_columns"]:
        expected_counts = {str(k): int(v) for k, v in x[col].value_counts(dropna=True).items()}
        observed_counts = {r["value"]: r["count"] for r in cat[col]["nonmissing_values"]}
        assert observed_counts == expected_counts
    assert summary["missing_cells_after"] == int(x.isna().sum().sum())
    assert summary["native_text_categorical_count"] == 16 and summary["numeric_and_indicator_count"] == 105
    assert x.app__CODE_GENDER.eq("XNA").sum() == 4
    assert x.app__NAME_FAMILY_STATUS.eq("Unknown").sum() == 2
    assert x.app__ORGANIZATION_TYPE.eq("XNA").sum() == 55374
    ok("column_dtypes_missingness_cardinality_special_tokens_and_profiles_match_saved_table")

    # Real-data micro fixture includes an anomaly, a normal row and an original category missing.
    normal = int(np.flatnonzero(~sentinel.to_numpy())[0]); anomalous = int(np.flatnonzero(sentinel.to_numpy())[0])
    cat_missing = int(np.flatnonzero(raw[schema["categorical_columns"][0][5:]].isna().to_numpy())[0]) if raw[schema["categorical_columns"][0][5:]].isna().any() else normal + 1
    fixture = raw.iloc[list(dict.fromkeys([normal, anomalous, cat_missing, normal + 2]))].reset_index(drop=True).copy()
    a, k = make_b0(fixture, expected_source)
    rejected("TARGET_in_predictor_name", lambda: check_names(["app__TARGET"]))
    rejected("ID_in_predictor_name", lambda: check_names(["app__SK_ID_CURR"]))
    rejected("coverage_in_predictor_name", lambda: check_names(["app__eval_coverage_domain"]))
    rejected("non_application_predictor_namespace", lambda: check_names(["bureau__balance"]))
    rejected("TARGET_passed_to_transformer", lambda: make_b0(fixture.assign(TARGET=1), expected_source))
    rejected("coverage_passed_to_transformer", lambda: make_b0(fixture.assign(eval_domain="both_domains"), expected_source))
    rejected("key_metadata_passed_to_transformer", lambda: make_b0(fixture.assign(row_index=np.arange(len(fixture))), expected_source))
    dup = fixture.copy(); dup.loc[1, "SK_ID_CURR"] = dup.loc[0, "SK_ID_CURR"]
    rejected("duplicate_application_keys", lambda: make_b0(dup, expected_source))
    absent = fixture.drop(columns="SK_ID_CURR")
    rejected("missing_key_column", lambda: make_b0(absent, expected_source))
    unknown = fixture.drop(columns="AMT_INCOME_TOTAL")
    rejected("source_field_silently_removed", lambda: make_b0(unknown, expected_source))
    rejected("label_argument", lambda: make_b0(fixture, expected_source, y=np.ones(len(fixture))), errors=(TypeError,))
    rejected("coverage_argument", lambda: make_b0(fixture, expected_source, coverage=k), errors=(TypeError,))
    tampered = a.copy(); tampered.loc[1, EMP] = 365243
    rejected("unmasked_employment_sentinel", lambda: check_transformation(fixture, tampered, k, expected_source))
    wrong_flag = a.copy(); wrong_flag.loc[0, FLAG] = 1 - int(wrong_flag.loc[0, FLAG])
    rejected("wrong_anomaly_flag", lambda: check_transformation(fixture, wrong_flag, k, expected_source))
    changed = a.copy(); changed.loc[0, "app__AMT_INCOME_TOTAL"] += 1
    rejected("unauthorized_numeric_change", lambda: check_transformation(fixture, changed, k, expected_source))
    changed_cat = a.copy(); changed_cat.loc[0, "app__CODE_GENDER"] = "__RECODED__"
    rejected("unauthorized_categorical_recode", lambda: check_transformation(fixture, changed_cat, k, expected_source))
    encoded = a.copy(); encoded["app__CODE_GENDER"] = np.arange(len(a), dtype=np.int64)
    rejected("categorical_integer_encoding", lambda: check_transformation(fixture, encoded, k, expected_source))
    wrong_keys = k.iloc[::-1].reset_index(drop=True)
    rejected("key_feature_row_misalignment", lambda: check_transformation(fixture, a, wrong_keys, expected_source))
    rejected("feature_silently_dropped", lambda: check_transformation(fixture, a.drop(columns="app__AMT_CREDIT"), k, expected_source))
    rejected("unregistered_feature_added", lambda: check_transformation(fixture, a.assign(app__NEW=1), k, expected_source))
    bad = copy.deepcopy(lineage); bad[0]["source_column"] = "TARGET"
    rejected("TARGET_hidden_in_lineage", lambda: check_lineage(bad, list(x), allowed, SOURCE, manifest["source"][str(SOURCE)]))
    bad = copy.deepcopy(lineage); bad[0]["source_file"] = str(PARENT / "evaluation_coverage.csv")
    rejected("coverage_file_hidden_in_lineage", lambda: check_lineage(bad, list(x), allowed, SOURCE, manifest["source"][str(SOURCE)]))
    bad = copy.deepcopy(lineage); bad[0]["history_source_dependencies"] = ["bureau"]
    rejected("history_dependency_in_B0", lambda: check_lineage(bad, list(x), allowed, SOURCE, manifest["source"][str(SOURCE)]))
    with tempfile.TemporaryDirectory(prefix="b0_failure_", dir=OUT) as tmp:
        probe = Path(tmp) / "tampered.txt"; probe.write_text("changed", encoding="utf-8")
        rejected("frozen_file_tampering", lambda: assert_file_hash(probe, "0" * 64))
    ok("failure_injections_rejected")

    # Label mutation invariance: synthetic labels only; no raw TARGET parsing.
    fixture_with_label = fixture.copy(); fixture_with_label["TARGET"] = np.arange(len(fixture)) % 2
    one = io.StringIO(); fixture_with_label.to_csv(one, index=False); one.seek(0)
    fixture_with_label["TARGET"] = 1 - fixture_with_label["TARGET"]
    two = io.StringIO(); fixture_with_label.to_csv(two, index=False); two.seek(0)
    xa, ka = make_b0(read_snapshot(one, schema["source_read_dtypes"]), expected_source)
    xb, kb = make_b0(read_snapshot(two, schema["source_read_dtypes"]), expected_source)
    pd.testing.assert_frame_equal(xa, xb, check_exact=True); pd.testing.assert_frame_equal(ka, kb)
    # Same X from row-local batching, with no global category/statistic fit.
    batched = [make_b0(fixture.iloc[i:i+1].reset_index(drop=True), expected_source)[0] for i in range(len(fixture))]
    pd.testing.assert_frame_equal(a, pd.concat(batched, ignore_index=True), check_exact=True)
    # Literal null-like strings must remain categories; only empty fields are missing.
    literals = fixture.iloc[[0] * 4].reset_index(drop=True).copy(); literals.SK_ID_CURR = [1, 2, 3, 4]
    literals["NAME_TYPE_SUITE"] = pd.Series(["NA", "NULL", "nan", pd.NA], dtype="string")
    buf = io.StringIO(); literals.to_csv(buf, index=False); buf.seek(0)
    parsed = read_snapshot(buf, schema["source_read_dtypes"])
    assert parsed.NAME_TYPE_SUITE.iloc[:3].tolist() == ["NA", "NULL", "nan"] and pd.isna(parsed.NAME_TYPE_SUITE.iloc[3])
    ok("label_mutation_invariance_batch_invariance_and_literal_category_preservation")
    assert protocol["user_confirmed"]["V3_challenge_type"] == "home_credit_only"
    assert not protocol["user_confirmed"]["V3_execution_enabled"] and not protocol["user_confirmed"]["H2_execution_enabled"] and not protocol["user_confirmed"]["H3_execution_enabled"]
    assert not protocol["training_authorized"]
    for filename in ["b0_contract.py", "build_b0.py", "verify_b0.py"]:
        tree = ast.parse((OUT / filename).read_text(encoding="utf-8"))
        assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"fit", "fit_transform", "predict", "train"} for node in ast.walk(tree))
    for name, digest in manifest["parent_stage2"].items(): assert sha256(PARENT / name) == digest
    assert sha256(SOURCE) == manifest["source"][str(SOURCE)]
    ok("no_model_H2_H3_or_V3_execution_parent_folds_and_source_unchanged")
    report = {"status": "passed", "date": "2026-11-14", "checks": checks, "failure_tests": failures,
        "rows": len(x), "predictors": len(x.columns), "native_text_categories": len(schema["categorical_columns"]), "numeric_and_indicator_columns": len(x.columns)-len(schema["categorical_columns"]),
        "employment_replaced_rows": int(sentinel.sum()), "TARGET_values_parsed_by_feature_builder": False,
        "training_performed": False, "H2_executed": False, "H3_executed": False, "V3_executed": False,
        "limitations": ["Structural exclusion, source equality and metamorphic tests do not prove the upstream generation of every anonymous application field is free of unknown leakage.", "Descriptive full-population category counts and missing statistics must not be reused as fitted encoders, imputers or screening thresholds.", "The future training pipeline must implement fold-local category and missing-value handling; no such model pipeline has run."]}
    dest = OUT / "verification.json"; dest.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')
    assert json.loads(dest.read_text(encoding='utf-8'))['status']=='passed'
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
