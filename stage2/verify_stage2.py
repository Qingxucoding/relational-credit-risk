"""Independent file read-back, raw-predicate checks and rejection tests. No models."""
from pathlib import Path
import ast
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd
from protocol_guards import (ProtocolViolation, check_feature_fit, check_predictor_schema,
    check_ablation_dependencies, check_date_role, authorize_labels, authorize_training,
    PLANNED_COLUMNS)

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
DATA = ROOT / "data/raw"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            block = stream.read(8 * 1024 * 1024)
            if not block: break
            h.update(block)
    return h.hexdigest()


def verify():
    if sys.flags.optimize: raise RuntimeError("Run verification without -O; assertions are required.")
    started = time.perf_counter(); checks = []
    def ok(name): checks.append({"check": name, "passed": True})
    manifest = json.loads((OUT / "freeze_manifest.json").read_text(encoding="utf-8"))
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    impact = json.loads((OUT / "impact_summary.json").read_text(encoding="utf-8"))
    lineage = json.loads((OUT / "source_lineage.json").read_text(encoding="utf-8"))
    rules = json.loads((OUT / "feature_time_rules.json").read_text(encoding="utf-8"))
    for name, info in manifest["artifacts"].items():
        assert digest(OUT / name) == info["sha256"], name
    ok("frozen_artifact_hashes")
    for name, info in manifest["sources"].items():
        assert digest(DATA / name) == info["sha256"], name
    ok("original_csv_hashes_unchanged")
    app = pd.read_csv(DATA / "application_train.csv", usecols=["SK_ID_CURR", "TARGET"])
    ids = app.SK_ID_CURR.to_numpy(); labels = app.TARGET.to_numpy()
    n = len(ids); all_rows = np.arange(n)
    fold = pd.read_csv(OUT / "fold_assignments.csv")
    coverage = pd.read_csv(OUT / "evaluation_coverage.csv")
    archive = np.load(OUT / "nested_fold_indices.npz", allow_pickle=False)
    permissions_file = np.load(OUT / "source_row_permissions.npz", allow_pickle=False)
    permissions = {k: permissions_file[k] for k in permissions_file.files}
    assert len(fold) == len(coverage) == n == 307511
    assert np.array_equal(fold.SK_ID_CURR, ids) and np.array_equal(coverage.SK_ID_CURR, ids)
    assert np.array_equal(fold.row_index, all_rows) and np.array_equal(coverage.row_index, all_rows)
    assert fold.SK_ID_CURR.is_unique and coverage.SK_ID_CURR.is_unique
    assert not any("target" in c.lower() for c in list(fold) + list(coverage) + archive.files + permissions_file.files)
    assert all(c.startswith("eval_") for c in coverage if c not in {"row_index", "SK_ID_CURR"})
    ok("all_applications_exactly_once_in_sidecars_and_no_TARGET_export")
    assert len(archive.files) == 42
    outer_visits = np.zeros(n, dtype=np.int8)
    outer_sizes = []; outer_positive = []; summaries = []
    for outer in range(1, 6):
        train = archive[f"outer_{outer}_train_idx"]
        val = archive[f"outer_{outer}_validation_idx"]
        assert len(train) == len(np.unique(train)) and len(val) == len(np.unique(val))
        assert not np.intersect1d(train, val).size
        assert np.array_equal(np.sort(np.r_[train, val]), all_rows)
        assert np.array_equal(val, np.flatnonzero(fold.outer_validation_fold.to_numpy() == outer))
        assert np.array_equal(train, np.flatnonzero(fold.outer_validation_fold.to_numpy() != outer))
        outer_visits[val] += 1
        outer_sizes.append(len(val)); outer_positive.append(int(labels[val].sum()))
        visits = np.zeros(n, dtype=np.int8); inner_sizes = []; inner_pos = []
        for inner in range(1, 4):
            it = archive[f"outer_{outer}_inner_{inner}_train_idx"]
            iv = archive[f"outer_{outer}_inner_{inner}_validation_idx"]
            assert not np.intersect1d(it, iv).size
            assert not np.intersect1d(np.r_[it, iv], val).size
            assert np.array_equal(np.sort(np.r_[it, iv]), train)
            assert len(it) == len(np.unique(it)) and len(iv) == len(np.unique(iv))
            expected = np.flatnonzero(fold[f"inner_validation_fold_for_outer_{outer}"].to_numpy() == inner)
            assert np.array_equal(iv, expected)
            visits[iv] += 1; inner_sizes.append(len(iv)); inner_pos.append(int(labels[iv].sum()))
        assert np.all(visits[train] == 1) and np.all(visits[val] == 0)
        assert np.all(fold[f"inner_validation_fold_for_outer_{outer}"].to_numpy()[val] == -1)
        assert max(inner_sizes) - min(inner_sizes) <= 1 and max(inner_pos) - min(inner_pos) <= 1
        summaries.append({"outer": outer, "training_rows": len(train), "validation_rows": len(val), "validation_positives": int(labels[val].sum()), "inner_validation_rows": inner_sizes, "inner_validation_positives": inner_pos})
    assert np.all(outer_visits == 1)
    assert max(outer_sizes) - min(outer_sizes) <= 1 and max(outer_positive) - min(outer_positive) <= 1
    ok("five_outer_and_fifteen_inner_partitions_disjoint_nested_and_stratified")

    # Independently reconstruct allowed information from raw keys and mask predicates.
    srcs = ["bureau", "bureau_balance", "previous_application", "POS_CASH_balance", "credit_card_balance", "installments_payments"]
    presence = {s: np.zeros(n, dtype=bool) for s in srcs}
    values = {s: np.zeros(n, dtype=bool) for s in srcs}
    markers = {s: np.zeros(n, dtype=bool) for s in srcs}
    lookup = pd.Index(ids)
    def mark(array, curr, selected):
        position = lookup.get_indexer(pd.Series(curr).fillna(-1).to_numpy(dtype=np.int64))
        keep = (position >= 0) & np.asarray(selected, dtype=bool)
        array[position[keep]] = True
    b = pd.read_csv(DATA / "bureau.csv", usecols=["SK_ID_CURR", "SK_ID_BUREAU", "DAYS_CREDIT_UPDATE"])
    expected = b.DAYS_CREDIT_UPDATE.notna().to_numpy() & b.DAYS_CREDIT_UPDATE.le(0).to_numpy()
    assert np.array_equal(expected, permissions["bureau__predictive_record"])
    mark(presence["bureau"], b.SK_ID_CURR, expected); mark(values["bureau"], b.SK_ID_CURR, expected)
    bmap = pd.Series(b.SK_ID_CURR.to_numpy(), index=b.SK_ID_BUREAU)
    p = pd.read_csv(DATA / "previous_application.csv", usecols=["SK_ID_CURR", "DAYS_DECISION"])
    expected = p.DAYS_DECISION.notna().to_numpy() & p.DAYS_DECISION.le(0).to_numpy() & p.DAYS_DECISION.ne(365243).to_numpy()
    assert np.array_equal(expected, permissions["previous_application__decision_at_or_before_t0"])
    mark(presence["previous_application"], p.SK_ID_CURR, expected); mark(values["previous_application"], p.SK_ID_CURR, expected)
    for source in srcs[1:]:
        if source == "previous_application": continue
        if source == "bureau_balance": cols = ["SK_ID_BUREAU", "MONTHS_BALANCE"]
        elif source == "installments_payments": cols = ["SK_ID_CURR", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_PAYMENT"]
        else: cols = ["SK_ID_CURR", "MONTHS_BALANCE"]
        offset = 0
        for chunk in pd.read_csv(DATA / f"{source}.csv", usecols=cols, chunksize=700_000):
            curr = chunk.SK_ID_BUREAU.map(bmap) if source == "bureau_balance" else chunk.SK_ID_CURR
            sl = slice(offset, offset + len(chunk)); offset += len(chunk)
            if source == "installments_payments":
                v = chunk.DAYS_ENTRY_PAYMENT
                observed = v.notna().to_numpy() & v.le(0).to_numpy() & v.ne(365243).to_numpy() & chunk.AMT_PAYMENT.notna().to_numpy()
                d = chunk.DAYS_INSTALMENT
                scheduled = d.notna().to_numpy() & d.le(0).to_numpy() & d.ne(365243).to_numpy()
                assert np.array_equal(observed, permissions[f"{source}__actual_payment_observed"][sl])
                assert np.array_equal(scheduled, permissions[f"{source}__past_or_current_scheduled_due"][sl])
                mark(presence[source], curr, observed | scheduled); mark(values[source], curr, observed | scheduled)
            else:
                month = chunk.MONTHS_BALANCE
                earlier = month.notna().to_numpy() & month.lt(0).to_numpy()
                zero = month.eq(0).to_numpy()
                assert np.array_equal(earlier, permissions[f"{source}__value_record"][sl])
                assert np.array_equal(zero, permissions[f"{source}__month0_marker_only"][sl])
                assert not np.any(earlier & zero)
                mark(presence[source], curr, earlier | zero); mark(values[source], curr, earlier); mark(markers[source], curr, zero)
        any_key = f"{source}__actual_payment_observed" if source == "installments_payments" else f"{source}__value_record"
        assert offset == len(permissions[any_key])
    for s in srcs:
        assert np.array_equal(presence[s].astype(int), coverage[f"eval_{s}_information_present"])
        assert np.array_equal(values[s].astype(int), coverage[f"eval_{s}_value_present"])
        assert np.array_equal(markers[s].astype(int), coverage[f"eval_{s}_month0_present"])
    pmat = np.column_stack([presence[s] for s in srcs])
    ext = pmat[:, :2].any(axis=1); internal = pmat[:, 2:].any(axis=1)
    domain = np.array(["no_observed_history", "bureau_only", "home_credit_only", "both_domains"])[ext.astype(int) + 2 * internal.astype(int)]
    assert np.array_equal(domain, coverage.eval_domain.to_numpy())
    assert np.array_equal(pmat.sum(axis=1), coverage.eval_source_breadth.to_numpy())
    assert coverage.eval_domain.value_counts().to_dict() == impact["coverage"]["domain_counts"]
    assert set(rules["planned_only_columns"]) == PLANNED_COLUMNS
    ok("raw_source_predicates_and_frozen_evaluation_coverage_independently_reconstructed")

    rejection_tests = []
    def rejected(name, fn):
        try: fn()
        except ProtocolViolation: rejection_tests.append({"test": name, "rejected": True}); return
        raise AssertionError(f"Unsafe request was accepted: {name}")
    check_feature_fit([0, 1], [0, 1], ["app__AMT_INCOME_TOTAL"], source_columns=["application_train.AMT_INCOME_TOTAL"])
    rejected("validation_row_in_feature_fit", lambda: check_feature_fit([0, 2], [0, 1], ["app__income"]))
    rejected("labels_in_feature_generation", lambda: check_feature_fit([0], [0], ["app__income"], y=np.array([1])))
    rejected("TARGET_predictor", lambda: check_predictor_schema(["app__TARGET"]))
    rejected("TARGET_source_provenance", lambda: check_predictor_schema(["app__renamed"], source_columns=["application_train.TARGET"]))
    rejected("evaluation_coverage_as_input", lambda: check_predictor_schema(["app__renamed"], source_files=["evaluation_coverage.csv"]))
    rejected("evaluation_cohort_predictor", lambda: check_predictor_schema(["eval_domain"]))
    rejected("ID_predictor", lambda: check_predictor_schema(["app__SK_ID_CURR"]))
    rejected("late_update_flag_predictor", lambda: check_predictor_schema(["bureau__has_late_update"]))
    rejected("ablated_source_leaked_via_cross_feature", lambda: check_ablation_dependencies(["bureau", "previous_application"], ["previous_application"]))
    check_ablation_dependencies(["bureau_balance"], ["bureau_balance"], ["bureau:ID-only"])
    for col in sorted(PLANNED_COLUMNS): rejected("plan_used_as_actual:" + col, lambda c=col: check_date_role(c, "observed_event"))
    rejected("inner_validation_labels_in_features", lambda: authorize_labels([2], "feature_encoding", [0, 1], [2], [3]))
    rejected("outer_labels_in_early_stopping", lambda: authorize_labels([3], "early_stopping", [0, 1], [2], [3]))
    rejected("outer_scoring_before_freeze", lambda: authorize_labels([3], "outer_scoring", [0, 1], [2], [3]))
    authorize_labels([2], "early_stopping", [0, 1], [2], [3])
    authorize_labels([3], "outer_scoring", [0, 1], [2], [3], feature_state_frozen=True)
    rejected("model_training_in_stage2", lambda: authorize_training(protocol))
    # Adversarial time fixtures use the public rule helper, while raw checks above did not.
    from protocol_guards import time_masks
    monthly = time_masks("bureau_balance", [-1, 0, 1, np.nan])
    assert monthly["value_record"].tolist() == [True, False, False, False]
    assert monthly["marker_only_record"].tolist() == [False, True, False, False]
    assert time_masks("bureau", [-1, 0, 1, np.nan])["predictive_record"].tolist() == [True, True, False, False]
    assert time_masks("actual_event", [-1, 0, 1, 365243, np.nan])["observed_event"].tolist() == [True, True, False, False, False]
    ok("negative_injection_and_label_time_ablation_firewall_tests")
    assert protocol["V3"]["challenge_type"] is None and not protocol["V3"]["challenge_split_created"]
    assert protocol["stage"] == 2 and not protocol["training_authorized"] and not protocol["hypotheses"]["H2_enabled"]
    assert len(lineage["ablation_specs"]) == 14
    for filename in ["build_stage2.py", "protocol_guards.py", "verify_stage2.py"]:
        tree = ast.parse((OUT / filename).read_text(encoding="utf-8"))
        assert not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"fit", "fit_transform", "predict", "train"} for node in ast.walk(tree))
    ok("stage2_scope_no_model_calls_H2_disabled_V3_unselected")
    for name, info in manifest["sources"].items():
        p = DATA / name; assert p.stat().st_size == info["size"] and p.stat().st_mtime_ns == info["mtime_ns"]
    report = {"status": "passed", "date": "2026-11-14", "checks": checks, "rejection_tests": rejection_tests,
        "outer_fold_summary": summaries, "applications": n,
        "all_applications_without_information_history_retained": int((coverage.eval_domain == "no_observed_history").sum()),
        "V3_challenge_type": None, "training_performed": False, "feature_matrix_created": False,
        "limitations": ["No model or feature pipeline has run, so no empirical generalization claim is made.", "Guards enforce their interfaces, not unrestricted Python/raw-file access or deliberately renamed undeclared leakage.", "Evaluation coverage may be inferable from legitimate source missingness even though group columns are forbidden as direct inputs."],
        "elapsed_seconds": time.perf_counter() - started}
    destination = OUT / "verification.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    reread = json.loads(destination.read_text(encoding="utf-8")); assert reread["status"] == "passed"
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    verify()
