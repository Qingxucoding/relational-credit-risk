"""Build frozen nested folds, evaluation-only coverage and source-row permissions.

No model fitting, learned preprocessing, feature selection or feature matrix.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd
from protocol_guards import PLANNED_COLUMNS, time_masks

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
DATA = ROOT / "data/raw"
SOURCES = ["bureau", "bureau_balance", "previous_application", "POS_CASH_balance", "credit_card_balance", "installments_payments"]
CHUNK = 500_000


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def stratified_assignment(labels, k, seed):
    """Shuffle each class; assign cyclically, carrying the class offset forward.

    Guarantees per-class and overall fold-size differences <= 1.
    This is a documented NumPy implementation, not sklearn.StratifiedKFold.
    """
    rng = np.random.default_rng(seed)
    result = np.empty(len(labels), dtype=np.int8)
    offset = 0
    for value in np.unique(labels):
        rows = np.flatnonzero(labels == value)
        rows = rng.permutation(rows)
        result[rows] = (np.arange(len(rows)) + offset) % k + 1
        offset = (offset + len(rows)) % k
    return result


def build_coverage(application_ids):
    # Deliberately accepts IDs only; it never reads TARGET or any label vector.
    index = pd.Index(application_ids)
    n = len(index)
    raw = {k: np.zeros(n, dtype=np.int64) for k in SOURCES}
    value = {k: np.zeros(n, dtype=np.int64) for k in SOURCES}
    marker = {k: np.zeros(n, dtype=np.int64) for k in SOURCES}
    masks = {}
    impact = {}

    def add(array, curr, use=None):
        loc = index.get_indexer(pd.Series(curr).fillna(-1).to_numpy(dtype=np.int64))
        keep = loc >= 0
        if use is not None: keep &= np.asarray(use, dtype=bool)
        array += np.bincount(loc[keep], minlength=n)
        return loc

    b = pd.read_csv(DATA / "bureau.csv", usecols=["SK_ID_BUREAU", "SK_ID_CURR", "DAYS_CREDIT_UPDATE", "DAYS_CREDIT_ENDDATE"])
    if b.SK_ID_BUREAU.isna().any() or b.SK_ID_BUREAU.duplicated().any():
        raise RuntimeError("Nonunique/missing bureau bridge key")
    bridge = pd.Series(b.SK_ID_CURR.to_numpy(), index=pd.Index(b.SK_ID_BUREAU))
    late_bridge = pd.Series(b.DAYS_CREDIT_UPDATE.gt(0).to_numpy(), index=pd.Index(b.SK_ID_BUREAU))
    eligible = time_masks("bureau", b.DAYS_CREDIT_UPDATE)["predictive_record"]
    masks["bureau__predictive_record"] = eligible
    loc = add(raw["bureau"], b.SK_ID_CURR)
    add(value["bureau"], b.SK_ID_CURR, eligible)
    late = b.DAYS_CREDIT_UPDATE.gt(0).to_numpy()
    labeled = loc >= 0
    impact["bureau"] = {"all_records": len(b), "late_records_all": int(late.sum()),
        "late_records_labeled": int((late & labeled).sum()),
        "late_applications_labeled": int(b.loc[late & labeled, "SK_ID_CURR"].nunique()),
        "planned_positive_enddate_labeled": int((labeled & b.DAYS_CREDIT_ENDDATE.gt(0) & b.DAYS_CREDIT_ENDDATE.ne(365243)).sum())}
    prev_cols = ["SK_ID_CURR", "SK_ID_PREV", "DAYS_DECISION"] + sorted({x.split(".")[1] for x in PLANNED_COLUMNS if x.startswith("previous_application.")})
    prev = pd.read_csv(DATA / "previous_application.csv", usecols=prev_cols)
    if prev.SK_ID_PREV.isna().any() or prev.SK_ID_PREV.duplicated().any(): raise RuntimeError("Invalid previous-application key")
    prev_bridge = pd.Series(prev.SK_ID_CURR.to_numpy(), index=pd.Index(prev.SK_ID_PREV))
    previous_ok = time_masks("actual_event", prev.DAYS_DECISION)["observed_event"]
    masks["previous_application__decision_at_or_before_t0"] = previous_ok
    loc = add(raw["previous_application"], prev.SK_ID_CURR)
    add(value["previous_application"], prev.SK_ID_CURR, previous_ok)
    impact["previous_application"] = {"all_records": len(prev), "ineligible_decision_rows_labeled": int(((loc >= 0) & ~previous_ok).sum()), "planned_fields": {}}
    for col in prev.columns:
        if col.startswith("DAYS_") and col != "DAYS_DECISION":
            impact["previous_application"]["planned_fields"][col] = {"positive_non_sentinel_labeled": int(((loc >= 0) & prev[col].gt(0) & prev[col].ne(365243)).sum()), "role": "planned_only"}
    del prev

    for name in ["bureau_balance", "POS_CASH_balance", "credit_card_balance", "installments_payments"]:
        if name == "bureau_balance": cols = ["SK_ID_BUREAU", "MONTHS_BALANCE"]
        elif name == "installments_payments": cols = ["SK_ID_PREV", "SK_ID_CURR", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_PAYMENT"]
        else: cols = ["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE"]
        blocks = {}; stats = {"all_records": 0, "labeled_records": 0, "unmatched_parent_rows_labeled": 0, "parent_owner_conflicts": 0}
        month0_ids = set(); late_bridge_ids = set()
        for chunk in pd.read_csv(DATA / f"{name}.csv", usecols=cols, chunksize=CHUNK):
            if name == "bureau_balance":
                curr = chunk.SK_ID_BUREAU.map(bridge)
                through_late = chunk.SK_ID_BUREAU.map(late_bridge).eq(True).to_numpy(dtype=bool)
                unmatched = curr.isna()
            else:
                curr = chunk.SK_ID_CURR
                owner = chunk.SK_ID_PREV.map(prev_bridge)
                unmatched = owner.isna()
                stats["parent_owner_conflicts"] += int((owner.notna() & owner.ne(curr)).sum())
            loc = add(raw[name], curr)
            labeled = loc >= 0
            stats["all_records"] += len(chunk); stats["labeled_records"] += int(labeled.sum())
            stats["unmatched_parent_rows_labeled"] += int((unmatched & labeled).sum())
            if name != "installments_payments":
                m = time_masks(name, chunk.MONTHS_BALANCE)
                val, flag = m["value_record"], m["marker_only_record"]
                add(value[name], curr, val); add(marker[name], curr, flag)
                blocks.setdefault("value_record", []).append(val)
                blocks.setdefault("month0_marker_only", []).append(flag)
                for tag, keep in [("month0_records_all", flag), ("month0_records_labeled", flag & labeled), ("future_month_records_labeled", chunk.MONTHS_BALANCE.gt(0).to_numpy() & labeled)]:
                    stats[tag] = stats.get(tag, 0) + int(keep.sum())
                month0_ids.update(np.asarray(curr)[flag & labeled].astype(np.int64).tolist())
                if name == "bureau_balance":
                    keep = through_late & labeled
                    stats["labeled_rows_via_late_bureau_id_bridge"] = stats.get("labeled_rows_via_late_bureau_id_bridge", 0) + int(keep.sum())
                    late_bridge_ids.update(np.asarray(curr)[keep].astype(np.int64).tolist())
            else:
                schedule = time_masks("actual_event", chunk.DAYS_INSTALMENT)["observed_event"]
                actual_time = time_masks("actual_event", chunk.DAYS_ENTRY_PAYMENT)["observed_event"]
                actual = actual_time & chunk.AMT_PAYMENT.notna().to_numpy()
                info = schedule | actual
                add(value[name], curr, info)
                blocks.setdefault("past_or_current_scheduled_due", []).append(schedule)
                blocks.setdefault("actual_payment_observed", []).append(actual)
                for tag, keep in [("actual_payment_not_usable_labeled", ~actual & labeled), ("actual_payment_after_t0_labeled", chunk.DAYS_ENTRY_PAYMENT.gt(0).to_numpy() & labeled), ("source_record_not_usable_labeled", ~info & labeled)]: stats[tag] = stats.get(tag, 0) + int(keep.sum())
            if stats["parent_owner_conflicts"]: raise RuntimeError(f"Owner conflict in {name}")
        for key, pieces in blocks.items(): masks[f"{name}__{key}"] = np.concatenate(pieces)
        stats["month0_applications_labeled"] = len(month0_ids)
        if name == "bureau_balance": stats["labeled_applications_via_late_bureau_id_bridge"] = len(late_bridge_ids)
        impact[name] = stats

    evaluation = pd.DataFrame({"row_index": np.arange(n), "SK_ID_CURR": application_ids})
    raw_matrix = np.column_stack([raw[s] > 0 for s in SOURCES])
    value_matrix = np.column_stack([value[s] > 0 for s in SOURCES])
    info_matrix = np.column_stack([(value[s] + marker[s]) > 0 for s in SOURCES])
    for j, name in enumerate(SOURCES):
        evaluation[f"eval_{name}_information_present"] = info_matrix[:, j].astype(np.int8)
        evaluation[f"eval_{name}_value_present"] = value_matrix[:, j].astype(np.int8)
        evaluation[f"eval_{name}_month0_present"] = (marker[name] > 0).astype(np.int8)
    def domains(matrix):
        external = matrix[:, :2].any(axis=1); internal = matrix[:, 2:].any(axis=1)
        return np.select([~external & ~internal, external & ~internal, ~external & internal], ["no_observed_history", "bureau_only", "home_credit_only"], default="both_domains")
    evaluation["eval_domain"] = domains(info_matrix)
    evaluation["eval_value_domain"] = domains(value_matrix)
    evaluation["eval_source_breadth"] = info_matrix.sum(axis=1)
    count = evaluation.eval_source_breadth.to_numpy()
    evaluation["eval_breadth_band"] = np.select([count == 0, count == 1, count <= 3], ["0", "1", "2-3"], default="4-6")
    evaluation["eval_bb_marker_only"] = ((marker["bureau_balance"] > 0) & (value["bureau_balance"] == 0)).astype(np.int8)
    impact["coverage"] = {"raw_to_frozen_any_source_changed_applications": int(np.any(raw_matrix != info_matrix, axis=1).sum()),
        "raw_to_frozen_domain_changed_applications": int((domains(raw_matrix) != domains(info_matrix)).sum()),
        "bb_marker_only_applications": int(evaluation.eval_bb_marker_only.sum()),
        "domain_counts": evaluation.eval_domain.value_counts().to_dict(),
        "value_domain_counts": evaluation.eval_value_domain.value_counts().to_dict(),
        "breadth_counts": evaluation.eval_breadth_band.value_counts().to_dict(),
        "source_coverage": {s: {"raw": int(raw_matrix[:, j].sum()), "frozen_information": int(info_matrix[:, j].sum()), "frozen_value": int(value_matrix[:, j].sum())} for j, s in enumerate(SOURCES)}}
    return evaluation, masks, impact


def main():
    begin = time.perf_counter()
    if (OUT / "freeze_manifest.json").exists(): raise RuntimeError("Stage 2 already frozen; do not overwrite.")
    stage1 = json.loads((ROOT / "stage1/stage1_audit_2026-11-14.json").read_text(encoding="utf-8"))
    sources = {}
    for name, previous in stage1["source_integrity"].items():
        path = DATA / name; digest = sha(path)
        if digest != previous["sha256"]: raise RuntimeError(f"Source drift from stage 1: {name}")
        sources[name] = {"sha256": digest, "rows": None, "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
    app = pd.read_csv(DATA / "application_train.csv", usecols=["SK_ID_CURR", "TARGET"])
    ids = app.SK_ID_CURR.to_numpy(dtype=np.int64); labels = app.TARGET.to_numpy(dtype=np.int8)
    if len(np.unique(ids)) != len(ids) or set(labels) != {0, 1}: raise RuntimeError("Invalid population.")
    protocol = {
        "version": "stage2_v1", "freeze_date": "2026-11-14", "stage": 2, "training_authorized": False,
        "population": {"rows": len(ids), "id": "SK_ID_CURR", "row_index": "zero-based original application_train.csv order", "keep_all_applications": True},
        "hypotheses": {"primary": "H1", "explanatory": "H3", "H2_enabled": False},
        "main_evaluation": {"name": "V2", "outer_folds": 5, "inner_folds": 3, "stratification": "TARGET only", "outer_seed": 20261114, "inner_seeds": {str(i): 20261114 + 1000 + i for i in range(1, 6)}, "allocator": "NumPy per-class shuffle then cyclic assignment with carried class offset", "scikit_learn_used": False, "fold_labels": "outer 1..5; inner 1..3; -1 denotes not in this outer training set", "metric": "ROC-AUC", "outer_early_stopping": False},
        "V1_main_evaluation": False,
        "V3": {"role": "H3 supplementary coverage stress test", "challenge_type": None, "challenge_split_created": False, "must_be_chosen_before_viewing_V2_subgroup_scores": True},
        "label_firewall": {"stratification_and_aggregate_checks": "allowed", "feature_generation_encoding_screening": "no label argument; no validation labels", "supervised_feature_generation_target_encoding_and_screening": "disabled in this protocol", "inner_validation": "early stopping and predeclared model/hyperparameter selection only", "outer_validation": "final scoring only, after feature state and candidate are frozen", "roles_are_local_to_active_split": True, "outer_refit": "all outer-training labels may train the estimator after inner selection; old inner-validation membership is no longer an active holdout", "outer_refit_rounds": "median of the three inner best_iteration values; never outer early stopping", "unrestricted_python_or_raw_file_access_sandboxed": False},
        "time_policy": {"bureau_update_positive": "exclude entire row from bureau predictive derivatives; keep application", "bureau_missing_update": "quarantine unknown update; no missing cases in release", "bureau_id_bridge": "all raw ID pairs usable for joining independent bureau_balance rows; no parent business values or late-update flags become predictors", "monthly_zero": "one Boolean presence marker only; no numeric/status/count/last/recency/trend contribution", "monthly_values": "MONTHS_BALANCE < 0 only", "planned_dates": "planned namespace only, never observed-event or actual delinquency timing", "actual_events": "finite relative date <= 0; no 365243; missing is unknown", "no_pseudo_calendar": True},
        "evaluation_coverage": {"file": "evaluation_coverage.csv", "features_forbidden": True, "primary_definition": "source information permitted by time policy, including allowed month-0 Boolean marker", "secondary_definition": "negative-month/event values without marker-only presence", "domains": ["no_observed_history", "bureau_only", "home_credit_only", "both_domains"], "breadth_bands": ["0", "1", "2-3", "4-6"], "fixed_for_all_ablations": True},
        "defaults_requiring_disclosure": ["random seeds are implementation constants, not time", "planned-only treatment includes ambiguous previous_application due/termination fields", "ID-only late bureau bridge retained without business values", "coverage means permitted information, marker-only has an explicit separate flag"],
        "remaining_before_training": ["stage 3 authorization", "predeclared estimator candidates/budgets/selection tie-breaks", "V3 challenge type remains user-selected", "resolve or continue quarantining dictionary-semantic uncertainties"],
        "runtime": {"numpy": np.__version__, "pandas": pd.__version__},
    }
    dump(OUT / "protocol.json", protocol)
    protocol_hash = sha(OUT / "protocol.json")
    row = np.arange(len(ids), dtype=np.int32)
    assignment = stratified_assignment(labels, 5, 20261114)
    membership = pd.DataFrame({"row_index": row, "SK_ID_CURR": ids, "outer_validation_fold": assignment})
    arrays = {"row_index": row, "SK_ID_CURR": ids}
    fold_stats = []
    def stats(tag, ix):
        return {"split": tag, "rows": len(ix), "positives": int(labels[ix].sum()), "negatives": int(len(ix) - labels[ix].sum())}
    for outer in range(1, 6):
        ot = row[assignment != outer]; ov = row[assignment == outer]
        arrays[f"outer_{outer}_train_idx"] = ot; arrays[f"outer_{outer}_validation_idx"] = ov
        local = stratified_assignment(labels[ot], 3, 20261114 + 1000 + outer)
        col = np.full(len(ids), -1, dtype=np.int8); col[ot] = local
        membership[f"inner_validation_fold_for_outer_{outer}"] = col
        fold_stats.extend([stats(f"outer_{outer}_train", ot), stats(f"outer_{outer}_validation", ov)])
        for inner in range(1, 4):
            it = ot[local != inner]; iv = ot[local == inner]
            arrays[f"outer_{outer}_inner_{inner}_train_idx"] = it
            arrays[f"outer_{outer}_inner_{inner}_validation_idx"] = iv
            fold_stats.extend([stats(f"outer_{outer}_inner_{inner}_train", it), stats(f"outer_{outer}_inner_{inner}_validation", iv)])
    membership.to_csv(OUT / "fold_assignments.csv", index=False)
    np.savez_compressed(OUT / "nested_fold_indices.npz", **arrays)
    dump(OUT / "fold_summary.json", {"protocol_sha256": protocol_hash, "splits": fold_stats, "row_labels_exported": False})
    coverage, row_masks, impact = build_coverage(ids)
    coverage.to_csv(OUT / "evaluation_coverage.csv", index=False)
    np.savez_compressed(OUT / "source_row_permissions.npz", **row_masks)
    dump(OUT / "impact_summary.json", impact)
    dictionary = []
    with (DATA / "HomeCredit_columns_description.csv").open(encoding="cp1252", newline="") as stream:
        for rec in csv.DictReader(stream):
            if rec["Row"].startswith(("DAYS_", "MONTHS_")) or rec["Row"] in {"TARGET", "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"}: dictionary.append(rec)
    rules = {"protocol_sha256": protocol_hash, "mask_indexing": "each mask indexes original rows of its own raw CSV, not application rows", "planned_only_columns": sorted(PLANNED_COLUMNS), "shared_rules": protocol["time_policy"], "dictionary_evidence": dictionary, "field_rules": {
        "bureau.*": "exclude every business value, count and flag from late-update bureau rows",
        "bureau_balance.*": "negative-month values only; month 0 contributes one Boolean presence marker only",
        "POS_CASH_balance.*": "negative-month values only; month 0 contributes one Boolean presence marker only",
        "credit_card_balance.*": "negative-month values only; month 0 contributes one Boolean presence marker only",
        "installments_payments.AMT_PAYMENT": "use only when actual payment date is finite and <=0; missing not zero",
        "installments_payments.DAYS_INSTALMENT": "contractual schedule only, no proof of actual payment",
        "application_train.TARGET": "label/control only", "*.SK_ID_*": "join/index only", "evaluation_coverage.*": "evaluation only, no predictors",
    }, "source_masks": {k: {"length": len(v), "allowed_records": int(v.sum())} for k, v in row_masks.items()}}
    dump(OUT / "feature_time_rules.json", rules)
    lineage = {"protocol_sha256": protocol_hash, "prediction_unit": "current application", "root_source": "application_train.csv", "root_key": "SK_ID_CURR", "join_semantics": "aggregate source to one row per application then left join; retain all root IDs", "raw_source_directory": str(DATA), "sources": sources, "groups": {}}
    for s in SOURCES:
        lineage["groups"][s] = {"prediction_dependencies": [s], "join_path": ["SK_ID_BUREAU", "bureau ID-only bridge", "SK_ID_CURR"] if s == "bureau_balance" else ["SK_ID_CURR"], "join_only_dependencies": ["bureau:SK_ID_BUREAU,SK_ID_CURR"] if s == "bureau_balance" else [], "previous_application_inner_join_required": False, "row_permissions_prefix": s + "__", "zero_month_marker_belongs_to_source": s in {"bureau_balance", "POS_CASH_balance", "credit_card_balance"}}
    lineage["cross_source_predictors"] = {"created": False, "future_requirement": "declare every prediction dependency; ablation removes descendants of the removed source; join-only IDs do not count as business predictors"}
    lineage["ablation_specs"] = [{"name": "B0", "active_history_sources": []}, {"name": "Full", "active_history_sources": SOURCES}]
    for s in SOURCES:
        lineage["ablation_specs"].append({"name": "B0_plus_" + s, "active_history_sources": [s]})
        lineage["ablation_specs"].append({"name": "Full_minus_" + s, "active_history_sources": [x for x in SOURCES if x != s]})
    dump(OUT / "source_lineage.json", lineage)
    for name, info in sources.items():
        p = DATA / name
        if p.stat().st_size != info["size"] or p.stat().st_mtime_ns != info["mtime_ns"]: raise RuntimeError(f"Source changed while building: {name}")
    immutable = ["protocol.json", "fold_assignments.csv", "nested_fold_indices.npz", "fold_summary.json", "evaluation_coverage.csv", "source_row_permissions.npz", "impact_summary.json", "feature_time_rules.json", "source_lineage.json", "build_stage2.py", "protocol_guards.py", "verify_stage2.py"]
    manifest = {"protocol_sha256": protocol_hash, "artifacts": {name: {"sha256": sha(OUT / name), "bytes": (OUT / name).stat().st_size} for name in immutable}, "sources": sources, "training_performed": False, "feature_matrix_created": False, "V3_challenge_type": None, "elapsed_seconds": time.perf_counter() - begin}
    dump(OUT / "freeze_manifest.json", manifest)
    print(json.dumps({"status": "built; independent verification required", "directory": str(OUT), "impact": impact, "elapsed_seconds": manifest["elapsed_seconds"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
