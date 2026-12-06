"""Stage 1 structural/availability audit only; no features, splits or models.

Reads the released Home Credit CSVs and writes aggregate diagnostics only.
Applicant-level diagnostic arrays are held in memory and are not exported.
No source records are rewritten or removed.
"""
from pathlib import Path
import csv
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw"
OUT = Path(__file__).resolve().parent
CHUNK = 500_000
DATE = "2026-11-14"


def native(value):
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def time_profile(series):
    s = pd.to_numeric(series, errors="coerce")
    normal = s[s.notna() & s.ne(365243)]
    return {
        "rows": len(s), "missing": int(s.isna().sum()),
        "sentinel_365243": int(s.eq(365243).sum()),
        "negative": int(normal.lt(0).sum()),
        "zero": int(normal.eq(0).sum()),
        "positive_excluding_sentinel": int(normal.gt(0).sum()),
        "min_excluding_sentinel": float(normal.min()) if len(normal) else None,
        "max_excluding_sentinel": float(normal.max()) if len(normal) else None,
    }


def combine_profile(total, new):
    if not total:
        return new.copy()
    for k in ["rows", "missing", "sentinel_365243", "negative", "zero", "positive_excluding_sentinel"]:
        total[k] += new[k]
    for k, op in [("min_excluding_sentinel", min), ("max_excluding_sentinel", max)]:
        vals = [v for v in [total[k], new[k]] if v is not None]
        total[k] = op(vals) if vals else None
    return total


def ints(series):
    return series.fillna(-1).to_numpy(dtype=np.int64)


def main():
    begin = time.perf_counter()
    files = sorted(DATA.glob("*.csv"))
    before = {f.name: {"size": f.stat().st_size, "mtime_ns": f.stat().st_mtime_ns} for f in files}
    app = pd.read_csv(DATA / "application_train.csv", usecols=["SK_ID_CURR", "TARGET"])
    if app.SK_ID_CURR.isna().any() or app.SK_ID_CURR.duplicated().any():
        raise RuntimeError("Application key is missing or non-unique; audit requires a unique population.")
    idx = pd.Index(app.SK_ID_CURR.to_numpy())
    n = len(app)
    report = {
        "audit_date": DATE,
        "scope": "structural, relative-time and raw-history-coverage audit only",
        "not_performed": ["model fitting", "validation split creation", "feature matrix export", "record cleaning", "H2 window feature experiments"],
        "accepted_user_decisions": {
            "option": "A", "primary": "H1", "explanatory": "H3",
            "conditional": "H2 only after H1 is supported",
            "no_pseudo_time": True, "keep_no_history_applications": True,
            "ablation": ["baseline + single source", "full model - single source"],
            "validation_choice": None,
        },
        "application": {"rows": n, "unique_keys": len(idx), "positive_labels": int(app.TARGET.sum()), "target_values": sorted(app.TARGET.unique().tolist())},
        "tables": {}, "time_profiles": {}, "coverage": {}, "source_integrity": {},
    }
    counts = {}
    past_counts = {}
    parent_maps = {}

    def add_rows(target, curr, mask=None):
        loc = idx.get_indexer(ints(curr))
        valid = loc >= 0
        if mask is not None:
            valid &= np.asarray(mask, dtype=bool)
        target += np.bincount(loc[valid], minlength=n)
        return loc

    parents = [
        ("bureau", "SK_ID_BUREAU", ["DAYS_CREDIT", "DAYS_CREDIT_ENDDATE", "DAYS_ENDDATE_FACT", "DAYS_CREDIT_UPDATE"]),
        ("previous_application", "SK_ID_PREV", ["DAYS_DECISION", "DAYS_FIRST_DRAWING", "DAYS_FIRST_DUE", "DAYS_LAST_DUE_1ST_VERSION", "DAYS_LAST_DUE", "DAYS_TERMINATION"]),
    ]
    for name, key, times in parents:
        frame = pd.read_csv(DATA / f"{name}.csv", usecols=[key, "SK_ID_CURR"] + times)
        if frame[key].isna().any() or frame[key].duplicated().any():
            raise RuntimeError(f"Parent key {name}.{key} is not unique and complete.")
        parent_maps[name] = pd.Series(frame.SK_ID_CURR.to_numpy(), index=pd.Index(frame[key].to_numpy()))
        counts[name] = np.zeros(n, dtype=np.int64)
        past_counts[name] = np.zeros(n, dtype=np.int64)
        loc = add_rows(counts[name], frame.SK_ID_CURR)
        relevant = loc >= 0
        event = "DAYS_CREDIT" if name == "bureau" else "DAYS_DECISION"
        add_rows(past_counts[name], frame.SK_ID_CURR, frame[event].lt(0))
        report["tables"][name] = {
            "rows": len(frame), "unique_primary_key": int(frame[key].nunique()),
            "missing_application_key": int(frame.SK_ID_CURR.isna().sum()),
            "unique_application_ids_all_history": int(frame.SK_ID_CURR.nunique()),
            "rows_matching_labeled_applications": int(relevant.sum()),
            "rows_outside_labeled_population": int((~relevant).sum()),
        }
        if name == "bureau":
            future_update = relevant & frame.DAYS_CREDIT_UPDATE.gt(0) & frame.DAYS_CREDIT_UPDATE.ne(365243)
            report.setdefault("additional_checks", {})["bureau_update_after_t0"] = {
                "labeled_rows": int(future_update.sum()),
                "labeled_applications": int(frame.loc[future_update, "SK_ID_CURR"].nunique()),
                "maximum_relative_day": int(frame.loc[future_update, "DAYS_CREDIT_UPDATE"].max()) if future_update.any() else None,
            }
        for col in times:
            report["time_profiles"][f"{name}.{col}"] = {
                "all_rows": time_profile(frame[col]),
                "labeled_population_rows": time_profile(frame.loc[relevant, col]),
            }
        print(json.dumps({"completed": name, "rows": len(frame)}), flush=True)
        del frame

    specs = [
        ("bureau_balance", ["SK_ID_BUREAU", "MONTHS_BALANCE"], ["MONTHS_BALANCE"], "bureau"),
        ("POS_CASH_balance", ["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE"], ["MONTHS_BALANCE"], "previous_application"),
        ("credit_card_balance", ["SK_ID_PREV", "SK_ID_CURR", "MONTHS_BALANCE"], ["MONTHS_BALANCE"], "previous_application"),
        ("installments_payments", ["SK_ID_PREV", "SK_ID_CURR", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_PAYMENT"], ["DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT"], "previous_application"),
    ]
    for name, usecols, times, parent in specs:
        counts[name] = np.zeros(n, dtype=np.int64)
        past_counts[name] = np.zeros(n, dtype=np.int64)
        key = "SK_ID_BUREAU" if name == "bureau_balance" else "SK_ID_PREV"
        mapping = parent_maps[parent]
        stats = {"rows": 0, "rows_matching_labeled_applications": 0,
                 "rows_outside_labeled_population": 0, "missing_child_contract_key": 0,
                 "missing_direct_application_key": 0, "rows_with_no_parent_key_match": 0,
                 "rows_with_parent_application_id_disagreement": 0,
                 "labeled_rows_with_no_parent_key_match": 0,
                 "labeled_rows_with_parent_application_id_disagreement": 0}
        pairs = []
        for chunk in pd.read_csv(DATA / f"{name}.csv", usecols=usecols, chunksize=CHUNK):
            owner = chunk[key].map(mapping)
            missing_parent = owner.isna()
            curr = owner if name == "bureau_balance" else chunk.SK_ID_CURR
            loc = add_rows(counts[name], curr)
            relevant = loc >= 0
            disagreement = owner.notna() & curr.notna() & owner.ne(curr)
            stats["rows"] += len(chunk)
            stats["rows_matching_labeled_applications"] += int(relevant.sum())
            stats["rows_outside_labeled_population"] += int((~relevant).sum())
            stats["missing_child_contract_key"] += int(chunk[key].isna().sum())
            if name != "bureau_balance":
                stats["missing_direct_application_key"] += int(curr.isna().sum())
            stats["rows_with_no_parent_key_match"] += int(missing_parent.sum())
            stats["rows_with_parent_application_id_disagreement"] += int(disagreement.sum())
            stats["labeled_rows_with_no_parent_key_match"] += int((missing_parent & relevant).sum())
            stats["labeled_rows_with_parent_application_id_disagreement"] += int((disagreement & relevant).sum())
            observed_time = "DAYS_ENTRY_PAYMENT" if name == "installments_payments" else "MONTHS_BALANCE"
            add_rows(past_counts[name], curr, chunk[observed_time].lt(0))
            for col in times:
                k = f"{name}.{col}"
                item = report["time_profiles"].setdefault(k, {"all_rows": {}, "labeled_population_rows": {}})
                item["all_rows"] = combine_profile(item["all_rows"], time_profile(chunk[col]))
                item["labeled_population_rows"] = combine_profile(item["labeled_population_rows"], time_profile(chunk.loc[relevant, col]))
            if name == "installments_payments":
                stats["labeled_payment_present_date_missing"] = stats.get("labeled_payment_present_date_missing", 0) + int((relevant & chunk.AMT_PAYMENT.notna() & chunk.DAYS_ENTRY_PAYMENT.isna()).sum())
                stats["labeled_actual_payment_after_t0"] = stats.get("labeled_actual_payment_after_t0", 0) + int((relevant & chunk.DAYS_ENTRY_PAYMENT.gt(0) & chunk.DAYS_ENTRY_PAYMENT.ne(365243)).sum())
                stats["labeled_scheduled_due_after_t0"] = stats.get("labeled_scheduled_due_after_t0", 0) + int((relevant & chunk.DAYS_INSTALMENT.gt(0) & chunk.DAYS_INSTALMENT.ne(365243)).sum())
            if relevant.any():
                pair = pd.DataFrame({key: chunk.loc[relevant, key].to_numpy(), "SK_ID_CURR": np.asarray(curr)[relevant]})
                pairs.append(pair.drop_duplicates())
        pair = pd.concat(pairs, ignore_index=True).drop_duplicates() if pairs else pd.DataFrame(columns=[key, "SK_ID_CURR"])
        stats["unique_contract_ids_in_labeled_population"] = int(pair[key].nunique())
        stats["contract_ids_mapping_to_multiple_labeled_applications"] = int(pair.groupby(key).SK_ID_CURR.nunique().gt(1).sum())
        contract_counts = np.zeros(n, dtype=np.int64)
        if len(pair): add_rows(contract_counts, pair.SK_ID_CURR)
        positive = contract_counts[contract_counts > 0]
        stats["unique_contracts_per_covered_application_quantiles"] = {str(q): float(np.quantile(positive, q)) for q in [0, .25, .5, .75, .95, 1]} if len(positive) else {}
        report["tables"][name] = stats
        print(json.dumps({"completed": name, "rows": stats["rows"]}), flush=True)
        del pairs, pair

    names = ["bureau", "bureau_balance", "previous_application", "POS_CASH_balance", "credit_card_balance", "installments_payments"]
    matrix = np.column_stack([counts[k] > 0 for k in names])
    past = np.column_stack([past_counts[k] > 0 for k in names])
    breadth = matrix.sum(axis=1)
    y = app.TARGET.to_numpy()
    def summary(mask):
        k = int(mask.sum())
        return {"applications": k, "percent": 100 * k / n,
                "positive_labels": int(y[mask].sum()),
                "negative_labels": int(k - y[mask].sum())}
    for j, name in enumerate(names):
        report["coverage"][name] = summary(matrix[:, j])
        report["coverage"][name]["strict_negative_record_time_scenario"] = summary(past[:, j])
        report["coverage"][name]["raw_covered_but_not_strict_negative_time"] = int((matrix[:, j] & ~past[:, j]).sum())
    ext = matrix[:, 0]
    internal = matrix[:, 2:].any(axis=1)
    report["coverage_domains"] = {name: summary(mask) for name, mask in [
        ("no_observed_history", ~ext & ~internal), ("bureau_only", ext & ~internal),
        ("home_credit_only", ~ext & internal), ("both_domains", ext & internal)]}
    report["coverage_breadth"] = {str(k): summary(breadth == k) for k in range(7)}
    report["coverage_breadth_bands"] = {name: summary(mask) for name, mask in [
        ("0_sources", breadth == 0), ("1_source", breadth == 1),
        ("2_to_3_sources", (breadth >= 2) & (breadth <= 3)), ("4_to_6_sources", breadth >= 4)]}
    report["coverage_patterns"] = []
    for pattern in np.unique(matrix.astype(np.uint8).dot(1 << np.arange(6))):
        mask = matrix.astype(np.uint8).dot(1 << np.arange(6)) == pattern
        report["coverage_patterns"].append({"pattern": int(pattern), "sources": [names[j] for j in range(6) if pattern & (1 << j)], **summary(mask)})
    report["coverage_time_caveat"] = "Raw table presence and strict-negative event/snapshot-time scenarios are descriptive only. Negative time does not prove publication availability; same-month rows and ambiguous status updates need policy review. No time policy or validation strategy selected."
    report["additional_checks"].update({
        "labeled_applications_with_child_home_credit_history_but_no_previous_application_row": sum(x["applications"] for x in report["coverage_patterns"] if not x["pattern"] & 4 and x["pattern"] & 56),
        "fine_coverage_patterns_with_only_one_target_class": sum(1 for x in report["coverage_patterns"] if x["positive_labels"] == 0 or x["negative_labels"] == 0),
        "current_month_bureau_balance_labeled_rows": report["time_profiles"]["bureau_balance.MONTHS_BALANCE"]["labeled_population_rows"]["zero"],
    })
    with (DATA / "HomeCredit_columns_description.csv").open(encoding="cp1252", newline="") as stream:
        dictionary = list(csv.DictReader(stream))
    report["dictionary_review"] = [r for r in dictionary if any(x in r["Row"] for x in ["DAYS_", "MONTHS_", "EXT_SOURCE", "TARGET", "SK_ID_"])]
    app_times = pd.read_csv(DATA / "application_train.csv", usecols=["DAYS_EMPLOYED", "DAYS_BIRTH", "DAYS_REGISTRATION", "DAYS_ID_PUBLISH", "DAYS_LAST_PHONE_CHANGE"])
    report["application_relative_times"] = {k: time_profile(app_times[k]) for k in app_times.columns}
    for f in files:
        current = {"size": f.stat().st_size, "mtime_ns": f.stat().st_mtime_ns}
        if current != before[f.name]:
            raise RuntimeError(f"Source metadata changed during audit: {f.name}")
        h = hashlib.sha256()
        with f.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""): h.update(block)
        report["source_integrity"][f.name] = {**current, "sha256": h.hexdigest(), "metadata_unchanged_during_audit": True}
    assert sum(x["applications"] for x in report["coverage_domains"].values()) == n
    assert sum(x["applications"] for x in report["coverage_breadth_bands"].values()) == n
    assert np.all(~matrix[:, 1] | matrix[:, 0]), "Balance coverage has no bureau bridge"
    assert np.all(past <= matrix)
    assert all(report["coverage"][k]["applications"] <= n for k in names)
    report["elapsed_seconds"] = time.perf_counter() - begin
    report["checks"] = {"all_labeled_applications_retained_in_audit": True, "coverage_partitions_reconcile": True, "source_metadata_unchanged": True, "no_model_or_split_created": True}
    destination = OUT / "stage1_audit_2026-11-14.json"
    if destination.exists():
        raise RuntimeError("Audit output already exists; do not overwrite without checking previous result.")
    destination.write_text(json.dumps(native(report), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    reread = json.loads(destination.read_text(encoding="utf-8"))
    assert reread["application"]["rows"] == n
    print(json.dumps({"saved": str(destination), "application": reread["application"], "domains": reread["coverage_domains"], "breadth": reread["coverage_breadth_bands"], "checks": reread["checks"], "elapsed_seconds": reread["elapsed_seconds"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
