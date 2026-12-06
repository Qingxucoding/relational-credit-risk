"""Fixed C=1 L2 Logistic CPU baseline: 15 inner diagnostics, 5 outer scores."""
import logistic_support as support
from logistic_support import ROOT, digest, rows_digest, write_json, make_preprocessor, state, state_digest, metrics, memory_mib
from pathlib import Path
import gc
import json
import sys
import threading
import time
import warnings
import numpy as np
import pandas as pd
import scipy
from scipy import sparse
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.exceptions import ConvergenceWarning
import joblib
import threadpoolctl
from b0_contract import load_b0, check_names
from protocol_guards import authorize_labels

OUT = Path(__file__).resolve().parent
B0 = ROOT / "stage3/B0_v1"
PARENT = ROOT / "stage2"


def main():
    if (OUT / "run_spec.json").exists(): raise RuntimeError("Run is frozen already; inspect checkpoints before any recovery.")
    start = time.perf_counter()
    for folder in ["models", "fit_audits", "validation_predictions"]: (OUT / folder).mkdir(exist_ok=True)
    b0_manifest = json.loads((B0 / "freeze_manifest.json").read_text(encoding="utf-8"))
    for name, info in b0_manifest["artifacts"].items(): assert digest(B0 / name) == info["sha256"]
    folds_manifest = json.loads((PARENT / "freeze_manifest.json").read_text(encoding="utf-8"))
    assert digest(PARENT / "nested_fold_indices.npz") == folds_manifest["artifacts"]["nested_fold_indices.npz"]["sha256"]
    x = load_b0(B0); check_names(list(x))
    schema = json.loads((B0 / "feature_schema.json").read_text(encoding="utf-8"))
    categorical = schema["categorical_columns"]; numeric = [c for c in x if c not in categorical]
    assert len(numeric) == 105 and len(categorical) == 16
    assert not any(x[c].eq("__MISSING__").fillna(False).any() for c in categorical)
    keys = pd.read_csv(B0 / "B0_row_keys.csv")
    label_frame = pd.read_csv(ROOT / "data/raw/application_train.csv", usecols=["SK_ID_CURR", "TARGET"])
    np.testing.assert_array_equal(keys.SK_ID_CURR, label_frame.SK_ID_CURR)
    y = label_frame.TARGET.to_numpy(dtype=np.int8); del label_frame
    folds = np.load(PARENT / "nested_fold_indices.npz", allow_pickle=False)
    preflight = support.preflight(numeric, categorical)
    write_json(OUT / "preflight_checks.json", preflight)
    spec = {"version": "B0_logistic_l2_cpu_v1", "project_date": "2026-11-14", "training_authorized_by_current_user_request": True,
        "input": "frozen B0_v1 only", "main_evaluation": "V2 outer 5 folds", "inner": "3 diagnostic folds per outer; C fixed, no selection or early stopping",
        "model": {"type": "LogisticRegression", "penalty": "l2", "C": 1.0, "solver": "lbfgs", "tol": 0.0001, "max_iter_schedule": [2000, 6000], "warm_start_only_if_iteration_limit": True, "class_weight": None, "sample_weight": None, "fit_intercept": True, "random_state": 20261114},
        "numeric": {"columns": numeric, "imputer": "training median", "add_indicator": True, "keep_empty_features": True, "scale": "training mean/std after imputation; indicators standardized too"},
        "categorical": {"columns": categorical, "fill_value": "__MISSING__", "encoding": "OneHotEncoder", "min_frequency": 0.001, "handle_unknown": "infrequent_if_exist", "drop": None, "sparse_output": True, "min_frequency_applies_to_missing_token_too": True},
        "fitting_scope": "Every preprocessor receives current training X only, never y; estimator receives current training labels only", "outer_validation": "predict then score only; no early stopping, tuning or feature selection", "primary_summary": "mean and sample SD of five outer ROC-AUCs", "pooled_oof_auc": "secondary descriptive diagnostic, not single-model independent-test estimate",
        "resources": {"parallel_fits": 1, "thread_limit": 2, "dtype": "float64", "matrix": "CSR sparse"},
        "no_operations": ["LightGBM", "C search", "class weighting", "resampling", "calibration", "threshold tuning", "full-population deployment refit", "H2", "H3", "V3"],
        "known_redundancy_retained": "B0 employment anomaly flag and automatically added employment missing indicator coincide; retained to honor both approved requirements",
        "versions": {"sklearn": sklearn.__version__, "scipy": scipy.__version__, "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__, "threadpoolctl": threadpoolctl.__version__},
        "input_sha256": {str(B0 / "freeze_manifest.json"): digest(B0 / "freeze_manifest.json"), str(B0 / "B0_features.csv.gz"): digest(B0 / "B0_features.csv.gz"), str(B0 / "B0_row_keys.csv"): digest(B0 / "B0_row_keys.csv"), str(PARENT / "nested_fold_indices.npz"): digest(PARENT / "nested_fold_indices.npz"), str(ROOT / "data/raw/application_train.csv"): digest(ROOT / "data/raw/application_train.csv")},
        "code_sha256": {name: digest(OUT / name) for name in ["logistic_support.py", "run_logistic.py", "verify_run.py"]},
        "documentation": ["https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html", "https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.OneHotEncoder.html", "https://scikit-learn.org/1.7/modules/generated/sklearn.impute.SimpleImputer.html"]}
    write_json(OUT / "run_spec.json", spec)
    spec_hash = digest(OUT / "run_spec.json")
    records = []; oof = np.full(len(x), np.nan); visits = np.zeros(len(x), dtype=np.int8)
    def log(event):
        event = {"elapsed_seconds": time.perf_counter() - start, **event}
        with (OUT / "progress.jsonl").open("a", encoding="utf-8") as f: f.write(json.dumps(event, ensure_ascii=False) + "\n")
        print(json.dumps(event, ensure_ascii=False), flush=True)
    def fit_one(fit_id, train, valid, outer_valid, role):
        support.validate_feature_fit(train, train, list(x))
        assert not np.intersect1d(train, valid).size
        if role == "inner": assert not np.intersect1d(np.r_[train, valid], outer_valid).size
        stamp = time.perf_counter(); done = threading.Event()
        def heartbeat():
            while not done.wait(30): log({"fit": fit_id, "status": "running", "fit_elapsed_seconds": time.perf_counter()-stamp, **memory_mib()})
        thread = threading.Thread(target=heartbeat, daemon=True); thread.start()
        try:
            log({"fit": fit_id, "status": "start", "train_rows": len(train), "validation_rows": len(valid), **memory_mib()})
            processor = make_preprocessor(numeric, categorical)
            zt = processor.fit_transform(x.iloc[train])  # X only. No y passed.
            assert sparse.isspmatrix_csr(zt) and np.isfinite(zt.data).all()
            learned = state(processor); fitted_hash = state_digest(learned)
            zv = processor.transform(x.iloc[valid])
            assert state_digest(state(processor)) == fitted_hash and np.isfinite(zv.data).all()
            log({"fit": fit_id, "status": "preprocessed", "encoded_features": zt.shape[1], "train_nnz": int(zt.nnz), **memory_mib()})
            authorize_labels(train, "estimator_fit", train, valid if role=="inner" else (), outer_valid)
            model = LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", tol=0.0001, max_iter=2000, class_weight=None, fit_intercept=True, random_state=20261114)
            attempts=[]; converged=False
            for maximum in [2000, 6000]:
                model.set_params(max_iter=maximum, warm_start=bool(attempts))
                t=time.perf_counter()
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit(zt, y[train])
                messages=[{"category": w.category.__name__, "message": str(w.message)} for w in caught]
                bad=any(issubclass(w.category, ConvergenceWarning) for w in caught)
                attempts.append({"max_iter": maximum, "n_iter": model.n_iter_.tolist(), "elapsed_seconds": time.perf_counter()-t, "warnings": messages})
                if not bad: converged=True; break
                log({"fit": fit_id, "status": "numerical_iteration_limit", "attempt": attempts[-1]})
            probability=model.predict_proba(zv)[:,1]
            assert np.isfinite(probability).all() and ((probability>=0)&(probability<=1)).all()
            purpose="predeclared_candidate_selection" if role=="inner" else "outer_scoring"
            authorize_labels(valid,purpose,train,valid if role=="inner" else (),outer_valid,feature_state_frozen=True)
            score=metrics(y[valid],probability)
            audit={"fit_id":fit_id,"role":role,"spec_sha256":spec_hash,"train_rows":len(train),"validation_rows":len(valid),"train_indices_sha256":rows_digest(train),"validation_indices_sha256":rows_digest(valid),"preprocessor_fit_X_only":True,"validation_transformation_did_not_change_state":True,"fit_state":learned,"fit_state_sha256":fitted_hash,"encoded_features":zt.shape[1],"min_frequency_absolute_threshold":0.001*len(train),"optimizer_attempts":attempts,"converged":converged,"metrics":score,"elapsed_seconds":time.perf_counter()-stamp,**memory_mib()}
            write_json(OUT/'fit_audits'/f'{fit_id}.json',audit)
            pipeline=Pipeline([("preprocessor",processor),("model",model)])
            joblib.dump(pipeline,OUT/'models'/f'{fit_id}.joblib',compress=3)
            np.savez_compressed(OUT/'validation_predictions'/f'{fit_id}.npz',row_index=np.asarray(valid,dtype=np.int32),probability=probability)
            records.append({"fit_id":fit_id,"role":role,"train_rows":len(train),"validation_rows":len(valid),"encoded_features":zt.shape[1],"converged":converged,"optimizer_iterations":sum(int(a['n_iter'][0]) for a in attempts),"elapsed_seconds":audit['elapsed_seconds'],**score})
            pd.DataFrame(records).to_csv(OUT/'fit_metrics.csv',index=False)
            log({"fit":fit_id,"status":"complete","converged":converged,"metrics":score,"fit_seconds":audit['elapsed_seconds']})
            return probability
        finally:
            done.set();thread.join(timeout=1);gc.collect()
    with threadpoolctl.threadpool_limits(limits=2):
        log({"status":"run_started","fixed_C":1.0,"real_data_fits_planned":20,**memory_mib()})
        for outer in range(1,6):
            ov=folds[f'outer_{outer}_validation_idx'];ot=folds[f'outer_{outer}_train_idx']
            for inner in range(1,4):
                fit_one(f'outer_{outer}_inner_{inner}',folds[f'outer_{outer}_inner_{inner}_train_idx'],folds[f'outer_{outer}_inner_{inner}_validation_idx'],ov,'inner')
            probability=fit_one(f'outer_{outer}',ot,ov,ov,'outer')
            oof[ov]=probability;visits[ov]+=1
    assert np.all(visits==1) and np.isfinite(oof).all()
    outer_rows=[r for r in records if r['role']=='outer']
    frame=pd.DataFrame(outer_rows)
    summary={"status":"completed" if all(r['converged'] for r in records) else "completed_with_convergence_warning","spec_sha256":spec_hash,"outer_folds":5,"inner_diagnostic_fits":15,"outer_refits":5,"total_real_data_fits":len(records),"fixed_C":1.0,"class_weight":None,"outer_mean_roc_auc":float(frame.roc_auc.mean()),"outer_sample_sd_roc_auc":float(frame.roc_auc.std(ddof=1)),"outer_mean_log_loss":float(frame.log_loss.mean()),"outer_mean_average_precision":float(frame.average_precision.mean()),"outer_mean_brier_score":float(frame.brier_score.mean()),"pooled_outer_oof":metrics(y,oof),"all_20_fits_converged":all(r['converged'] for r in records),"applications_scored_once":len(x),"wall_seconds":time.perf_counter()-start,"memory":memory_mib(),"LightGBM_trained":False,"H2_H3_V3_executed":False,"full_population_deployment_model_trained":False}
    pd.DataFrame({'row_index':keys.row_index,'SK_ID_CURR':keys.SK_ID_CURR,'outer_fold':pd.read_csv(PARENT/'fold_assignments.csv',usecols=['outer_validation_fold']).outer_validation_fold,'probability_target1':oof}).to_csv(OUT/'outer_oof_predictions.csv',index=False)
    frame.to_csv(OUT/'outer_fold_metrics.csv',index=False);write_json(OUT/'results.json',summary)
    log({'status':'training_complete','summary':summary})
    outputs=[p for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in {'output_manifest.json'}]
    write_json(OUT/'output_manifest.json',{'spec_sha256':spec_hash,'artifacts':{str(p.relative_to(OUT)):{'sha256':digest(p),'bytes':p.stat().st_size} for p in outputs},'LightGBM_trained':False})
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
