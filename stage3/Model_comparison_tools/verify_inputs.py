"""Independently compare exact feature caches and replay the existing LightGBM OOF."""
from pathlib import Path
import sys,gc,time
from support import ROOT,FINAL,BATCH,LIGHTGBM,FeatureStore,read,dump,digest,verify_files,row_digest,metrics
import numpy as np
import pandas as pd
import joblib,threadpoolctl
import lightgbm as lgb


def main():
    store=FeatureStore();source=ROOT/'stage3/FeatureCore_v1';original=read(source/'specifications/CoreAll_plus_Recent.json')
    assert store.names==original['feature_order'] and store.cats==original['categorical_columns'] and store.types==original['dtypes']
    checks=[]
    for block in original['included_blocks']:
        frame=pd.read_pickle(source/'blocks'/f'{block}.pkl')
        for col in frame:
            if col in store.position:
                dtype,j=store.position[col];np.testing.assert_array_equal(store.groups[dtype][:,j],frame[col].to_numpy(copy=False),strict=True)
            else:pd.testing.assert_series_equal(store.raw_categories[col],frame[col],check_exact=True)
        checks.append({'block':block,'every_original_value_dtype_and_missing_marker_equal':True});del frame;gc.collect()
    keys=pd.read_csv(source/'row_keys.csv');pd.testing.assert_frame_equal(keys,store.keys,check_exact=True)
    dump(BATCH/'feature_reverification.json',{'status':'passed','columns':1517,'rows':307511,'no_selection':True,'blocks':checks,
        'all_numeric_values_exact_and_original_dtypes':True,'all_raw_categories_exact':True,'application_keys_and_order_exact':True})
    manifest=read(LIGHTGBM/'output_manifest.json');verify_files(manifest,LIGHTGBM)
    spec=read(LIGHTGBM/'run_spec.json');assert read(LIGHTGBM/'verification.json')['status']=='passed'
    for path,h in spec['input_sha256'].items():assert digest(path)==h,path
    for name,h in spec['code_sha256'].items():assert digest(LIGHTGBM/name)==h,name
    folds=np.load(ROOT/'stage2/nested_fold_indices.npz',allow_pickle=False)
    oof=pd.read_csv(LIGHTGBM/'outer_oof_predictions.csv',float_precision='round_trip')
    np.testing.assert_array_equal(oof.SK_ID_CURR,store.keys.SK_ID_CURR)
    mapping_checks=[]
    for outer in range(1,6):
        for inner in [1,2,3,None]:
            name=f'outer_{outer}_inner_{inner}' if inner else f'outer_{outer}'
            train=folds[name+'_train_idx'];valid=folds[name+'_validation_idx'];audit=read(LIGHTGBM/'fit_audits'/f'{name}.json')
            assert audit['train_index_sha256']==row_digest(train) and audit['validation_index_sha256']==row_digest(valid)
            expected=store.fit_vocabulary(train,train);assert expected==audit['vocabulary']
            mapping_checks.append({'fit':name,'train_only_category_vocabulary_reverified':True})
    assembled=np.full(307511,np.nan);visits=np.zeros(307511,dtype=np.uint8);replays=[]
    with threadpoolctl.threadpool_limits(limits=2):
        for outer in range(1,6):
            name=f'outer_{outer}';valid=folds[name+'_validation_idx'];bundle=joblib.load(LIGHTGBM/'models'/f'{name}.joblib')
            assert bundle['feature_order']==store.names and bundle['categorical_columns']==store.cats
            frame=store.frame(valid,bundle['vocabulary'],'lightgbm');start=time.perf_counter()
            p=bundle['model'].predict_proba(frame,num_iteration=bundle['prediction_rounds'])[:,1]
            native=lgb.Booster(model_str=(LIGHTGBM/'models'/f'{name}.txt').read_text(encoding='utf-8'))
            q=native.predict(frame,num_iteration=bundle['prediction_rounds'],num_threads=2)
            np.testing.assert_allclose(q,p,rtol=1e-12,atol=1e-12)
            saved=np.load(LIGHTGBM/'validation_predictions'/f'{name}.npz',allow_pickle=False)
            np.testing.assert_array_equal(saved['row_index'],valid);np.testing.assert_allclose(p,saved['probability'],rtol=0,atol=1e-15)
            assembled[valid]=p;visits[valid]+=1
            replays.append({'outer_fold':outer,'rows':len(valid),'native_and_joblib_and_saved_predictions_equal':True,'replay_seconds':time.perf_counter()-start})
            print({'LightGBM_outer_replay_verified':outer},flush=True)
            del bundle,frame,native,p,q;gc.collect()
    assert (visits==1).all();np.testing.assert_allclose(oof.probability_target1,assembled,rtol=0,atol=1e-15)
    dump(BATCH/'lightgbm_reuse_verification.json',{'status':'passed','source_experiment':str(LIGHTGBM),'new_training_fits':0,
        'existing_verified_training_fits':20,'existing_all_artifact_hashes_match':True,'all_20_train_side_vocabularies_rechecked':mapping_checks,
        'five_outer_predictions_replayed':replays,'OOF_application_order_and_probabilities_match':True,
        'references_sha256':{str(LIGHTGBM/name):digest(LIGHTGBM/name) for name in ['run_spec.json','results.json','verification.json','outer_oof_predictions.csv','fit_metrics.csv','outer_fold_metrics.csv','output_manifest.json']}})
    print({'status':'feature_and_LightGBM_reuse_verified','new_real_data_fits':0},flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
