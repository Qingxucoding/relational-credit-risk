"""Freeze all seven run specifications before the first Full fit."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import sys,json,importlib.util,warnings,gc
from full_contract import ROOT,VARIANTS,digest,dump,read


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def main():
    out=ROOT/'experiments/Full_ablation_v1';out.mkdir(exist_ok=False)
    features=ROOT/'stage3/FeatureFull_v1';freeze=read(features/'freeze_manifest.json');fv=read(features/'verification.json')
    assert freeze['verification_status']==fv['status']=='passed' and len(fv['verified_specifications'])==7
    for name,e in freeze['artifacts'].items():assert digest(features/name)==e['sha256'],name
    for path,h in freeze['shared_code'].items():assert digest(path)==h,path
    reference=read(ROOT/'experiments/B0_plus_bureau_lightgbm_cpu_v1/run_spec.json')
    old=module(ROOT/'experiments/B0_plus_bureau_lightgbm_cpu_v1/lgbm_support.py','original_support')
    import numpy as np
    import pandas as pd
    import joblib
    import threadpoolctl
    sys.path.insert(0,str(ROOT/'stage3/B0_v1'))
    from b0_contract import load_b0
    base=load_b0(ROOT/'stage3/B0_v1');indices=np.load(ROOT/'stage2/nested_fold_indices.npz',allow_pickle=False)['outer_1_validation_idx'][:1000]
    sample=base.iloc[indices].copy();del base;gc.collect()
    bundle=joblib.load(ROOT/'experiments/B0_lightgbm_cpu_v1/models/outer_1.joblib')
    original=old.align_categories(sample,bundle['vocabulary'],bundle['feature_order'])
    with threadpoolctl.threadpool_limits(limits=2):original_p=bundle['model'].predict_proba(original,num_iteration=bundle['prediction_rounds'])[:,1]
    plan={'created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'project_date':'2026-11-16',
        'scope':'Full plus six conditional leave-one-source-out ablations; no feature changes',
        'all_seven_feature_specs_lineages_and_tests_frozen_before_training':True,'all_seven_training_specs_registered_before_first_fit':True,
        'primary_conditional_effect':'mean outer AUC(Full) - mean outer AUC(Full-minus-source); positive means removing the source hurts',
        'paired_outer_fold_effects_required':True,'outer_folds':5,'inner_folds':3,'early_stopping_patience':100,
        'round_selection':'median of three inner best_iteration values separately for each variant/outer fold',
        'planned_real_data_fits':140,'parallel_fits':1,'CPU_thread_limit':2,'all_applications_retained':307511,
        'feature_selection_or_parameter_search':False,'H2_H3_V3_executed':False,'runs':{}}
    stage2=ROOT/'stage2';parent=read(stage2/'freeze_manifest.json')
    names=['protocol_guards.py','nested_fold_indices.npz','source_row_permissions.npz','feature_time_rules.json','source_lineage.json','impact_summary.json']
    for name in names:assert digest(stage2/name)==parent['artifacts'][name]['sha256'],name
    plan['shared_protocol_sha256']={str(stage2/name):digest(stage2/name) for name in names}
    plan['shared_protocol_sha256'][str(stage2/'freeze_manifest.json')]=digest(stage2/'freeze_manifest.json')
    equivalence=[]
    for variant in VARIANTS:
        folder=ROOT/f'experiments/{variant}_lightgbm_cpu_v1';spec=read(folder/'run_spec.json');projection=read(features/'specifications'/f'{variant}.json')
        assert not list((folder/'fit_audits').glob('*.json')) and not (folder/'results.json').exists()
        assert spec['inner_parameters']==reference['inner_parameters'] and spec['early_stopping']==reference['early_stopping']
        assert spec['active_history_sources']==projection['active_history_sources'] and spec['feature_specification']==variant
        for name,h in spec['code_sha256'].items():assert digest(folder/name)==h,name
        for path,h in spec['input_sha256'].items():assert digest(path)==h,path
        new=module(folder/'lgbm_support.py',variant+'_support')
        assert new.parameters(2000)==old.parameters(2000)
        transformed=new.align_categories(sample,bundle['vocabulary'],bundle['feature_order'])
        pd.testing.assert_frame_equal(original,transformed,check_exact=True)
        with threadpoolctl.threadpool_limits(limits=2):p=bundle['model'].predict_proba(transformed,num_iteration=bundle['prediction_rounds'])[:,1]
        np.testing.assert_allclose(p,original_p,rtol=0,atol=0)
        toy=pd.DataFrame({'app__number':pd.Series([1.,np.nan,3.]),'app__category':pd.Series(['A',pd.NA,'UNSEEN'],dtype=pd.StringDtype(storage='python'))})
        before=toy.copy(deep=True)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore');a=old.align_categories(toy,{'app__category':['A','B']},list(toy));b=new.align_categories(toy,{'app__category':['A','B']},list(toy))
        pd.testing.assert_frame_equal(a,b,check_exact=True);b.loc[0,'app__number']=999;pd.testing.assert_frame_equal(toy,before,check_exact=True)
        equivalence.append({'specification':variant,'values_dtypes_categories_exactly_match_original':True,'saved_B0_prediction_rows_identical':1000,'copy_on_write_does_not_mutate_input':True,'learning_parameters_identical':True})
        plan['runs'][folder.name]={'specification':variant,'run_spec_sha256':digest(folder/'run_spec.json'),
            'feature_freeze_path':str((features/'freeze_manifest.json').relative_to(ROOT)),'feature_freeze_sha256':digest(features/'freeze_manifest.json'),
            'projection_sha256':digest(features/'specifications'/f'{variant}.json'),'features':len(projection['feature_order'])}
        del transformed,p;gc.collect()
    dump(out/'preprocessing_equivalence.json',{'status':'passed','new_models_trained':False,'checks':equivalence})
    plan['shared_protocol_sha256'][str(out/'preprocessing_equivalence.json')]=digest(out/'preprocessing_equivalence.json')
    dump(out/'batch_pre_registration.json',plan)
    assert read(out/'batch_pre_registration.json')==plan
    print(json.dumps({'status':'registered_before_fitting','variants':VARIANTS,'real_data_fits':140,'memory_equivalence':'passed','sha256':digest(out/'batch_pre_registration.json')},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
