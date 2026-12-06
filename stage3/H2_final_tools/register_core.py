"""Bind three frozen Core specifications, run configs and common protocol before fitting."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json
from core_contract import ROOT,VARIANTS,digest,dump,read


def main():
    out=ROOT/'experiments/H2_core_v1'
    if out.exists():
        for variant in VARIANTS:
            folder=ROOT/f'experiments/{variant}_lightgbm_cpu_v1'
            if (folder/'results.json').exists() or (folder/'fit_audits').exists() and list((folder/'fit_audits').glob('*.json')):
                raise RuntimeError('Refuse to refresh registration after model fitting began: '+variant)
    else:out.mkdir()
    features=ROOT/'stage3/FeatureCore_v1';freeze=read(features/'freeze_manifest.json');verification=read(features/'verification.json')
    assert freeze['verification_status']==verification['status']=='passed'
    reference=read(ROOT/'experiments/B0_plus_bureau_lightgbm_cpu_v1/run_spec.json')
    stage2=ROOT/'stage2';parent=read(stage2/'freeze_manifest.json')
    common=[stage2/'freeze_manifest.json',stage2/'nested_fold_indices.npz',stage2/'source_row_permissions.npz',
        stage2/'feature_time_rules.json',stage2/'source_lineage.json',stage2/'impact_summary.json',stage2/'protocol_guards.py',
        features/'freeze_manifest.json',features/'verification.json',ROOT/'experiments/B0_lightgbm_cpu_v1/run_spec.json',
        ROOT/'experiments/B0_lightgbm_cpu_v1/results.json',ROOT/'experiments/B0_plus_bureau_lightgbm_cpu_v1/run_spec.json']
    for name in ['nested_fold_indices.npz','source_row_permissions.npz','feature_time_rules.json','source_lineage.json','impact_summary.json','protocol_guards.py']:
        assert digest(stage2/name)==parent['artifacts'][name]['sha256'],name
    plan={'created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'project_date':'2026-11-16',
        'scope':'H2 recency test on frozen Core_v1; three separately trained specifications',
        'definitions_frozen_before_any_outer_score':True,'all_applications_retained':307511,
        'window_semantics':'overlapping inclusive rolling lookbacks; date column is source-specific and registered',
        'window_reference_columns':{'bureau':'DAYS_CREDIT','previous_application':'DAYS_DECISION','installments_payments':'DAYS_INSTALMENT'},
        'installment_actual_event_dates_do_not_define_window':True,'same_nested_folds':True,'outer_folds':5,'inner_folds':3,
        'early_stopping_patience':100,'round_selection':'median of three within-specification inner best_iteration values',
        'parameters_identical_to_B0_and_prior_H1':True,'no_parameter_search_or_feature_selection':True,
        'planned_real_data_fits':60,'parallel_fits':1,'H3_V3_executed':False,'final_specification_selected_after_results':False,'runs':{}}
    common_hashes={str(p):digest(p) for p in common}
    for block in read(features/'feature_registry.json')['block_order']:
        path=features/'blocks'/f'{block}.pkl';common_hashes[str(path)]=digest(path)
    for variant in VARIANTS:
        folder=ROOT/f'experiments/{variant}_lightgbm_cpu_v1';spec=read(folder/'run_spec.json')
        projection=read(features/'specifications'/f'{variant}.json')
        assert not list((folder/'fit_audits').glob('*.json')) and not (folder/'results.json').exists()
        assert spec['inner_parameters']==reference['inner_parameters'] and spec['early_stopping']==reference['early_stopping']
        assert spec['active_history_sources']==projection['active_history_sources']==['bureau','previous_application','installments_payments']
        assert spec['feature_specification']==variant and spec['feature_count']==projection['feature_count']
        assert spec['input_sha256'][str(features/'specifications'/f'{variant}.json')]==digest(features/'specifications'/f'{variant}.json')
        for filename,h in spec['code_sha256'].items():assert digest(folder/filename)==h,filename
        for path,h in spec['input_sha256'].items():assert digest(path)==h,path
        plan['runs'][folder.name]={'specification':variant,'run_spec_sha256':digest(folder/'run_spec.json'),
            'feature_freeze_path':str((features/'freeze_manifest.json').relative_to(ROOT)),
            'feature_freeze_sha256':digest(features/'freeze_manifest.json'),
            'projection_sha256':digest(features/'specifications'/f'{variant}.json'),'feature_count':projection['feature_count'],
            'categorical_columns':len(projection['categorical_columns'])}
    plan['shared_protocol_sha256']=common_hashes
    dump(out/'batch_pre_registration.json',plan)
    assert read(out/'batch_pre_registration.json')==plan
    print(json.dumps({'status':'registered_before_training','variants':VARIANTS,'fits':60,
        'feature_counts':{v:read(features/'specifications'/f'{v}.json')['feature_count'] for v in VARIANTS},
        'batch_sha256':digest(out/'batch_pre_registration.json')},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    import sys;sys.stdout.reconfigure(encoding='utf-8');main()
