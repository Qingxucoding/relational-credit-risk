"""Freeze all three successful feature/test/config bundles before any real fit."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import sys,json
from source_contract import ROOT,SOURCES,digest,dump


def main():
    out=ROOT/'experiments/H1_batch3_v1';out.mkdir(exist_ok=False)
    reference=json.loads((ROOT/'experiments/B0_plus_bureau_lightgbm_cpu_v1/run_spec.json').read_text(encoding='utf-8'))
    plan={'created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'project_date':'2026-11-16',
        'scope':'Three independent monthly H1 sources; original frozen B0_v1 in each',
        'frozen_before_any_new_source_fit':True,'primary_reference':'B0_lightgbm_cpu_v1',
        'protocol_reference':'B0_plus_bureau_lightgbm_cpu_v1','outer_folds':5,'inner_folds':3,
        'early_stopping_patience':100,'round_selection':'median of three inner best_iteration values',
        'all_applications_retained':307511,'no_adaptation_after_outer_scores':True,'H2_H3_V3_executed':False,'runs':{}}
    stage2=ROOT/'stage2';parent=json.loads((stage2/'freeze_manifest.json').read_text(encoding='utf-8'))
    names=['protocol_guards.py','nested_fold_indices.npz','source_row_permissions.npz','feature_time_rules.json','source_lineage.json','impact_summary.json']
    for name in names:assert digest(stage2/name)==parent['artifacts'][name]['sha256'],name
    plan['shared_protocol_sha256']={str(stage2/name):digest(stage2/name) for name in names}
    plan['shared_protocol_sha256'][str(stage2/'freeze_manifest.json')]=digest(stage2/'freeze_manifest.json')
    for source in SOURCES:
        folder=ROOT/f'experiments/B0_plus_{source}_lightgbm_cpu_v1';features=ROOT/f'stage3/B0_plus_{source}_v1'
        assert not list((folder/'fit_audits').glob('*.json')) and not (folder/'results.json').exists()
        spec=json.loads((folder/'run_spec.json').read_text(encoding='utf-8'));freeze=json.loads((features/'freeze_manifest.json').read_text(encoding='utf-8'))
        verification=json.loads((features/'verification.json').read_text(encoding='utf-8'))
        assert freeze['verification_status']==verification['status']=='passed'
        assert len(verification['failure_tests'])>=14 and all(x['rejected'] for x in verification['failure_tests'])
        assert spec['inner_parameters']==reference['inner_parameters'] and spec['early_stopping']==reference['early_stopping']
        assert spec['active_history_sources']==[source]
        for file,h in spec['code_sha256'].items():assert digest(folder/file)==h
        for path,h in spec['input_sha256'].items():assert digest(path)==h
        for path,h in freeze['shared_code'].items():assert digest(path)==h
        for name,e in freeze['artifacts'].items():assert digest(features/name)==e['sha256']
        plan['runs'][folder.name]={'source':source,'run_spec_sha256':digest(folder/'run_spec.json'),
            'feature_freeze_path':str((features/'freeze_manifest.json').relative_to(ROOT)),
            'feature_freeze_sha256':digest(features/'freeze_manifest.json'),
            'source_feature_count':verification['source_features'],'feature_failure_tests':len(verification['failure_tests'])}
    dump(out/'batch_pre_registration.json',plan)
    assert json.loads((out/'batch_pre_registration.json').read_text(encoding='utf-8'))==plan
    print(json.dumps({'registered_before_fitting':True,'sources':SOURCES,'sha256':digest(out/'batch_pre_registration.json')}))


if __name__=='__main__':main()
