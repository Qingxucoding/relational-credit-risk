"""Bind both frozen feature designs and run specifications before the first fit."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json

ROOT=Path(__file__).resolve().parents[2]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    out=ROOT/'experiments/H1_batch2_v1'
    out.mkdir(exist_ok=False)
    plan={'created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
          'scope':'Two independent H1 sources, each added to original frozen B0_v1',
          'frozen_before_any_new_source_fit':True,
          'primary_reference':'B0_lightgbm_cpu_v1',
          'protocol_reference':'B0_plus_bureau_lightgbm_cpu_v1',
          'outer_folds':5,'inner_folds':3,'early_stopping_patience':100,
          'round_selection':'median of three inner best_iteration values',
          'primary_metric':'mean and sample SD of five outer ROC-AUCs',
          'comparisons':'paired outer-fold changes vs original B0; descriptive, not a significance test',
          'no_adaptation_after_outer_scores':True,
          'all_applications_retained':307511,
          'H2_H3_V3_executed':False,
          'runs':{}}
    reference=json.loads((ROOT/'experiments/B0_plus_bureau_lightgbm_cpu_v1/run_spec.json').read_text(encoding='utf-8'))
    for source in ['previous_application','installments_payments']:
        features=ROOT/f'stage3/B0_plus_{source}_v1'
        run=ROOT/f'experiments/B0_plus_{source}_lightgbm_cpu_v1'
        assert not list((run/'fit_audits').glob('*.json'))
        assert not (run/'results.json').exists()
        freeze=json.loads((features/'freeze_manifest.json').read_text(encoding='utf-8'))
        assert freeze['verification_status']=='passed'
        spec=json.loads((run/'run_spec.json').read_text(encoding='utf-8'))
        assert spec['inner_parameters']==reference['inner_parameters']
        assert spec['early_stopping']==reference['early_stopping']
        assert spec['active_history_sources']==[source]
        for file,h in spec['code_sha256'].items():assert digest(run/file)==h
        for path,h in spec['input_sha256'].items():assert digest(path)==h
        for path,h in freeze['shared_code'].items():assert digest(path)==h
        plan['runs'][run.name]={'source':source,'run_spec_sha256':digest(run/'run_spec.json'),
            'feature_freeze_path':str((features/'freeze_manifest.json').relative_to(ROOT)),
            'feature_freeze_sha256':digest(features/'freeze_manifest.json'),
            'source_feature_count':len(json.loads((features/'feature_schema.json').read_text(encoding='utf-8'))['source_feature_order'])}
    path=out/'batch_pre_registration.json'
    path.write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    assert json.loads(path.read_text(encoding='utf-8'))==plan
    print(json.dumps({'registered_before_fitting':True,'sha256':digest(path)},ensure_ascii=False))


if __name__=='__main__':main()
