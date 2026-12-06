"""Read-only compact progress for the two new native learners."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]


def safe(path):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (FileNotFoundError,json.JSONDecodeError):return None


def main():
    total=0;verified=0;rows=[]
    for kind in ['catboost','xgboost']:
        folder=ROOT/f'experiments/CoreAllRecent_{kind}_cpu_v1';audits=[a for p in (folder/'fit_audits').glob('*.json') if (a:=safe(p))]
        total+=len(audits);v=safe(folder/'verification.json');result=safe(folder/'results.json')
        if v:verified+=v['verified_real_data_fits']
        row={'learner':kind,'committed_fits':len(audits),'outer_folds':sum(a['role']=='outer' for a in audits),'verified':bool(v)}
        if result:row['mean_outer_auc']=result['outer_mean_roc_auc']
        p=folder/'progress.jsonl'
        if p.exists() and not result:
            try:
                last=json.loads(p.read_text(encoding='utf-8').splitlines()[-1]);row['current']={k:last[k] for k in ['fit','status','stage','iteration','run_elapsed_seconds'] if k in last}
            except (IndexError,json.JSONDecodeError):pass
        rows.append(row)
    print(json.dumps({'new_committed_fits':total,'new_planned_fits':40,'new_verified_fits':verified,'reused_LightGBM_fits':20,'learners':rows},ensure_ascii=False))


if __name__=='__main__':main()
