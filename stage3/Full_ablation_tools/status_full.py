"""Compact read-only progress for the long, checkpointed seven-run batch."""
from pathlib import Path
import json
from full_contract import ROOT,VARIANTS


def safe(path):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (FileNotFoundError,json.JSONDecodeError):return None


def main():
    rows=[];committed=0;verified=0
    for name in VARIANTS:
        folder=ROOT/f'experiments/{name}_lightgbm_cpu_v1'
        audits=[a for p in (folder/'fit_audits').glob('*.json') if (a:=safe(p))]
        result=safe(folder/'results.json');verification=safe(folder/'verification.json')
        committed+=len(audits)
        if verification and verification['status']=='passed':verified+=verification['verified_real_data_fits']
        item={'specification':name,'committed_fits':len(audits),'outer_folds_scored':sum(a['role']=='outer' for a in audits),
            'training_complete':bool(result and result['status']=='completed'),'verified':bool(verification and verification['status']=='passed')}
        if result:item['mean_outer_auc']=result['outer_mean_roc_auc']
        progress=folder/'progress.jsonl'
        if progress.exists() and not item['training_complete']:
            try:
                last=json.loads(progress.read_text(encoding='utf-8').splitlines()[-1]);item['last_event']={k:last[k] for k in ['fit','status','iteration','elapsed_seconds'] if k in last}
            except (IndexError,json.JSONDecodeError):pass
        rows.append(item)
    print(json.dumps({'committed_fits':committed,'planned_fits':140,'independently_verified_fits':verified,'runs':rows},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
