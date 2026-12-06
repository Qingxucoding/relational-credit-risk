"""Assemble original frozen blocks and seven dependency-defined projections."""
from pathlib import Path
import sys,json,gc,csv
import full_contract as c
from full_contract import ROOT,BLOCKS,SOURCES,VARIANTS,WIDTH,digest,dump,read
import numpy as np
import pandas as pd


def main():
    out=ROOT/'stage3/FeatureFull_v1'
    if out.exists():raise RuntimeError('Existing FeatureFull output; inspect before retry')
    out.mkdir();(out/'blocks').mkdir();(out/'specifications').mkdir()
    keys=pd.read_csv(ROOT/'stage3/B0_v1/B0_row_keys.csv');parts=[];entries=[];inventory={}
    dump(out/'protocol.json',{'version':'FeatureFull_v1','project_date':'2026-11-16','rows':307511,'B0':'unchanged B0_v1',
        'history_sources':SOURCES,'no_new_features':True,'raw_predictive_tables_read':False,'TARGET_read':False,
        'evaluation_coverage_read':False,'fit_or_feature_selection':False,'variants':VARIANTS,
        'projection_rule':'remove all features whose business dependencies include the removed source; never retain its flags',
        'bridge_policy':'minus bureau retains bureau_balance; existing ID-only bridge remains provenance',
        'storage':'FeatureFull.pkl plus exact typed block pickle caches; seven immutable column projections, no seven copied tables',
        'H2_H3_V3_executed':False})
    for block in BLOCKS:
        info=c.parent_info(block);inventory[block]=c.verify_parent(info)
        c.check_keys(pd.read_csv(info['folder']/info['keys']),keys)
        x=c.read_original(info)
        if len(x.columns)!=WIDTH[block] or [e['feature'] for e in info['entries']]!=list(x):raise c.ProtocolViolation('Source feature/lineage mismatch')
        for e in info['entries']:
            entry=dict(e);entry['block']=block;entry['output_dtype']=info['types'][e['feature']]
            entry['history_source_dependencies']=e['history_source_dependencies']
            entry['join_dependencies']=e.get('join_dependencies',e.get('join_only_dependencies',[]))
            entry['frozen_parent_manifest_sha256']=inventory[block]['freeze_sha256'];entries.append(entry)
        x.to_pickle(out/'blocks'/f'{block}.pkl');parts.append(x)
        print(json.dumps({'source_block_verified_and_cached':block,'features':len(x.columns)},ensure_ascii=False),flush=True)
    c.check_registry(entries);full=pd.concat(parts,axis=1);del parts,x;gc.collect()
    assert full.shape==(307511,668)
    full.to_pickle(out/'FeatureFull.pkl');keys.to_csv(out/'row_keys.csv',index=False)
    registry={'features':entries,'feature_order':list(full),'dtypes':{e['feature']:e['output_dtype'] for e in entries},
        'rows':len(full),'source_columns':{b:[e['feature'] for e in entries if e['block']==b] for b in BLOCKS},
        'no_cross_source_business_features':True,'all_values_reused_without_transformation':True}
    dump(out/'feature_registry.json',registry);dump(out/'source_inventory.json',inventory)
    dump(out/'feature_lineage.json',{'features':entries,'source_inventory':inventory,'no_new_or_cross_source_derivation':True})
    summary=[]
    for name in VARIANTS:
        spec=c.specification(entries,name);dump(out/'specifications'/f'{name}.json',spec)
        summary.append({'specification':name,'features':len(spec['feature_order']),'categorical_columns':len(spec['categorical_columns']),
            'removed_features':spec['removed_feature_count'],'active_sources':','.join(spec['active_history_sources'])})
    pd.DataFrame(summary).to_csv(out/'specification_summary.csv',index=False,encoding='utf-8-sig')
    fields=['feature','block','output_dtype','history_source_dependencies','join_dependencies','transformation']
    with (out/'feature_catalog.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=fields);w.writeheader()
        for e in entries:w.writerow({k:json.dumps(e.get(k),ensure_ascii=False) if isinstance(e.get(k),list) else e.get(k) for k in fields})
    dump(out/'build_summary.json',{'rows':307511,'features':668,'categorical_columns':sum(e['output_dtype']=='string' for e in entries),
        'block_features':WIDTH,'specifications':summary,'training_performed':False,'raw_predictive_values_recomputed':False})
    artifacts=[p for p in out.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    dump(out/'candidate_manifest.json',{'version':'FeatureFull_v1','parent_freeze_sha256':{str(c.parent_info(b)['folder']/'freeze_manifest.json'):inventory[b]['freeze_sha256'] for b in BLOCKS},
        'artifacts':{str(p.relative_to(out)).replace('\\','/'):{'sha256':digest(p),'bytes':p.stat().st_size} for p in artifacts},
        'shared_code':{str(p):digest(p) for p in [Path(__file__).resolve(),Path(c.__file__).resolve()]},'freeze_requires_verification':True,'training_performed':False})
    print(json.dumps({'status':'candidate_built','specifications':summary},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
