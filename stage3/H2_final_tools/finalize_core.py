"""Resume Core assembly from already written, not yet frozen block caches."""
from pathlib import Path
import sys,json,gc,csv
import core_contract as c
from core_contract import ROOT,SOURCES,WINDOWS,DATE_COLUMN,VARIANTS,digest,dump,read
import numpy as np
import pandas as pd
import build_core as builder


def main():
    out=ROOT/'stage3/FeatureCore_v1'
    if (out/'freeze_manifest.json').exists():raise RuntimeError('Core is already frozen; refusing to overwrite')
    keys=pd.read_csv(ROOT/'stage3/B0_v1/B0_row_keys.csv');expected_keys=keys[['row_index','SK_ID_CURR']]
    entries=[];inventory={};block_names=[];block_meta={};lineage_by_source={}
    stage2=ROOT/'stage2';parent=read(stage2/'freeze_manifest.json')
    for name in ['nested_fold_indices.npz','source_row_permissions.npz','feature_time_rules.json','source_lineage.json','impact_summary.json','protocol_guards.py']:
        assert digest(stage2/name)==parent['artifacts'][name]['sha256'],name
    for block in ['B0']+[c.block_name(s) for s in SOURCES]:
        folder,source,_=c.block_info(block);verification,names,types,lineage=c.verify_parent(block);inventory[block]=verification
        parent_keys='B0_row_keys.csv' if source=='B0' else 'row_keys.csv';actual=pd.read_csv(folder/parent_keys)
        c.check_keys(actual,expected_keys)
        original,_meta,_lineage=c.load_parent(block,expected_keys)
        cache=out/'blocks'/f'{block}.pkl';cached=pd.read_pickle(cache)
        pd.testing.assert_frame_equal(cached,original,check_exact=True);del original;gc.collect()
        builder.add_entries(entries,block,cached,'B0' if source=='B0' else source,parent_lineage=lineage)
        if block!='B0':lineage_by_source[source]=lineage
        block_names.append(block);block_meta[block]={'rows':len(cached),'features':len(cached.columns),'recent_window':False}
        del cached;gc.collect()
    for source in SOURCES:
        lineage=lineage_by_source[source]
        for days in WINDOWS[source]:
            block=c.block_name(source,days);path=out/'blocks'/f'{block}.pkl'
            if not path.is_file():raise FileNotFoundError(path)
            frame=pd.read_pickle(path);prefix=c.WINDOW_PREFIX[source]+str(days)+'D__'
            if len(frame)!=307511 or not all(k.startswith(prefix) for k in frame):raise c.ProtocolViolation('Partial/incorrect recent block cache')
            builder.add_entries(entries,block,frame,source,days,lineage)
            covered=int(frame[prefix+'RECORD_COUNT'].gt(0).sum());selected=int(frame[prefix+'RECORD_COUNT'].sum())
            block_meta[block]={'rows':len(frame),'features':len(frame.columns),'recent_window':True,
                'covered_applications':covered,'selected_source_records':selected}
            block_names.append(block);del frame;gc.collect()
    if len({e['feature'] for e in entries})!=1517:raise c.ProtocolViolation('Unexpected Core union feature count')
    c.check_predictor_schema([e['feature'] for e in entries])
    registry={'features':entries,'block_order':block_names,'block_features':{b:sum(e['block']==b for e in entries) for b in block_names},
        'rows':307511,'no_cross_source_business_features':True,'all_history_and_recent_values_from_frozen_aggregators':True}
    dump(out/'feature_registry.json',registry);dump(out/'source_inventory.json',inventory)
    dump(out/'feature_lineage.json',{'features':entries,'source_inventory':inventory,
        'recent_windows':{s:{'reference_column':DATE_COLUMN[s],'days':WINDOWS[s]} for s in SOURCES},
        'no_cross_source_business_derivation':True,'no_TARGET_or_coverage_labels':True})
    summaries=[]
    for variant in VARIANTS:
        spec=c.build_spec(entries,variant);dump(out/'specifications'/f'{variant}.json',spec)
        summaries.append({'specification':variant,'feature_count':spec['feature_count'],
            'categorical_columns':len(spec['categorical_columns']),'included_blocks':','.join(spec['included_blocks'])})
    pd.DataFrame(summaries).to_csv(out/'specification_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame([{'block':b,**m} for b,m in block_meta.items()]).to_csv(out/'block_summary.csv',index=False,encoding='utf-8-sig')
    profile=[]
    for block in block_names:
        frame=pd.read_pickle(out/'blocks'/f'{block}.pkl')
        for name in frame:
            s=frame[name];profile.append({'block':block,'feature':name,
                'dtype':'string' if pd.api.types.is_string_dtype(s.dtype) else str(s.dtype),
                'missing_count':int(s.isna().sum()),'cardinality_nonmissing':int(s.nunique(dropna=True)),
                'has_record_marker':'HAS_RECORD' in name or 'HAS_MONTH0_RECORD' in name})
        del frame;gc.collect()
    pd.DataFrame(profile).to_csv(out/'feature_summary.csv',index=False,encoding='utf-8-sig')
    keys.to_csv(out/'row_keys.csv',index=False)
    dump(out/'build_summary.json',{'rows':307511,'union_features':1517,'core_all_features':470,
        'recent_window_features':1047,'specifications':summaries,'block_details':block_meta,
        'window_records_are_overlapping_not_disjoint':True,'TARGET_read':False,'evaluation_coverage_read':False,
        'training_performed':False,'feature_selection_performed':False})
    relevant=[stage2/'freeze_manifest.json',stage2/'nested_fold_indices.npz',stage2/'source_row_permissions.npz',
        stage2/'feature_time_rules.json',stage2/'source_lineage.json',ROOT/'experiments/B0_lightgbm_cpu_v1/run_spec.json',
        ROOT/'experiments/B0_plus_bureau_lightgbm_cpu_v1/run_spec.json']
    for block in ['B0']+[c.block_name(s) for s in SOURCES]:relevant.append(Path(inventory[block]['folder'])/'freeze_manifest.json')
    artifacts=[p for p in out.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in {'candidate_manifest.json','freeze_manifest.json','verification.json','verification_code.py'}]
    dump(out/'candidate_manifest.json',{'version':'FeatureCore_v1','parent_inputs_sha256':{str(p):digest(p) for p in relevant},
        'artifacts':{str(p.relative_to(out)).replace('\\','/'):{'sha256':digest(p),'bytes':p.stat().st_size} for p in artifacts},
        'shared_code':{str(p):digest(p) for p in [Path(builder.__file__).resolve(),Path(c.__file__).resolve(),Path(__file__).resolve()]},
        'training_performed':False,'freeze_requires_verification':True})
    print(json.dumps({'status':'candidate_built','summary':read(out/'build_summary.json')},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
