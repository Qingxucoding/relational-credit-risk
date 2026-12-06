"""Build Core_v1 full-history and predeclared recent-window blocks."""
from pathlib import Path
import sys,json,csv,gc
import core_contract as c
from core_contract import ROOT,SOURCES,WINDOWS,DATE_COLUMN,PREFIX,WINDOW_PREFIX,VARIANTS,digest,dump,read
import numpy as np
import pandas as pd

sys.path.insert(0,str(ROOT/'stage3/H1_batch2_tools'))
from source_contract import load_source as load_h1_source,aggregate as aggregate_h1
sys.path.insert(0,str(ROOT/'stage3/B0_plus_bureau_v1'))
from bureau_contract import SOURCE_COLUMNS as BUREAU_COLUMNS,aggregate_bureau

RAW=ROOT/'data/raw'


def rename_window(frame,source,days):
    old=PREFIX[source];new=WINDOW_PREFIX[source]+str(days)+'D__'
    return frame.rename(columns={name:new+name[len(old):] for name in frame.columns})


def add_entries(entries,block,frame,source,days=None,parent_lineage=None):
    by_name={item['feature']:item for item in parent_lineage}
    for feature in frame.columns:
        if days is None:
            item=dict(by_name[feature])
        else:
            prefix=WINDOW_PREFIX[source]+str(days)+'D__'
            suffix=feature[len(prefix):]
            original=PREFIX[source]+suffix
            item=dict(by_name[original])
            item.update({'feature':feature,'window_days':days,'window_reference_column':DATE_COLUMN[source],
                'window_predicate':f'finite, !=365243, -{days} <= {DATE_COLUMN[source]} <= 0',
                'window_endpoints_inclusive':True,'windows_overlap':True,
                'time_window_transformation':'Filter eligible source records by the registered relative-date column, then apply the frozen source aggregation unchanged.'})
            item['transformation']=f"{item['transformation']}; recent-window row filter: -{days} <= {DATE_COLUMN[source]} <= 0 inclusive"
            item['history_source_dependencies']=[source]
        out_dtype='string' if pd.api.types.is_string_dtype(frame[feature].dtype) else str(frame[feature].dtype)
        item.update({'feature':feature,'block':block,'output_dtype':out_dtype,'learned_state':None,
            'uses_TARGET':False,'uses_evaluation_coverage':False,'uses_coverage_labels':False})
        entries.append(item)


def add_entries(entries,block,frame,source,days=None,parent_lineage=None):
    by_name={x['feature']:x for x in parent_lineage}
    for feature in frame.columns:
        if days is None:
            lineage=by_name[feature]
            out_dtype='string' if pd.api.types.is_string_dtype(frame[feature].dtype) else str(frame[feature].dtype)
            item=dict(lineage)
        else:
            original=PREFIX[source]+feature.split('__',1)[1].split('D__',1)[-1] if False else None
            suffix=feature[len(WINDOW_PREFIX[source]+str(days)+'D__'):]
            original=PREFIX[source]+suffix
            lineage=by_name[original];item=dict(lineage)
            item.update({'feature':feature,'window_days':days,'window_reference_column':DATE_COLUMN[source],
                'window_predicate':f'finite, !=365243, -{days} <= {DATE_COLUMN[source]} <= 0',
                'window_endpoints_inclusive':True,'windows_overlap':True,
                'time_window_transformation':'Filter source rows by the registered relative time field, then apply the original frozen source aggregation unchanged.'})
            item['transformation']=f"{item['transformation']}; recent-window row filter: -{days} <= {DATE_COLUMN[source]} <= 0 inclusive"
            item['history_source_dependencies']=[source]
            out_dtype='string' if pd.api.types.is_string_dtype(frame[feature].dtype) else str(frame[feature].dtype)
        item.update({'feature':feature,'block':block,'output_dtype':out_dtype,'learned_state':None})
        item['uses_TARGET']=False
        item['uses_evaluation_coverage']=False
        item['uses_coverage_labels']=False
        entries.append(item)


def load_bureau_windows(ids):
    source=RAW/'bureau.csv';parent=read(ROOT/'stage2/freeze_manifest.json')
    assert digest(source)==parent['sources'][source.name]['sha256']
    permission_file=np.load(ROOT/'stage2/source_row_permissions.npz',allow_pickle=False)
    permission=permission_file['bureau__predictive_record']
    frame=pd.read_csv(source,keep_default_na=False,na_values=[''],float_precision='round_trip')
    if list(frame)!=BUREAU_COLUMNS or len(frame)!=len(permission):raise c.ProtocolViolation('Raw bureau schema/mask mismatch')
    expected=frame.DAYS_CREDIT_UPDATE.notna().to_numpy()&frame.DAYS_CREDIT_UPDATE.le(0).to_numpy()
    np.testing.assert_array_equal(expected,permission)
    eligible=frame.loc[permission&frame.SK_ID_CURR.isin(ids).to_numpy()].copy()
    recent={};meta={'raw_rows':len(frame),'eligible_root_records':len(eligible),'eligible_root_applications':int(eligible.SK_ID_CURR.nunique()),'windows':{}}
    for days in WINDOWS['bureau']:
        time=eligible.DAYS_CREDIT.to_numpy(dtype=float)
        mask=np.isfinite(time)&(time>=-days)&(time<=0)&(time!=365243)
        subset=eligible.loc[mask].copy()
        block,detail=aggregate_bureau(subset,ids,np.ones(len(subset),dtype=bool))
        block=rename_window(block,'bureau',days);name=c.block_name('bureau',days)
        recent[name]=block;meta['windows'][str(days)]={'selected_records':int(mask.sum()),
            'applications_with_records':int((block[c.WINDOW_PREFIX['bureau']+str(days)+'D__RECORD_COUNT']>0).sum()),
            'records_excluded_by_window':int((~mask).sum()),'summary':detail}
    del frame,eligible;gc.collect();return recent,meta


def load_other_windows(source,ids):
    frame,source_meta=load_h1_source(source,ids);recent={};meta={'source_loader':source_meta,'windows':{}}
    for days in WINDOWS[source]:
        time=frame[DATE_COLUMN[source]].to_numpy(dtype=float);finite=np.isfinite(time)
        mask=finite&(time>=-days)&(time<=0)&(time!=365243)
        subset=frame.loc[mask].copy()
        block=aggregate_h1(source,subset,ids);block=rename_window(block,source,days)
        block_name=c.block_name(source,days);recent[block_name]=block
        prefix=WINDOW_PREFIX[source]+str(days)+'D__'
        meta['windows'][str(days)]={'selected_records':int(mask.sum()),
            'applications_with_records':int((block[prefix+'RECORD_COUNT']>0).sum()),
            'records_without_valid_reference_date':int((~finite).sum()),
            'records_outside_window':int((finite&~mask).sum()),
            'missing_planned_period_excluded':int((~frame[DATE_COLUMN[source]].notna()).sum()) if source=='installments_payments' else 0}
        del subset,block;gc.collect()
    del frame;gc.collect();return recent,meta


def main():
    out=ROOT/'stage3/FeatureCore_v1'
    if out.exists():raise RuntimeError('FeatureCore_v1 exists; inspect before retry')
    out.mkdir();(out/'blocks').mkdir();(out/'specifications').mkdir()
    keys=pd.read_csv(ROOT/'stage3/B0_v1/B0_row_keys.csv')
    expected_keys=keys[['row_index','SK_ID_CURR']].copy();inventory={};entries=[];block_names=[];block_meta={};lineage_by_source={}
    stage2=ROOT/'stage2';parent=read(stage2/'freeze_manifest.json')
    for name in ['nested_fold_indices.npz','source_row_permissions.npz','feature_time_rules.json','source_lineage.json','impact_summary.json','protocol_guards.py']:
        assert digest(stage2/name)==parent['artifacts'][name]['sha256'],name
    dump(out/'protocol.json',{'version':'FeatureCore_v1','project_date':'2026-11-16','core_sources':SOURCES,'base':'unchanged B0_v1',
        'full_history_sources':['bureau','previous_application','installments_payments'],'recent_window_definitions':{s:{'reference_column':DATE_COLUMN[s],'days':WINDOWS[s],
            'predicate':f'finite, !=365243, -window_days <= {DATE_COLUMN[s]} <= 0 inclusive'} for s in SOURCES},
        'window_semantics':'nested, overlapping lookback windows; not disjoint bins',
        'bureau_eligibility':'frozen stage2 DAYS_CREDIT_UPDATE<=0 mask; recent window measured by DAYS_CREDIT',
        'previous_application_eligibility':'frozen stage2 at-or-before-t0 row mask; recent window measured by DAYS_DECISION',
        'installments_window_semantics':'planned schedule date DAYS_INSTALMENT defines row inclusion; actual payment date only qualifies actual-payment-derived values under inherited source rules',
        'planned_date_role':'plan fields remain planned; no scheduled row is interpreted as an actual event',
        'source_aggregation':'within-application original frozen aggregators; no label/global state, cross-source business derivations, pseudo-calendar or new fit',
        'specifications':VARIANTS,'all_applications_retained':307511,'training_performed':False})
    # Preserve the exact frozen B0/bureau/full-source blocks and their source lineage.
    for block in ['B0']+[c.block_name(s) for s in SOURCES]:
        frame,meta,lineage=c.load_parent(block,expected_keys);verify,_,_,_=c.verify_parent(block);inventory[block]=verify
        if block!='B0':lineage_by_source[block.removesuffix('_all')]=lineage
        add_entries(entries,block,frame,'B0' if block=='B0' else block.removesuffix('_all'),parent_lineage=lineage)
        frame.to_pickle(out/'blocks'/f'{block}.pkl');block_names.append(block);block_meta[block]={'rows':len(frame),'features':len(frame.columns),'recent_window':False}
        del frame;gc.collect()
    ids=keys.SK_ID_CURR.to_numpy()
    for source in SOURCES:
        if source=='bureau':windows,meta=load_bureau_windows(ids)
        else:windows,meta=load_other_windows(source,ids)
        block_meta[source+'_window_build']=meta
        for block,frame in windows.items():
            add_entries(entries,block,frame,source,int(block.split('_R')[1][:-1]),lineage_by_source[source])
            assert len(frame)==307511 and list(frame)==[e['feature'] for e in entries if e['block']==block]
            frame.to_pickle(out/'blocks'/f'{block}.pkl');block_names.append(block)
            block_meta[block]={'rows':len(frame),'features':len(frame.columns),'recent_window':True,
                'covered_applications':meta['windows'][str(int(block.split('_R')[1][:-1]))]['applications_with_records']}
            del frame;gc.collect()
        del windows;gc.collect()
    check_predictor_schema([e['feature'] for e in entries])
    for entry in entries:
        if entry['block']=='B0':assert entry['history_source_dependencies']==[]
        else:assert entry['history_source_dependencies'] in [[s] for s in SOURCES]
        assert not entry.get('uses_TARGET') and not entry.get('uses_evaluation_coverage')
    registry={'features':entries,'block_order':block_names,'block_features':{b:len([e for e in entries if e['block']==b]) for b in block_names},
        'rows':307511,'no_cross_source_business_features':True,'all_history_and_recent_values_from_frozen_aggregators':True}
    dump(out/'feature_registry.json',registry);dump(out/'source_inventory.json',inventory)
    dump(out/'feature_lineage.json',{'features':entries,'source_inventory':inventory,'recent_windows':{s:{'reference_column':DATE_COLUMN[s],'days':WINDOWS[s]} for s in SOURCES},
        'no_cross_source_business_derivation':True,'no_TARGET_or_coverage_labels':True})
    spec_summaries=[]
    for variant in VARIANTS:
        spec=c.build_spec(entries,variant);dump(out/'specifications'/f'{variant}.json',spec)
        spec_summaries.append({'specification':variant,'feature_count':spec['feature_count'],'categorical_columns':len(spec['categorical_columns']),
            'included_blocks':','.join(spec['included_blocks'])})
    pd.DataFrame(spec_summaries).to_csv(out/'specification_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame([{'block':b,**m} for b,m in block_meta.items() if 'features' in m]).to_csv(out/'block_summary.csv',index=False,encoding='utf-8-sig')
    # One profile per unique column in the union, computed from each frozen block.
    profile=[]
    for block in block_names:
        frame=pd.read_pickle(out/'blocks'/f'{block}.pkl')
        for name in frame:
            s=frame[name];profile.append({'block':block,'feature':name,'dtype':'string' if pd.api.types.is_string_dtype(s.dtype) else str(s.dtype),
                'missing_count':int(s.isna().sum()),'cardinality_nonmissing':int(s.nunique(dropna=True)),
                'has_record_marker':'HAS_RECORD' in name or 'HAS_MONTH0_RECORD' in name})
        del frame;gc.collect()
    pd.DataFrame(profile).to_csv(out/'feature_summary.csv',index=False,encoding='utf-8-sig')
    keys.to_csv(out/'row_keys.csv',index=False)
    full_names=[e['feature'] for e in entries]
    assert len(full_names)==1517 and len(set(full_names))==1517
    dump(out/'build_summary.json',{'rows':307511,'union_features':len(full_names),'full_history_features':470,
        'recent_window_features':1047,'specifications':spec_summaries,'block_details':block_meta,
        'window_records_are_overlapping_not_disjoint':True,'TARGET_read':False,'evaluation_coverage_read':False,
        'training_performed':False,'feature_selection_performed':False})
    relevant=[stage2/'freeze_manifest.json',stage2/'nested_fold_indices.npz',stage2/'source_row_permissions.npz',stage2/'feature_time_rules.json',stage2/'source_lineage.json',
        ROOT/'experiments/B0_lightgbm_cpu_v1/run_spec.json',ROOT/'experiments/B0_plus_bureau_lightgbm_cpu_v1/run_spec.json']
    for block in ['B0']+[c.block_name(s) for s in SOURCES]:relevant.append(Path(inventory[block]['folder'])/'freeze_manifest.json')
    artifacts=[p for p in out.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    dump(out/'candidate_manifest.json',{'version':'FeatureCore_v1','parent_inputs_sha256':{str(p):digest(p) for p in relevant},
        'artifacts':{str(p.relative_to(out)).replace('\\','/'):{'sha256':digest(p),'bytes':p.stat().st_size} for p in artifacts},
        'shared_code':{str(p):digest(p) for p in [Path(__file__).resolve(),Path(c.__file__).resolve()]},
        'training_performed':False,'freeze_requires_verification':True})
    print(json.dumps({'status':'candidate_built','summary':read(out/'build_summary.json')},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
