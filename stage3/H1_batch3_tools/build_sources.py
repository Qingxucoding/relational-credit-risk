"""Build independent monthly source tables; write a candidate, never train."""
from pathlib import Path
import sys,argparse,json,csv,gc
import source_contract as c
from source_contract import ROOT,RAW,SOURCES,digest,dump,specs,load_source,aggregate,prefix
import numpy as np
import pandas as pd
sys.path.insert(0,str(ROOT/'stage3/B0_v1'))
from b0_contract import load_b0


def main(source):
    out=ROOT/f'stage3/B0_plus_{source}_v1'
    if out.exists():raise RuntimeError('Output exists; inspect before any retry')
    stage2=ROOT/'stage2';b0dir=ROOT/'stage3/B0_v1';baseline=ROOT/'experiments/B0_lightgbm_cpu_v1';raw=RAW/(source+'.csv');dictionary=RAW/'HomeCredit_columns_description.csv'
    parent=json.loads((stage2/'freeze_manifest.json').read_text(encoding='utf-8'))
    assert digest(raw)==parent['sources'][raw.name]['sha256']
    for name in ['source_row_permissions.npz','nested_fold_indices.npz','feature_time_rules.json','source_lineage.json']:
        assert digest(stage2/name)==parent['artifacts'][name]['sha256'],name
    definitions=specs(source)
    protocol={'version':out.name,'date':'2026-11-16','scope':'H1 third batch; independent monthly single-source',
        'active_history_sources':[source],'history_business_inputs':[source],
        'join_only_inputs':['bureau.csv: SK_ID_BUREAU, SK_ID_CURR only'] if source=='bureau_balance' else [],
        'TARGET_read':False,'evaluation_coverage_read':False,'other_history_business_values_read':False,
        'model_training_in_feature_builder':False,'H2_H3_V3_enabled':False,
        'source_grain':'contract-month snapshot; record-weighted if repeated keys',
        'time_policy':'finite MONTHS_BALANCE < 0 for every business value, numeric/statistic/count/category; zero contributes one Boolean presence marker only',
        'aggregation':'full negative-month history local to current application; no window/recency/trend/transition/decay/latest-K',
        'monthly_zero':'only HAS_MONTH0_RECORD may depend on zero-month rows; cannot supply contract counts/status/modes/missing counts',
        'bureau_bridge':'all raw ID pairs; do not inspect parent update date or business values; retain independently eligible child months',
        'unmapped_bureau_children':'quarantine unassignable raw rows, count explicitly; no owner imputation; confirm root coverage against stage2',
        'no_parent_inner_join':True,'no_record_deduplication':True,
        'money_policy':'reported-value record distributions and same-snapshot ratios only; no AMT sum across months or contracts; no FX/settlement claims',
        'planned_fields':['CNT_INSTALMENT','CNT_INSTALMENT_FUTURE'] if source=='POS_CASH_balance' else [],
        'category_policy':'within-application text mode with lexical ties, no label/global vocabulary; training-fold mapping deferred',
        'bureau_status_policy':'0..5/C/X remain literal values; X/C not numeric zero; delinquent share uses known 0..5 denominator only',
        'keep_all_current_applications':True,'source_feature_specs':definitions,'numeric_missing':'preserved; no source -> counts0 and statistics/modes missing',
        'feature_selection':False,'baseline':'original B0_v1 plus unchanged fixed LightGBM protocol'}
    out.mkdir(parents=True);dump(out/'protocol.json',protocol)
    b0=load_b0(b0dir);keys=pd.read_csv(b0dir/'B0_row_keys.csv');ids=keys.SK_ID_CURR.to_numpy()
    frame,meta=load_source(source,ids);block=aggregate(source,frame,ids);pre=prefix(source)
    combined=pd.concat([b0,block],axis=1);pd.testing.assert_frame_equal(combined[b0.columns],b0,check_exact=True)
    count=block[pre+'RECORD_COUNT'];zero=block[pre+'HAS_MONTH0_RECORD'].astype(bool)
    meta.update({'source_applications':int((count.gt(0)|zero).sum()),'source_missing_applications':int((count.eq(0)&~zero).sum()),
        'negative_history_applications':int(count.gt(0).sum()),'month0_marker_applications':int(zero.sum()),
        'month0_only_applications':int((count.eq(0)&zero).sum()),'additional_repeated_contract_month_records':int(block[pre+'REPEATED_CONTRACT_MONTH_ROW_COUNT'].sum()),
        'source_features':len(block.columns),'combined_features':len(combined.columns),'rows':len(combined),
        'training_performed':False,'feature_selection_performed':False,'H2_H3_V3_executed':False,
        'source_numeric_negative_counts':{col:int(frame.loc[frame.MONTHS_BALANCE.lt(0),col].lt(0).sum()) for col in c.numeric_columns(source)}})
    del frame;gc.collect()
    def types(df):return {k:'string' if pd.api.types.is_string_dtype(df[k].dtype) else str(df[k].dtype) for k in df}
    schema={'version':out.name,'source':source,'rows':len(combined),'feature_order':list(combined),'dtypes':types(combined),
        'source_feature_order':list(block),'source_dtypes':types(block),'combined_categorical_columns':[k for k in combined if pd.api.types.is_string_dtype(combined[k].dtype)]}
    dump(out/'feature_schema.json',schema)
    with dictionary.open(encoding='cp1252',newline='') as f:desc=[r for r in csv.DictReader(f) if r['Table']==source+'.csv']
    for d in definitions:d.update({'source_file':str(raw),'source_sha256':parent['sources'][raw.name]['sha256'],
        'group_key':'SK_ID_CURR','ID_usage':'join/equality/cardinality only; no numeric ID magnitude',
        'dictionary_evidence':[r for r in desc if r['Row'].strip() in d['prediction_value_columns']]})
    dump(out/'feature_lineage.json',{'B0':json.loads((b0dir/'feature_lineage.json').read_text(encoding='utf-8'))['features'],
        'source_features':definitions,'active_history_sources':[source],'join_only_dependencies':protocol['join_only_inputs'],'other_history_business_dependency':False})
    fields=['feature','source_table','prediction_value_columns','transformation','output_dtype','empty_value','time_role','time_filter','history_source_dependencies','join_dependencies']
    with (out/'feature_catalog.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for d in definitions:w.writerow({k:json.dumps(d[k],ensure_ascii=False) if isinstance(d[k],list) else d[k] for k in fields})
    profile=[]
    for name in combined:
        s=combined[name];n=int(s.nunique(dropna=True));profile.append({'feature':name,'dtype':schema['dtypes'][name],
            'source':source if name in block else 'application','missing_count':int(s.isna().sum()),'missing_percent':float(s.isna().mean()*100),
            'cardinality_nonmissing':n,'constant_nonmissing':n<=1,'zero_count':None if pd.api.types.is_string_dtype(s.dtype) else int(s.eq(0).sum())})
    pd.DataFrame(profile).to_csv(out/'feature_summary.csv',index=False)
    for df,name in [(block,'source_features.csv.gz'),(combined,'combined_features.csv.gz')]:df.to_csv(out/name,index=False,na_rep='',compression={'method':'gzip','compresslevel':6,'mtime':0})
    keys.to_csv(out/'row_keys.csv',index=False);dump(out/'build_summary.json',meta)
    sources=[raw,dictionary,b0dir/'B0_features.csv.gz',b0dir/'B0_row_keys.csv',b0dir/'freeze_manifest.json',stage2/'source_row_permissions.npz',stage2/'nested_fold_indices.npz',stage2/'feature_time_rules.json',stage2/'source_lineage.json',baseline/'run_spec.json']
    if source=='bureau_balance':sources.append(RAW/'bureau.csv')
    artifacts=['protocol.json','feature_schema.json','feature_lineage.json','feature_catalog.csv','feature_summary.csv','source_features.csv.gz','combined_features.csv.gz','row_keys.csv','build_summary.json']
    dump(out/'candidate_manifest.json',{'source':source,'sources':{str(p):digest(p) for p in sources},
        'artifacts':{name:{'sha256':digest(out/name),'bytes':(out/name).stat().st_size} for name in artifacts},
        'shared_code':{str(p):digest(p) for p in [Path(__file__).resolve(),Path(c.__file__).resolve()]},'training_performed':False,'freeze_requires_verification':True})
    print(json.dumps({'status':'candidate_built','source':source,'summary':meta},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');p=argparse.ArgumentParser();p.add_argument('--source',choices=SOURCES,required=True);main(p.parse_args().source)
