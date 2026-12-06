"""Prepare one source at a time; feature definitions fixed before any new fits."""
from pathlib import Path
import sys,argparse,json,csv
import source_contract as c
from source_contract import ROOT,digest,dump,specs,load_source,aggregate,SOURCES
import numpy as np
import pandas as pd
sys.path.insert(0,str(ROOT/'stage3/B0_v1'))
from b0_contract import load_b0


def main(source):
    out=ROOT/'stage3'/('B0_plus_'+source+'_v1')
    if out.exists():raise RuntimeError('Source feature directory exists; inspect before any retry')
    raw=ROOT/'data/raw'/(source+'.csv');dictionary=raw.parent/'HomeCredit_columns_description.csv'
    stage2=ROOT/'stage2';b0dir=ROOT/'stage3/B0_v1';baseline=ROOT/'experiments/B0_lightgbm_cpu_v1'
    parent=json.loads((stage2/'freeze_manifest.json').read_text(encoding='utf-8'))
    assert digest(raw)==parent['sources'][raw.name]['sha256']
    assert digest(stage2/'source_row_permissions.npz')==parent['artifacts']['source_row_permissions.npz']['sha256']
    definitions=specs(source)
    protocol={'version':'B0_plus_'+source+'_v1','date':'2026-11-14','scope':'separate H1 single-source experiment preparation','source':source,'active_history_sources':[source],
        'other_history_inputs':False,'TARGET_read':False,'H2_H3_V3_enabled':False,'model_training_in_feature_builder':False,
        'source_grain':'historical application, not realized loan exposure' if source=='previous_application' else 'observed source record; versioned schedule keys are not independent obligations',
        'time_policy':'stage2 row permission; planned dates retain planned role; actual events <=t0; special date 365243 becomes missing',
        'aggregation':'full-history, current-application-local; no windows, trends, decay, latest-K, label statistics or global category encoding',
        'categorical':'previous source text modes remain strings, lexical ties; training vocabularies deferred',
        'money_policy':'reported-value record distributions and same-record ratios only; no absolute AMT sums or FX claims',
        'payment_policy':None if source=='previous_application' else {'partial_payments':'do not infer whole-installment shortfall/settlement from individual rows','repeated_plans':'never sum repeated AMT_INSTALMENT; no actual-payment totals across versions/contracts','missing_actual':'unknown, not unpaid/zero','weighting':'source-record weighted, no exact-row deduplication or selection of one calendar version'},
        'source_feature_specs':definitions,'keep_all_current_applications':True,'baseline':'B0 + LightGBM; exact previous learning parameters','numeric_missing':'preserve','sample_std':'ddof=1; singleton missing','source_presence':'counts zero and values/modes missing if no source','feature_selection':False}
    out.mkdir(parents=True);dump(out/'protocol.json',protocol)
    b0=load_b0(b0dir);keys=pd.read_csv(b0dir/'B0_row_keys.csv')
    frame,meta=load_source(source,keys.SK_ID_CURR.to_numpy())
    block=aggregate(source,frame,keys.SK_ID_CURR.to_numpy());combined=pd.concat([b0,block],axis=1)
    pd.testing.assert_frame_equal(combined[b0.columns],b0,check_exact=True)
    assert len(combined)==307511
    # Only equality/cardinality uses ID keys; they never enter predictor values.
    meta['source_applications']=int(frame.SK_ID_CURR.nunique());meta['source_missing_applications']=307511-meta['source_applications']
    if source=='installments_payments':meta['additional_repeated_schedule_records_in_population']=int(len(frame)-len(frame.drop_duplicates(c.INST_KEYS)))
    meta.update({'source_features':len(block.columns),'combined_features':len(combined.columns),'rows':len(combined),'training_performed':False,'feature_selection_performed':False,'H2_H3_V3_executed':False})
    def types(df):return {k:'string' if pd.api.types.is_string_dtype(df[k].dtype) else str(df[k].dtype) for k in df}
    schema={'version':protocol['version'],'source':source,'rows':len(combined),'feature_order':list(combined),'dtypes':types(combined),
        'source_feature_order':list(block),'source_dtypes':types(block),'combined_categorical_columns':[k for k in combined if pd.api.types.is_string_dtype(combined[k].dtype)]}
    dump(out/'feature_schema.json',schema)
    with dictionary.open(encoding='cp1252',newline='') as f:desc=[r for r in csv.DictReader(f) if r['Table']==source+'.csv']
    for d in definitions:
        d.update({'source_file':str(raw),'source_sha256':parent['sources'][raw.name]['sha256'],'group_key':'SK_ID_CURR','ID_usage':'group/relationship cardinality only, never numerical ID magnitude','dictionary_evidence':[r for r in desc if r['Row'].strip() in d['prediction_value_columns']]})
    dump(out/'feature_lineage.json',{'B0':json.loads((b0dir/'feature_lineage.json').read_text(encoding='utf-8'))['features'],'source_features':definitions,'active_history_sources':[source],'other_history_dependency':False})
    fields=['feature','source_table','prediction_value_columns','transformation','output_dtype','empty_value','time_role','history_source_dependencies']
    with (out/'feature_catalog.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for d in definitions:writer.writerow({k:json.dumps(d[k],ensure_ascii=False) if isinstance(d[k],list) else d[k] for k in fields})
    profile=[]
    for name in combined:
        s=combined[name];profile.append({'feature':name,'dtype':types(combined[[name]])[name],'source':source if name in block else 'application','missing_count':int(s.isna().sum()),'missing_percent':float(s.isna().mean()*100),'cardinality_nonmissing':int(s.nunique(dropna=True)),'constant_nonmissing':bool(s.nunique(dropna=True)<=1)})
    pd.DataFrame(profile).to_csv(out/'feature_summary.csv',index=False)
    block.to_csv(out/'source_features.csv.gz',index=False,na_rep='',compression={'method':'gzip','compresslevel':6,'mtime':0})
    combined.to_csv(out/'combined_features.csv.gz',index=False,na_rep='',compression={'method':'gzip','compresslevel':6,'mtime':0})
    keys.to_csv(out/'row_keys.csv',index=False);dump(out/'build_summary.json',meta)
    sources=[raw,dictionary,b0dir/'B0_features.csv.gz',b0dir/'B0_row_keys.csv',b0dir/'freeze_manifest.json',stage2/'source_row_permissions.npz',stage2/'nested_fold_indices.npz',stage2/'feature_time_rules.json',baseline/'run_spec.json']
    artifacts=['protocol.json','feature_schema.json','feature_lineage.json','feature_catalog.csv','feature_summary.csv','source_features.csv.gz','combined_features.csv.gz','row_keys.csv','build_summary.json']
    dump(out/'candidate_manifest.json',{'source':source,'sources':{str(p):digest(p) for p in sources},'artifacts':{name:{'sha256':digest(out/name),'bytes':(out/name).stat().st_size} for name in artifacts},'shared_code':{str(p):digest(p) for p in [Path(__file__).resolve(),Path(c.__file__).resolve()]},'training_performed':False,'freeze_requires_verification':True})
    print(json.dumps({'status':'candidate_built','directory':str(out),'summary':meta},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');p=argparse.ArgumentParser();p.add_argument('--source',choices=SOURCES,required=True);main(p.parse_args().source)
