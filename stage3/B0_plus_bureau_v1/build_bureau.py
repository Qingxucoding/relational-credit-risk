"""Prepare and freeze B0 + bureau only; no labels or training are read/run."""
import bureau_contract as contract
from bureau_contract import ROOT,SOURCE_COLUMNS,CATEGORICAL,NUMERIC,MONEY,STATUS,RATIOS,specs,aggregate_bureau,digest,dump
from pathlib import Path
import csv,json,sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(ROOT/'stage3/B0_v1'))
from b0_contract import load_b0

OUT=Path(__file__).resolve().parent;B0=ROOT/'stage3/B0_v1';PARENT=ROOT/'stage2'
SOURCE=ROOT/'data/raw/bureau.csv'
DICTIONARY=SOURCE.parent/'HomeCredit_columns_description.csv'
BASELINE=ROOT/'experiments/B0_lightgbm_cpu_v1'


def main():
    if (OUT/'freeze_manifest.json').exists():raise RuntimeError('Already frozen; create a new version instead of overwriting')
    parent=json.loads((PARENT/'freeze_manifest.json').read_text(encoding='utf-8'))
    for path in [SOURCE,DICTIONARY]:assert digest(path)==parent['sources'][path.name]['sha256'],path.name
    for name in ['source_row_permissions.npz','feature_time_rules.json','source_lineage.json','nested_fold_indices.npz']:
        assert digest(PARENT/name)==parent['artifacts'][name]['sha256'],name
    baseline=json.loads((BASELINE/'results.json').read_text(encoding='utf-8'))
    verified=json.loads((BASELINE/'verification.json').read_text(encoding='utf-8'));assert verified['status']=='passed'
    definitions=specs()
    protocol={'version':'B0_plus_bureau_v1','date':'2026-11-14','stage':'H1_first_source_feature_preparation_only','training_authorized':False,
        'user_selected_main_baseline':'B0 + LightGBM','main_baseline_experiment':'experiments/B0_lightgbm_cpu_v1','logistic_role':'reference_only',
        'source_experiment':'B0 + bureau','active_history_sources':['bureau'],'excluded_history_sources':['bureau_balance','previous_application','POS_CASH_balance','credit_card_balance','installments_payments'],
        'hypotheses':{'H1':'preparation only; no evidence of gain yet','H2_enabled':False,'H3_enabled':False,'V3_execution_enabled':False,'V3_challenge_type':'home_credit_only'},
        'inheritance':{'B0':'unchanged B0_v1','folds':'unchanged stage2 V2 outer5/inner3','time_rules_sha256':digest(PARENT/'feature_time_rules.json'),'source_lineage_sha256':digest(PARENT/'source_lineage.json'),'main_baseline_spec_sha256':baseline['spec_sha256']},
        'record_policy':'exact stage2 bureau__predictive_record mask; excludes entire late-update bureau rows from every derived count/value/marker; raw files and all applications retained',
        'aggregation':'within SK_ID_CURR only; fixed full-history summaries; no windows/decay/trend/latest-K and no population fit',
        'categorical_policy':'3 per-application string modes with lexical tie-break; local distinct/missing/mode-share stats; fixed literal status predicates; no fitted global vocabulary or target encoding',
        'fixed_status_literals':STATUS,
        'monetary_policy':{'rationale':'dictionary does not establish a common converted monetary unit','absolute_value_statistics':'only when the application has exactly one known currency and none missing','nonmissing_amount_counts':'retained even when currencies mix; counts have no currency unit','mixed_or_unknown_currency':'amount min/max/mean/std/sum missing, retain applicant/counts/status/dates/ratios','record_ratios':'same-record numerator/denominator, both finite and denominator>0; no FX or clipping'},
        'missing_policy':{'empty_source':'counts 0, HAS_RECORD 0; numerical value summaries/ratios and modes missing','all_values_missing':'sum(min_count=1) missing; not zero','singleton_std':'sample std ddof=1 remains missing','categorical':'preserve raw text and missing; training-fold vocab deferred'},
        'dates':{'DAYS_CREDIT_ENDDATE':'planned_only; positive scheduled future retained','DAYS_CREDIT':'observed_past_or_t0','DAYS_ENDDATE_FACT':'observed_past_or_t0','DAYS_CREDIT_UPDATE':'snapshot timestamp; eligibility <=0','special_365243':'missing in relative dates, never a real event'},
        'source_prediction_schema':definitions,'no_inputs':['TARGET','IDs as predictors','evaluation coverage labels','fold membership as predictors','model importance/outer scores for feature screening'],
        'remaining_before_training':['user authorization to train this feature variant','review the conservative mixed-currency policy if a different amount convention is desired']}
    dump(OUT/'protocol.json',protocol)
    b0=load_b0(B0);keys=pd.read_csv(B0/'B0_row_keys.csv')
    raw=pd.read_csv(SOURCE,keep_default_na=False,na_values=[''],float_precision='round_trip')
    assert list(raw)==SOURCE_COLUMNS
    permission=np.load(PARENT/'source_row_permissions.npz',allow_pickle=False)['bureau__predictive_record']
    block,detail=aggregate_bureau(raw,keys.SK_ID_CURR.to_numpy(),permission)
    combined=pd.concat([b0,block],axis=1)
    assert combined.shape==(307511,121+len(definitions)) and block.shape==(307511,len(definitions))
    pd.testing.assert_frame_equal(combined[b0.columns],b0,check_exact=True)
    frozen_keys=pd.read_csv(PARENT/'fold_assignments.csv',usecols=['row_index','SK_ID_CURR'])
    pd.testing.assert_frame_equal(keys,frozen_keys,check_exact=True)
    def dtypes(frame):return {c:'string' if pd.api.types.is_string_dtype(frame[c].dtype) else str(frame[c].dtype) for c in frame}
    schema={'version':'B0_plus_bureau_v1','rows':len(keys),'block_order':list(block),'block_dtypes':dtypes(block),'combined_order':list(combined),'combined_dtypes':dtypes(combined),'block_categorical_columns':[d['feature'] for d in definitions if d['output_dtype']=='string'],'combined_categorical_columns':[c for c in combined if pd.api.types.is_string_dtype(combined[c].dtype)],'key_sidecar':'row_keys.csv','encoding':'none; string modes retained','CSV_missing_token':'empty field','CSV_float_loader':'round_trip'}
    dump(OUT/'feature_schema.json',schema)
    with DICTIONARY.open(encoding='cp1252',newline='') as stream:
        dictionary=[r for r in csv.DictReader(stream) if r['Table']=='bureau.csv']
    source_fingerprint=digest(SOURCE)
    for d in definitions:
        d.update({'source_file':str(SOURCE),'source_sha256':source_fingerprint,'eligibility_mask':'stage2/source_row_permissions.npz::bureau__predictive_record','dictionary_evidence':[r for r in dictionary if r['Row'].strip() in d['prediction_value_columns']]})
    # Preserve original B0 lineage verbatim; add only the bureau-owned block.
    inherited=json.loads((B0/'feature_lineage.json').read_text(encoding='utf-8'))['features']
    dump(OUT/'feature_lineage.json',{'B0_features_unchanged':inherited,'bureau_features':definitions,'prediction_dependencies':['application_train','bureau'],'bureau_balance_dependency':False,'row_keys_are_not_predictors':True,'evaluation_groups_are_not_predictors':True})
    with (OUT/'feature_catalog.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        fields=['feature','source_table','prediction_value_columns','transformation','output_dtype','empty_application_value','time_role','currency_homogeneity_required_for_value','history_source_dependencies']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for d in definitions:writer.writerow({k:json.dumps(d[k],ensure_ascii=False) if isinstance(d[k],list) else d[k] for k in fields})
    summary=[]
    for c in combined:
        s=combined[c];text=pd.api.types.is_string_dtype(s.dtype)
        summary.append({'feature':c,'source':'bureau' if c.startswith('bureau__') else 'application','dtype':'string' if text else str(s.dtype),'rows':len(s),'missing_count':int(s.isna().sum()),'missing_percent':100*float(s.isna().mean()),'cardinality_nonmissing':int(s.nunique(dropna=True)),'all_missing':bool(s.isna().all()),'constant_nonmissing':bool(s.nunique(dropna=True)<=1),'infinite_count':None if text else int(np.isinf(s.to_numpy(dtype=float)).sum())})
    pd.DataFrame(summary).to_csv(OUT/'feature_summary.csv',index=False)
    block.to_csv(OUT/'bureau_features.csv.gz',index=False,na_rep='',compression={'method':'gzip','compresslevel':6,'mtime':0})
    combined.to_csv(OUT/'B0_plus_bureau_features.csv.gz',index=False,na_rep='',compression={'method':'gzip','compresslevel':6,'mtime':0})
    keys.to_csv(OUT/'row_keys.csv',index=False)
    detail.update({'B0_features':121,'new_bureau_features':len(block.columns),'combined_features':len(combined.columns),'new_bureau_text_modes':3,'combined_text_categories':len(schema['combined_categorical_columns']),'training_performed':False,'feature_selection_performed':False,'H2_H3_V3_executed':False,'late_update_applications_retained':17,'no_bureau_applications_retained':int(block.bureau__HAS_RECORD.eq(0).sum()),'all_missing_bureau_columns':[r['feature'] for r in summary if r['source']=='bureau' and r['all_missing']]})
    dump(OUT/'build_summary.json',detail)
    sources=[SOURCE,DICTIONARY,B0/'B0_features.csv.gz',B0/'B0_row_keys.csv',B0/'freeze_manifest.json',B0/'feature_lineage.json',PARENT/'source_row_permissions.npz',PARENT/'feature_time_rules.json',PARENT/'source_lineage.json',PARENT/'nested_fold_indices.npz',BASELINE/'run_spec.json',BASELINE/'results.json',BASELINE/'verification.json']
    artifacts=['protocol.json','bureau_features.csv.gz','B0_plus_bureau_features.csv.gz','row_keys.csv','feature_schema.json','feature_lineage.json','feature_catalog.csv','feature_summary.csv','build_summary.json','bureau_contract.py','build_bureau.py','verify_bureau.py']
    dump(OUT/'freeze_manifest.json',{'version':'B0_plus_bureau_v1','sources':{str(p):digest(p) for p in sources},'artifacts':{name:{'sha256':digest(OUT/name),'bytes':(OUT/name).stat().st_size} for name in artifacts},'predictive_history_inputs':[str(SOURCE)],'application_source':'frozen B0_v1','raw_TARGET_values_read':False,'training_performed':False})
    print(json.dumps({'status':'built; independent verification required','summary':detail},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
