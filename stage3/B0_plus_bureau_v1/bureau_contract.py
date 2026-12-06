"""Row-local, label-free bureau source block. No model or learned vocabulary."""
from pathlib import Path
import sys,hashlib,json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'stage2'))
import numpy as np
import pandas as pd
from protocol_guards import ProtocolViolation,check_predictor_schema

SOURCE_COLUMNS=['SK_ID_CURR','SK_ID_BUREAU','CREDIT_ACTIVE','CREDIT_CURRENCY','DAYS_CREDIT','CREDIT_DAY_OVERDUE','DAYS_CREDIT_ENDDATE','DAYS_ENDDATE_FACT','AMT_CREDIT_MAX_OVERDUE','CNT_CREDIT_PROLONG','AMT_CREDIT_SUM','AMT_CREDIT_SUM_DEBT','AMT_CREDIT_SUM_LIMIT','AMT_CREDIT_SUM_OVERDUE','CREDIT_TYPE','DAYS_CREDIT_UPDATE','AMT_ANNUITY']
CATEGORICAL=['CREDIT_ACTIVE','CREDIT_CURRENCY','CREDIT_TYPE']
DATE_NAMES={'DAYS_CREDIT':'PAST_CREDIT_DAY','DAYS_CREDIT_ENDDATE':'PLANNED_CREDIT_END_DAY','DAYS_ENDDATE_FACT':'OBSERVED_ENDDATE_FACT_DAY','DAYS_CREDIT_UPDATE':'SNAPSHOT_UPDATE_DAY'}
NUMERIC=['DAYS_CREDIT','CREDIT_DAY_OVERDUE','CNT_CREDIT_PROLONG','DAYS_CREDIT_ENDDATE','DAYS_ENDDATE_FACT','DAYS_CREDIT_UPDATE','AMT_CREDIT_MAX_OVERDUE','AMT_CREDIT_SUM','AMT_CREDIT_SUM_DEBT','AMT_CREDIT_SUM_LIMIT','AMT_CREDIT_SUM_OVERDUE','AMT_ANNUITY']
MONEY=[c for c in NUMERIC if c.startswith('AMT_')]
SUM_FIELDS=['AMT_CREDIT_SUM','AMT_CREDIT_SUM_DEBT','AMT_CREDIT_SUM_LIMIT','AMT_CREDIT_SUM_OVERDUE','AMT_ANNUITY','CNT_CREDIT_PROLONG']
STATS=['COUNT_KNOWN','MIN','MAX','MEAN','STD']
STATUS={'ACTIVE':'Active','CLOSED':'Closed','SOLD':'Sold','BAD_DEBT':'Bad debt'}
RATIOS={'DEBT_TO_REPORTED_CREDIT':('AMT_CREDIT_SUM_DEBT','AMT_CREDIT_SUM'),'OVERDUE_TO_REPORTED_CREDIT':('AMT_CREDIT_SUM_OVERDUE','AMT_CREDIT_SUM'),'DEBT_TO_REPORTED_LIMIT':('AMT_CREDIT_SUM_DEBT','AMT_CREDIT_SUM_LIMIT')}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def dump(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def base_name(column):return DATE_NAMES.get(column,column)


def specs():
    result=[]
    def add(name,inputs,operation,dtype='float64',empty='missing',time_role='as_of_snapshot',currency_gate=False):
        result.append({'feature':'bureau__'+name,'source_table':'bureau','prediction_value_columns':inputs,
            'eligibility_columns':['DAYS_CREDIT_UPDATE'],'group_key':'SK_ID_CURR','record_key_for_integrity_only':'SK_ID_BUREAU',
            'transformation':operation,'output_dtype':dtype,'empty_application_value':empty,'time_role':time_role,
            'currency_homogeneity_required_for_value':currency_gate,'history_source_dependencies':['bureau'],
            'join_only_dependencies':[],'uses_TARGET':False,'uses_evaluation_coverage':False,'learned_state':None})
    add('RECORD_COUNT',[],'count all eligible bureau rows','int64','0')
    add('HAS_RECORD',[],'uint8(eligible row count > 0)','uint8','0')
    add('MONETARY_AGG_DEFINED',['CREDIT_CURRENCY'],'uint8(exactly one nonmissing currency and no currency missing)','uint8','0')
    for col in NUMERIC:
        role='planned_only' if col=='DAYS_CREDIT_ENDDATE' else ('observed_past_or_t0' if col in ['DAYS_CREDIT','DAYS_ENDDATE_FACT'] else 'as_of_snapshot')
        for stat in STATS:
            count=stat=='COUNT_KNOWN';gate=col in MONEY and not count
            add(base_name(col)+'_'+stat,[col]+(['CREDIT_CURRENCY'] if gate else []),f'{stat.lower()} of eligible source values; sample std ddof=1',
                'int64' if count else 'float64','0' if count else 'missing',role,gate)
    for col in SUM_FIELDS:
        gate=col in MONEY
        add(base_name(col)+'_SUM',[col]+(['CREDIT_CURRENCY'] if gate else []),'sum(min_count=1), not zero when all values missing',currency_gate=gate)
    for col in CATEGORICAL:
        add(col+'_MODE',[col],'most frequent nonmissing value within this application; lexical tie-break','string')
        add(col+'_NUNIQUE',[col],'number of distinct nonmissing values within this application','int64','0')
        add(col+'_MISSING_COUNT',[col],'number of missing values among eligible rows','int64','0')
        add(col+'_MODE_SHARE',[col],'most frequent nonmissing count / all nonmissing count')
    for key,text in STATUS.items():add(key+'_COUNT',['CREDIT_ACTIVE'],'count literal CREDIT_ACTIVE == '+text,'int64','0')
    for name,(numerator,denominator) in RATIOS.items():
        for stat in STATS:
            count=stat=='COUNT_KNOWN'
            add(name+'_'+stat,[numerator,denominator],f'per-record ratio if both finite and denominator>0, then {stat.lower()} (std ddof=1)',
                'int64' if count else 'float64','0' if count else 'missing','dimensionless_record_ratio')
    add('PAST_DUE_COUNT',['CREDIT_DAY_OVERDUE'],'count explicitly reported CREDIT_DAY_OVERDUE>0; never inferred from planned dates','int64','0')
    add('ACTIVE_SHARE_AMONG_KNOWN',['CREDIT_ACTIVE'],'Active count / nonmissing CREDIT_ACTIVE count')
    add('PAST_DUE_SHARE_AMONG_KNOWN',['CREDIT_DAY_OVERDUE'],'reported positive DPD count / nonmissing reported DPD count')
    assert len(result)==103
    return result


def validate_source(frame,application_ids,permission):
    if list(frame.columns)!=SOURCE_COLUMNS:raise ProtocolViolation('Unexpected bureau schema, label, or other-source columns')
    if len(permission)!=len(frame):raise ProtocolViolation('Source-row permission length mismatch')
    if frame.SK_ID_BUREAU.isna().any() or not frame.SK_ID_BUREAU.is_unique or frame.SK_ID_CURR.isna().any():
        raise ProtocolViolation('Missing/nonunique bureau record keys')
    if len(np.unique(application_ids))!=len(application_ids):raise ProtocolViolation('Duplicate root application IDs')
    expected=frame.DAYS_CREDIT_UPDATE.notna().to_numpy() & frame.DAYS_CREDIT_UPDATE.le(0).to_numpy()
    if not np.array_equal(expected,np.asarray(permission,dtype=bool)):raise ProtocolViolation('Frozen time mask does not match source timestamps')


def aggregate_bureau(frame,application_ids,permission,y=None):
    if y is not None:raise ProtocolViolation('Source aggregation must not receive labels')
    validate_source(frame,application_ids,permission)
    index=pd.Index(application_ids,name='SK_ID_CURR')
    allowed=np.asarray(permission,dtype=bool) & frame.SK_ID_CURR.isin(index).to_numpy()
    a=frame.loc[allowed].copy().reset_index(drop=True)
    for c in CATEGORICAL:a[c]=a[c].astype(pd.StringDtype(storage='python'))
    for c in ['DAYS_CREDIT','DAYS_CREDIT_ENDDATE','DAYS_ENDDATE_FACT','DAYS_CREDIT_UPDATE']:
        a[c]=a[c].mask(a[c].eq(365243))
    for c in ['DAYS_CREDIT','DAYS_ENDDATE_FACT']:
        if a[c].gt(0).any():raise ProtocolViolation('A positive actual-event date cannot enter a past-event feature')
    if np.isinf(a[NUMERIC].to_numpy(dtype=float)).any():raise ProtocolViolation('Infinite source numeric value requires review')
    g=a.groupby('SK_ID_CURR',sort=False,observed=True)
    size=g.size()
    # All currency checks are local to an application; no FX or population fit.
    currency_known=g.CREDIT_CURRENCY.count();currency_n=g.CREDIT_CURRENCY.nunique(dropna=True)
    money_ok=currency_n.eq(1)&currency_known.eq(size)
    output={}
    def count(series):return series.reindex(index,fill_value=0).astype('int64')
    def value(series,gate=False):
        if gate:series=series.where(money_ok)
        return series.reindex(index).astype('float64')
    output['bureau__RECORD_COUNT']=count(size)
    output['bureau__HAS_RECORD']=size.reindex(index,fill_value=0).gt(0).astype('uint8')
    output['bureau__MONETARY_AGG_DEFINED']=money_ok.reindex(index,fill_value=False).astype('uint8')
    aggregated=g[NUMERIC].agg(['count','min','max','mean','std'])
    operation={'COUNT_KNOWN':'count','MIN':'min','MAX':'max','MEAN':'mean','STD':'std'}
    for col in NUMERIC:
        for stat in STATS:
            s=aggregated[(col,operation[stat])]
            output['bureau__'+base_name(col)+'_'+stat]=count(s) if stat=='COUNT_KNOWN' else value(s,col in MONEY)
    sums=g[SUM_FIELDS].sum(min_count=1)
    for col in SUM_FIELDS:output['bureau__'+base_name(col)+'_SUM']=value(sums[col],col in MONEY)
    for col in CATEGORICAL:
        known=g[col].count();nunique=g[col].nunique(dropna=True)
        pairs=a.dropna(subset=[col]).groupby(['SK_ID_CURR',col],sort=False,observed=True).size().rename('frequency').reset_index()
        if len(pairs):
            winner=pairs.sort_values(['SK_ID_CURR','frequency',col],ascending=[True,False,True],kind='mergesort').drop_duplicates('SK_ID_CURR').set_index('SK_ID_CURR')
            modes=winner[col].reindex(index).astype(pd.StringDtype(storage='python'))
            share=winner.frequency.div(known)
        else:
            modes=pd.Series(pd.NA,index=index,dtype='string');share=pd.Series(dtype=float)
        output['bureau__'+col+'_MODE']=modes
        output['bureau__'+col+'_NUNIQUE']=count(nunique)
        output['bureau__'+col+'_MISSING_COUNT']=count(size-known)
        output['bureau__'+col+'_MODE_SHARE']=value(share)
    status_counts={}
    for key,text in STATUS.items():
        status_counts[key]=a.assign(indicator=a.CREDIT_ACTIVE.eq(text).fillna(False).astype('int64')).groupby('SK_ID_CURR',sort=False).indicator.sum()
        output['bureau__'+key+'_COUNT']=count(status_counts[key])
    ratio_quality={}
    for name,(numerator,denominator) in RATIOS.items():
        num=a[numerator].to_numpy(dtype=float);den=a[denominator].to_numpy(dtype=float)
        valid=np.isfinite(num)&np.isfinite(den)&(den>0)
        ratio=np.full(len(a),np.nan);np.divide(num,den,out=ratio,where=valid)
        rg=pd.DataFrame({'SK_ID_CURR':a.SK_ID_CURR.to_numpy(),'ratio':ratio}).groupby('SK_ID_CURR',sort=False).ratio
        for stat,op in operation.items():
            result=getattr(rg,op)()
            output['bureau__'+name+'_'+stat]=count(result) if stat=='COUNT_KNOWN' else value(result)
        ratio_quality[name]={'records_with_defined_ratio':int(valid.sum()),'denominator_nonpositive':int((np.isfinite(den)&(den<=0)).sum()),'denominator_missing':int(np.isnan(den).sum()),'numerator_missing':int(np.isnan(num).sum())}
    positive=a.CREDIT_DAY_OVERDUE.gt(0).astype('int64').groupby(a.SK_ID_CURR,sort=False).sum()
    output['bureau__PAST_DUE_COUNT']=count(positive)
    output['bureau__ACTIVE_SHARE_AMONG_KNOWN']=value(status_counts['ACTIVE'].div(g.CREDIT_ACTIVE.count().replace(0,np.nan)))
    output['bureau__PAST_DUE_SHARE_AMONG_KNOWN']=value(positive.div(g.CREDIT_DAY_OVERDUE.count().replace(0,np.nan)))
    result=pd.DataFrame(output,index=index).reset_index(drop=True)
    catalog=specs();assert list(result)==[s['feature'] for s in catalog]
    check_predictor_schema(list(result))
    for s in catalog:result[s['feature']]=result[s['feature']].astype(pd.StringDtype(storage='python') if s['output_dtype']=='string' else s['output_dtype'])
    detail={'raw_bureau_rows':len(frame),'late_update_rows':int(frame.DAYS_CREDIT_UPDATE.gt(0).sum()),'eligible_bureau_rows_all':int(np.asarray(permission).sum()),'eligible_bureau_rows_matching_root':len(a),'root_applications':len(index),'applications_with_eligible_bureau':int(size.size),'applications_without_eligible_bureau':int(len(index)-size.size),'mixed_currency_applications':int(currency_n.gt(1).sum()),'missing_currency_applications':int(currency_known.lt(size).sum()),'monetary_summaries_defined_applications':int(money_ok.sum()),'positive_planned_end_dates_retained':int(a.DAYS_CREDIT_ENDDATE.gt(0).sum()),'invalid_actual_positive_dates':0,'ratio_quality':ratio_quality}
    return result,detail


def read_frozen_table(folder,filename,schema_key):
    folder=Path(folder)
    manifest=json.loads((folder/'freeze_manifest.json').read_text(encoding='utf-8'))
    if digest(folder/'feature_schema.json')!=manifest['artifacts']['feature_schema.json']['sha256']:raise ProtocolViolation('Feature schema hash mismatch')
    schema=json.loads((folder/'feature_schema.json').read_text(encoding='utf-8'))
    if digest(folder/filename)!=manifest['artifacts'][filename]['sha256']:raise ProtocolViolation('Feature file hash mismatch')
    types=schema[schema_key+'_dtypes'];order=schema[schema_key+'_order']
    dtype={c:pd.StringDtype(storage='python') if t=='string' else t for c,t in types.items()}
    result=pd.read_csv(folder/filename,dtype=dtype,keep_default_na=False,na_values=[''],float_precision='round_trip')
    if list(result)!=order or len(result)!=schema['rows']:raise ProtocolViolation('Frozen table schema mismatch')
    check_predictor_schema(list(result));return result
