"""Label-free monthly single-source features; zero-month values never propagate."""
from pathlib import Path
import sys,hashlib,json,gc
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'stage2'))
import numpy as np
import pandas as pd
from protocol_guards import ProtocolViolation,check_predictor_schema,check_ablation_dependencies

SOURCES=['bureau_balance','POS_CASH_balance','credit_card_balance']
RAW=ROOT/'data/raw'
BB=['SK_ID_BUREAU','MONTHS_BALANCE','STATUS']
POS=['SK_ID_PREV','SK_ID_CURR','MONTHS_BALANCE','CNT_INSTALMENT','CNT_INSTALMENT_FUTURE','NAME_CONTRACT_STATUS','SK_DPD','SK_DPD_DEF']
CC=['SK_ID_PREV','SK_ID_CURR','MONTHS_BALANCE','AMT_BALANCE','AMT_CREDIT_LIMIT_ACTUAL','AMT_DRAWINGS_ATM_CURRENT','AMT_DRAWINGS_CURRENT','AMT_DRAWINGS_OTHER_CURRENT','AMT_DRAWINGS_POS_CURRENT','AMT_INST_MIN_REGULARITY','AMT_PAYMENT_CURRENT','AMT_PAYMENT_TOTAL_CURRENT','AMT_RECEIVABLE_PRINCIPAL','AMT_RECIVABLE','AMT_TOTAL_RECEIVABLE','CNT_DRAWINGS_ATM_CURRENT','CNT_DRAWINGS_CURRENT','CNT_DRAWINGS_OTHER_CURRENT','CNT_DRAWINGS_POS_CURRENT','CNT_INSTALMENT_MATURE_CUM','NAME_CONTRACT_STATUS','SK_DPD','SK_DPD_DEF']
STATS={'COUNT_KNOWN':'count','MIN':'min','MAX':'max','MEAN':'mean','STD':'std'}
RATIOS={'BALANCE_TO_LIMIT':('AMT_BALANCE','AMT_CREDIT_LIMIT_ACTUAL'),'DRAWINGS_TO_LIMIT':('AMT_DRAWINGS_CURRENT','AMT_CREDIT_LIMIT_ACTUAL'),'RECORD_PAYMENT_TO_MINIMUM':('AMT_PAYMENT_CURRENT','AMT_INST_MIN_REGULARITY')}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def dump(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def raw_columns(source):return {'bureau_balance':BB,'POS_CASH_balance':POS,'credit_card_balance':CC}[source]
def columns(source):return ['SK_ID_CURR']+BB if source=='bureau_balance' else raw_columns(source)
def prefix(source):return {'bureau_balance':'bb__','POS_CASH_balance':'pos__','credit_card_balance':'cc__'}[source]
def key(source):return 'SK_ID_BUREAU' if source=='bureau_balance' else 'SK_ID_PREV'
def category(source):return 'STATUS' if source=='bureau_balance' else 'NAME_CONTRACT_STATUS'
def numeric_columns(source):return [c for c in raw_columns(source) if c not in ['SK_ID_CURR',key(source),'MONTHS_BALANCE',category(source)]]
def numeric_name(col):return 'PLANNED_'+col if col in ['CNT_INSTALMENT','CNT_INSTALMENT_FUTURE'] else col


def specs(source):
    if source not in SOURCES:raise ProtocolViolation('Unknown monthly source')
    result=[];pre=prefix(source);cat=category(source)
    def add(name,cols,op,dtype='float64',empty='missing',role='negative_month_snapshot'):
        result.append({'feature':pre+name,'source_table':source,'prediction_value_columns':cols,'transformation':op,
            'output_dtype':dtype,'empty_value':empty,'time_role':role,'history_source_dependencies':[source],
            'join_dependencies':['bureau:SK_ID_BUREAU,SK_ID_CURR (ID only)'] if source=='bureau_balance' else [],
            'time_filter':'MONTHS_BALANCE == 0; Boolean only' if name=='HAS_MONTH0_RECORD' else 'finite MONTHS_BALANCE < 0',
            'uses_TARGET':False,'uses_evaluation_coverage':False,'learned_state':None})
    def stats(name,cols,op,role='negative_month_snapshot'):
        for stat in STATS:add(name+'_'+stat,cols,op+' then '+stat.lower()+'; sample std ddof=1','int64' if stat=='COUNT_KNOWN' else 'float64','0' if stat=='COUNT_KNOWN' else 'missing',role)
    add('RECORD_COUNT',[],'number of eligible negative-month source rows','int64','0')
    add('HAS_RECORD',[],'uint8(negative-month record count>0)','uint8','0')
    add('CONTRACT_COUNT',[],'distinct negative-month contract ID equality classes; no ID magnitude','int64','0')
    add('OBSERVED_MONTH_COUNT',['MONTHS_BALANCE'],'distinct negative month coordinates across contracts; not span/recency','int64','0')
    add('HAS_MONTH0_RECORD',['MONTHS_BALANCE'],'one Boolean per application; no zero-month business value or row count','uint8','0','month0_presence_marker_only')
    add('CONTRACT_MONTH_KEY_COUNT',['MONTHS_BALANCE'],'distinct (application,contract,negative-month) keys','int64','0')
    add('REPEATED_CONTRACT_MONTH_ROW_COUNT',['MONTHS_BALANCE'],'negative-month row count minus distinct contract-month keys; no deduplication','int64','0')
    for col in numeric_columns(source):stats(numeric_name(col),[col],'record-weighted full negative-month history', 'planned_snapshot_count' if col in ['CNT_INSTALMENT','CNT_INSTALMENT_FUTURE'] else 'negative_month_snapshot')
    add(cat+'_MODE',[cat],'within-application negative-month string mode; lexical tie break','string')
    add(cat+'_NUNIQUE',[cat],'distinct nonmissing negative-month status values','int64','0')
    add(cat+'_MISSING_COUNT',[cat],'negative-month rows with missing status','int64','0')
    add(cat+'_MODE_SHARE',[cat],'modal count / nonmissing negative-month status count')
    if source=='bureau_balance':
        for status in ['0','1','2','3','4','5','C','X']:
            add('STATUS_'+status+'_COUNT',[cat],'count literal status '+status,'int64','0')
            add('STATUS_'+status+'_SHARE',[cat],'literal status count / nonmissing status count')
        add('KNOWN_NUMERIC_STATUS_COUNT',[cat],'count status in fixed set 0..5; C/X excluded','int64','0')
        add('DELINQUENT_RECORD_COUNT',[cat],'count status in fixed set 1..5; no imputation of C/X','int64','0')
        add('DELINQUENT_SHARE_KNOWN_NUMERIC',[cat],'count status 1..5 / count status 0..5; unknown denominator -> missing')
    else:
        for col in ['SK_DPD','SK_DPD_DEF']:
            add(col+'_POSITIVE_COUNT',[col],'count known value > 0','int64','0')
            add(col+'_POSITIVE_SHARE_KNOWN',[col],'positive count / known value count')
        for status in ['Active','Completed']:
            add('STATUS_'+status.upper()+'_COUNT',[cat],'count literal status '+status,'int64','0')
            add('STATUS_'+status.upper()+'_SHARE',[cat],'literal status count / nonmissing status count')
        if source=='credit_card_balance':
            for name,pair in RATIOS.items():stats(name,list(pair),'same-snapshot finite numerator / positive finite denominator; not settlement/compliance','same_snapshot_dimensionless_ratio')
    assert len(result)=={'bureau_balance':30,'POS_CASH_balance':39,'credit_card_balance':129}[source]
    return result


def validate_bridge(bridge):
    if list(bridge)!=['SK_ID_BUREAU','SK_ID_CURR']:raise ProtocolViolation('Bridge must contain two IDs only')
    if bridge.isna().any().any() or not bridge.SK_ID_BUREAU.is_unique:raise ProtocolViolation('Nonunique/missing bureau bridge key')
    return bridge.set_index('SK_ID_BUREAU').SK_ID_CURR


def load_source(source,root_ids):
    if source not in SOURCES:raise ProtocolViolation('Unknown monthly source')
    masks=np.load(ROOT/'stage2/source_row_permissions.npz',allow_pickle=False)
    negative_saved=masks[source+'__value_record'];zero_saved=masks[source+'__month0_marker_only']
    owner=validate_bridge(pd.read_csv(RAW/'bureau.csv',usecols=['SK_ID_BUREAU','SK_ID_CURR'])[['SK_ID_BUREAU','SK_ID_CURR']]) if source=='bureau_balance' else None
    cat=category(source);parts=[];offset=0
    meta={'raw_rows':0,'retained_root_records':0,'negative_month_root_records':0,'month0_root_records':0,'future_month_records_all':0,'unknown_month_records_all':0,'unmatched_bridge_records':0}
    for chunk in pd.read_csv(RAW/(source+'.csv'),chunksize=500000,keep_default_na=False,na_values=[''],float_precision='round_trip',dtype={cat:pd.StringDtype(storage='python')}):
        if list(chunk)!=raw_columns(source):raise ProtocolViolation('Unexpected source fields')
        if chunk[key(source)].isna().any():raise ProtocolViolation('Missing monthly parent key')
        month=chunk.MONTHS_BALANCE.to_numpy(dtype=float);finite=np.isfinite(month);negative=finite&(month<0);zero=finite&(month==0)
        sl=slice(offset,offset+len(chunk));offset+=len(chunk)
        np.testing.assert_array_equal(negative,negative_saved[sl]);np.testing.assert_array_equal(zero,zero_saved[sl])
        meta['future_month_records_all']+=int((finite&(month>0)).sum());meta['unknown_month_records_all']+=int((~finite).sum())
        if source=='bureau_balance':
            mapped=chunk.SK_ID_BUREAU.map(owner)
            meta['unmatched_bridge_records']+=int(mapped.isna().sum())
            # Unmapped raw child rows cannot be assigned to any root application.
            # Keep an explicit audit count; never impute or borrow a parent owner.
            chunk.insert(0,'SK_ID_CURR',mapped.to_numpy())
        elif chunk.SK_ID_CURR.isna().any():raise ProtocolViolation('Missing application owner')
        keep=(negative|zero)&chunk.SK_ID_CURR.isin(root_ids).to_numpy()
        take=chunk.loc[keep].copy();take.MONTHS_BALANCE=take.MONTHS_BALANCE.astype('int16');take.SK_ID_CURR=take.SK_ID_CURR.astype('int64')
        parts.append(take);meta['raw_rows']+=len(chunk);meta['retained_root_records']+=len(take)
        meta['negative_month_root_records']+=int((keep&negative).sum());meta['month0_root_records']+=int((keep&zero).sum())
    if offset!=len(negative_saved) or offset!=len(zero_saved):raise ProtocolViolation('Frozen mask length mismatch')
    result=pd.concat(parts,ignore_index=True);del parts,owner;gc.collect()
    links=result[['SK_ID_CURR',key(source)]].drop_duplicates()
    if not links[key(source)].is_unique:raise ProtocolViolation('Monthly contract has conflicting owners')
    return result,meta


def safe_ratio(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);out=np.full(len(a),np.nan)
    np.divide(a,b,out=out,where=np.isfinite(a)&np.isfinite(b)&(b>0));return out


def aggregate(source,frame,root_ids,y=None):
    if y is not None:raise ProtocolViolation('Labels are forbidden in feature construction')
    if source not in SOURCES or list(frame)!=columns(source):raise ProtocolViolation('Unexpected source field or other history input')
    ids=np.asarray(root_ids)
    if len(np.unique(ids))!=len(ids):raise ProtocolViolation('Duplicate root application key')
    if frame[['SK_ID_CURR',key(source)]].isna().any().any():raise ProtocolViolation('Missing source key')
    if not frame.SK_ID_CURR.isin(ids).all():raise ProtocolViolation('Source outside declared roots')
    month=frame.MONTHS_BALANCE.to_numpy(dtype=float)
    if not (np.isfinite(month)&(month<=0)&(month==np.floor(month))).all():raise ProtocolViolation('Future/unknown/noninteger monthly timestamp')
    links=frame[['SK_ID_CURR',key(source)]].drop_duplicates()
    if not links[key(source)].is_unique:raise ProtocolViolation('Contract-owner conflict')
    a=frame.loc[frame.MONTHS_BALANCE.lt(0)];cat=category(source);pre=prefix(source)
    g=a.groupby('SK_ID_CURR',sort=False,observed=True);index=pd.Index(ids,name='SK_ID_CURR');size=g.size();out={}
    def put(name,series,count=False,text=False):
        v=series.reindex(index,fill_value=0 if count else None)
        out[pre+name]=v.astype(pd.StringDtype(storage='python') if text else ('int64' if count else 'float64'))
    def stats(name,series):
        groups=series.groupby(a.SK_ID_CURR,sort=False)
        for stat,fn in STATS.items():put(name+'_'+stat,getattr(groups,fn)(),stat=='COUNT_KNOWN')
    put('RECORD_COUNT',size,True);out[pre+'HAS_RECORD']=size.reindex(index,fill_value=0).gt(0).astype('uint8')
    put('CONTRACT_COUNT',g[key(source)].nunique(),True);put('OBSERVED_MONTH_COUNT',g.MONTHS_BALANCE.nunique(),True)
    zero=frame.loc[frame.MONTHS_BALANCE.eq(0)].groupby('SK_ID_CURR',sort=False).size()
    out[pre+'HAS_MONTH0_RECORD']=zero.reindex(index,fill_value=0).gt(0).astype('uint8')
    count=a[['SK_ID_CURR',key(source),'MONTHS_BALANCE']].drop_duplicates().groupby('SK_ID_CURR',sort=False).size()
    put('CONTRACT_MONTH_KEY_COUNT',count,True);put('REPEATED_CONTRACT_MONTH_ROW_COUNT',size-count,True)
    for col in numeric_columns(source):
        if np.isinf(a[col].to_numpy(dtype=float)).any():raise ProtocolViolation('Infinite monthly source value')
        stats(numeric_name(col),a[col])
    known=g[cat].count();frequency=a.dropna(subset=[cat]).groupby(['SK_ID_CURR',cat],sort=False,observed=True).size().rename('frequency').reset_index()
    winner=frequency.sort_values(['SK_ID_CURR','frequency',cat],ascending=[True,False,True],kind='mergesort').drop_duplicates('SK_ID_CURR').set_index('SK_ID_CURR')
    put(cat+'_MODE',winner[cat],text=True);put(cat+'_NUNIQUE',g[cat].nunique(dropna=True),True);put(cat+'_MISSING_COUNT',size-known,True);put(cat+'_MODE_SHARE',winner.frequency.div(known.replace(0,np.nan)))
    def flag_count(flag):return flag.fillna(False).astype('int64').groupby(a.SK_ID_CURR,sort=False).sum()
    if source=='bureau_balance':
        for status in ['0','1','2','3','4','5','C','X']:
            ct=flag_count(a[cat].eq(status));put('STATUS_'+status+'_COUNT',ct,True);put('STATUS_'+status+'_SHARE',ct.div(known.replace(0,np.nan)))
        kn=flag_count(a[cat].isin(['0','1','2','3','4','5']));dp=flag_count(a[cat].isin(['1','2','3','4','5']))
        put('KNOWN_NUMERIC_STATUS_COUNT',kn,True);put('DELINQUENT_RECORD_COUNT',dp,True);put('DELINQUENT_SHARE_KNOWN_NUMERIC',dp.div(kn.replace(0,np.nan)))
    else:
        for col in ['SK_DPD','SK_DPD_DEF']:
            ct=flag_count(a[col].gt(0));put(col+'_POSITIVE_COUNT',ct,True);put(col+'_POSITIVE_SHARE_KNOWN',ct.div(g[col].count().replace(0,np.nan)))
        for status in ['Active','Completed']:
            ct=flag_count(a[cat].eq(status));put('STATUS_'+status.upper()+'_COUNT',ct,True);put('STATUS_'+status.upper()+'_SHARE',ct.div(known.replace(0,np.nan)))
        if source=='credit_card_balance':
            for name,(num,den) in RATIOS.items():stats(name,pd.Series(safe_ratio(a[num],a[den]),index=a.index))
    result=pd.DataFrame(out,index=index).reset_index(drop=True)
    definitions=specs(source)
    if list(result)!=[d['feature'] for d in definitions]:raise ProtocolViolation('Unregistered feature')
    for d in definitions:result[d['feature']]=result[d['feature']].astype(pd.StringDtype(storage='python') if d['output_dtype']=='string' else d['output_dtype'])
    check_predictor_schema(list(result));check_ablation_dependencies([source],[source])
    if np.isinf(result.select_dtypes(include='number').to_numpy(dtype=float)).any():raise ProtocolViolation('Infinite derived feature')
    return result


def load_table(folder):
    folder=Path(folder);manifest=json.loads((folder/'freeze_manifest.json').read_text(encoding='utf-8'))
    if manifest['verification_status']!='passed':raise ProtocolViolation('Unverified source')
    for name in ['combined_features.csv.gz','feature_schema.json']:
        if digest(folder/name)!=manifest['artifacts'][name]['sha256']:raise ProtocolViolation('Frozen feature changed')
    schema=json.loads((folder/'feature_schema.json').read_text(encoding='utf-8'))
    types={c:pd.StringDtype(storage='python') if t=='string' else t for c,t in schema['dtypes'].items()}
    x=pd.read_csv(folder/'combined_features.csv.gz',dtype=types,keep_default_na=False,na_values=[''],float_precision='round_trip')
    if list(x)!=schema['feature_order'] or len(x)!=schema['rows']:raise ProtocolViolation('Frozen schema mismatch')
    check_predictor_schema(list(x));return x
