"""Independent, label-free source blocks for previous applications and payments."""
from pathlib import Path
import sys,hashlib,json,gc
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'stage2'))
import numpy as np
import pandas as pd
from protocol_guards import ProtocolViolation,check_predictor_schema

SOURCES=['previous_application','installments_payments']
PREV_CAT=['NAME_CONTRACT_TYPE','WEEKDAY_APPR_PROCESS_START','FLAG_LAST_APPL_PER_CONTRACT','NAME_CASH_LOAN_PURPOSE','NAME_CONTRACT_STATUS','NAME_PAYMENT_TYPE','CODE_REJECT_REASON','NAME_TYPE_SUITE','NAME_CLIENT_TYPE','NAME_GOODS_CATEGORY','NAME_PORTFOLIO','NAME_PRODUCT_TYPE','CHANNEL_TYPE','NAME_SELLER_INDUSTRY','NAME_YIELD_GROUP','PRODUCT_COMBINATION']
PREV_COLS=['SK_ID_PREV','SK_ID_CURR','NAME_CONTRACT_TYPE','AMT_ANNUITY','AMT_APPLICATION','AMT_CREDIT','AMT_DOWN_PAYMENT','AMT_GOODS_PRICE','WEEKDAY_APPR_PROCESS_START','HOUR_APPR_PROCESS_START','FLAG_LAST_APPL_PER_CONTRACT','NFLAG_LAST_APPL_IN_DAY','RATE_DOWN_PAYMENT','RATE_INTEREST_PRIMARY','RATE_INTEREST_PRIVILEGED','NAME_CASH_LOAN_PURPOSE','NAME_CONTRACT_STATUS','DAYS_DECISION','NAME_PAYMENT_TYPE','CODE_REJECT_REASON','NAME_TYPE_SUITE','NAME_CLIENT_TYPE','NAME_GOODS_CATEGORY','NAME_PORTFOLIO','NAME_PRODUCT_TYPE','CHANNEL_TYPE','SELLERPLACE_AREA','NAME_SELLER_INDUSTRY','CNT_PAYMENT','NAME_YIELD_GROUP','PRODUCT_COMBINATION','DAYS_FIRST_DRAWING','DAYS_FIRST_DUE','DAYS_LAST_DUE_1ST_VERSION','DAYS_LAST_DUE','DAYS_TERMINATION','NFLAG_INSURED_ON_APPROVAL']
INST_COLS=['SK_ID_PREV','SK_ID_CURR','NUM_INSTALMENT_VERSION','NUM_INSTALMENT_NUMBER','DAYS_INSTALMENT','DAYS_ENTRY_PAYMENT','AMT_INSTALMENT','AMT_PAYMENT']
PREV_NUM=[c for c in PREV_COLS if c not in PREV_CAT and not c.startswith('SK_ID_')]
PLAN_PREV=['DAYS_FIRST_DUE','DAYS_LAST_DUE_1ST_VERSION','DAYS_LAST_DUE','DAYS_TERMINATION']
STATUS={'APPROVED':'Approved','REFUSED':'Refused','CANCELED':'Canceled','UNUSED_OFFER':'Unused offer'}
P_RATIOS={'CREDIT_TO_APPLICATION':('AMT_CREDIT','AMT_APPLICATION'),'ANNUITY_TO_CREDIT':('AMT_ANNUITY','AMT_CREDIT'),'DOWNPAYMENT_TO_GOODS':('AMT_DOWN_PAYMENT','AMT_GOODS_PRICE')}
STATS={'COUNT_KNOWN':'count','MIN':'min','MAX':'max','MEAN':'mean','STD':'std'}
INST_KEYS=['SK_ID_CURR','SK_ID_PREV','NUM_INSTALMENT_VERSION','NUM_INSTALMENT_NUMBER','DAYS_INSTALMENT']


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def dump(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def prefix(source):return 'prev__' if source=='previous_application' else 'inst__'


def p_name(col):
    if col in PLAN_PREV:return 'PLANNED_'+col
    if col=='DAYS_FIRST_DRAWING':return 'OBSERVED_FIRST_DRAWING_DAY'
    if col=='DAYS_DECISION':return 'PAST_DECISION_DAY'
    return col


def specs(source):
    result=[];pre=prefix(source)
    def add(name,cols,op,dtype='float64',empty='missing',role='as_of_source_snapshot'):
        result.append({'feature':pre+name,'source_table':source,'prediction_value_columns':cols,'transformation':op,'output_dtype':dtype,'empty_value':empty,'time_role':role,'history_source_dependencies':[source],'join_dependencies':[],'uses_TARGET':False,'uses_evaluation_coverage':False,'learned_state':None})
    def stats(name,cols,op,role='as_of_source_snapshot'):
        for stat in STATS:add(name+'_'+stat,cols,op+' then '+stat.lower()+'; sample std ddof=1','int64' if stat=='COUNT_KNOWN' else 'float64','0' if stat=='COUNT_KNOWN' else 'missing',role)
    add('RECORD_COUNT',[],'count eligible source records','int64','0');add('HAS_RECORD',[],'uint8(eligible record count>0)','uint8','0')
    if source=='previous_application':
        for c in PREV_NUM:stats(p_name(c),[c],'all-history source-value summary','planned_only' if c in PLAN_PREV else ('observed_past_or_t0' if c in ['DAYS_DECISION','DAYS_FIRST_DRAWING'] else 'as_of_source_snapshot'))
        for c in PREV_CAT:
            add(c+'_MODE',[c],'within-application mode; lexical tie break','string')
            add(c+'_NUNIQUE',[c],'within-application distinct nonmissing values','int64','0')
            add(c+'_MISSING_COUNT',[c],'missing source records','int64','0')
            add(c+'_MODE_SHARE',[c],'modal nonmissing count / nonmissing count')
        for name,value in STATUS.items():
            add(name+'_COUNT',['NAME_CONTRACT_STATUS'],'count literal status '+value,'int64','0')
            add(name+'_SHARE',['NAME_CONTRACT_STATUS'],'literal status count / nonmissing status count')
        for name,(a,b) in P_RATIOS.items():stats(name,[a,b],'same-record ratio, finite numerator and positive finite denominator','dimensionless_ratio')
    else:
        add('CONTRACT_COUNT',[],'distinct SK_ID_PREV equality classes; ID magnitude never a predictor','int64','0')
        add('VERSIONED_SCHEDULE_KEY_COUNT',['NUM_INSTALMENT_VERSION','NUM_INSTALMENT_NUMBER','DAYS_INSTALMENT'],'distinct (contract,version,number,planned date), not independent obligations','int64','0','planned_schedule_observation')
        add('REPEATED_SCHEDULE_ROW_COUNT',[],'record count minus distinct versioned schedule keys; not duplicate-payment count','int64','0')
        add('ACTUAL_OBSERVED_RECORD_COUNT',['DAYS_ENTRY_PAYMENT','AMT_PAYMENT'],'actual date<=0 and known amount','int64','0','observed_payment_record')
        add('ACTUAL_UNKNOWN_RECORD_COUNT',['DAYS_ENTRY_PAYMENT','AMT_PAYMENT'],'eligible record count minus observed actual count; not unpaid count','int64','0')
        for name,col,role in [('INSTALMENT_NUMBER','NUM_INSTALMENT_NUMBER','within_contract_ordinal'),('PLANNED_DUE_DAY','DAYS_INSTALMENT','planned_only'),('OBSERVED_PAYMENT_DAY','DAYS_ENTRY_PAYMENT','observed_payment_record'),('RECORD_PLANNED_AMOUNT','AMT_INSTALMENT','planned_amount_record_weighted'),('OBSERVED_RECORD_PAYMENT_AMOUNT','AMT_PAYMENT','observed_payment_record')]:stats(name,[col],name+' source observation summary',role)
        for name,cols in [('OBSERVED_PAYMENT_DELAY',['DAYS_ENTRY_PAYMENT','DAYS_INSTALMENT']),('OBSERVED_POSITIVE_DELAY',['DAYS_ENTRY_PAYMENT','DAYS_INSTALMENT']),('OBSERVED_EARLY_DAYS',['DAYS_ENTRY_PAYMENT','DAYS_INSTALMENT']),('RECORD_PAYMENT_TO_PLANNED',['AMT_PAYMENT','AMT_INSTALMENT','DAYS_ENTRY_PAYMENT'])]:stats(name,cols,'observed record timing or ratio, never whole-installment settlement','observed_record_relative_to_contract_plan')
        for name in ['LATE','EARLY','ON_DUE_DATE']:
            add('OBSERVED_'+name+'_RECORD_COUNT',['DAYS_ENTRY_PAYMENT','DAYS_INSTALMENT'],'count observed payment records satisfying timing predicate','int64','0','observed_record_relative_to_contract_plan')
            add('OBSERVED_'+name+'_SHARE',['DAYS_ENTRY_PAYMENT','DAYS_INSTALMENT'],'timing count / known timing record count',role='observed_record_relative_to_contract_plan')
        add('DELAY_UNKNOWN_RECORD_COUNT',['DAYS_ENTRY_PAYMENT','DAYS_INSTALMENT'],'records without defined observed delay; not unpaid','int64','0')
        add('VERSION_NUNIQUE',['NUM_INSTALMENT_VERSION'],'distinct nonmissing schedule version codes','int64','0')
        add('VERSION_ZERO_RECORD_COUNT',['NUM_INSTALMENT_VERSION'],'count source version=0 (credit-card calendar code)','int64','0')
        add('VERSION_ZERO_SHARE',['NUM_INSTALMENT_VERSION'],'version=0 records / known-version records')
    assert len(result)==(184 if source=='previous_application' else 62)
    return result


def safe_ratio(numerator,denominator):
    a=np.asarray(numerator,dtype=float);b=np.asarray(denominator,dtype=float);v=np.full(len(a),np.nan)
    np.divide(a,b,out=v,where=np.isfinite(a)&np.isfinite(b)&(b>0));return v


def load_source(source,root_ids):
    data=ROOT/'data/raw';maskfile=np.load(ROOT/'stage2/source_row_permissions.npz',allow_pickle=False)
    if source=='previous_application':
        saved=maskfile['previous_application__decision_at_or_before_t0'];saved_actual=None
    else:
        saved=maskfile['installments_payments__past_or_current_scheduled_due'];saved_actual=maskfile['installments_payments__actual_payment_observed']
    expected=PREV_COLS if source=='previous_application' else INST_COLS
    parts=[];offset=0;meta={'raw_rows':0,'retained_root_records':0,'actual_unknown_records':0,'future_actual_records':0}
    for chunk in pd.read_csv(data/(source+'.csv'),chunksize=500_000,keep_default_na=False,na_values=[''],float_precision='round_trip'):
        if list(chunk)!=expected or chunk[['SK_ID_CURR','SK_ID_PREV']].isna().any().any():raise ProtocolViolation('Invalid source schema or keys')
        sl=slice(offset,offset+len(chunk));offset+=len(chunk)
        if source=='previous_application':
            allowed=chunk.DAYS_DECISION.notna()&chunk.DAYS_DECISION.le(0)&chunk.DAYS_DECISION.ne(365243)
            np.testing.assert_array_equal(allowed,saved[sl])
        else:
            scheduled=chunk.DAYS_INSTALMENT.notna()&chunk.DAYS_INSTALMENT.le(0)&chunk.DAYS_INSTALMENT.ne(365243)
            actual=chunk.DAYS_ENTRY_PAYMENT.notna()&chunk.DAYS_ENTRY_PAYMENT.le(0)&chunk.DAYS_ENTRY_PAYMENT.ne(365243)&chunk.AMT_PAYMENT.notna()
            np.testing.assert_array_equal(scheduled,saved[sl]);np.testing.assert_array_equal(actual,saved_actual[sl])
            allowed=scheduled|actual
        keep=allowed&chunk.SK_ID_CURR.isin(root_ids)
        take=chunk.loc[keep].copy()
        if source=='installments_payments':
            take['_actual_observed']=actual.loc[keep].to_numpy();meta['actual_unknown_records']+=int((~actual&keep).sum())
            meta['future_actual_records']+=int((chunk.DAYS_ENTRY_PAYMENT.gt(0)&keep).sum())
        parts.append(take);meta['raw_rows']+=len(chunk);meta['retained_root_records']+=len(take)
    if offset!=len(saved):raise ProtocolViolation('Raw-row mask size mismatch')
    result=pd.concat(parts,ignore_index=True);del parts;gc.collect()
    if source=='previous_application':
        if not result.SK_ID_PREV.is_unique:raise ProtocolViolation('Nonunique previous application key')
        for c in PREV_CAT:result[c]=result[c].astype(pd.StringDtype(storage='python'))
        for c in [c for c in PREV_NUM if c.startswith('DAYS_')]:result[c]=result[c].mask(result[c].eq(365243))
        if result.DAYS_FIRST_DRAWING.gt(0).any():raise ProtocolViolation('Future actual disbursement date')
    return result,meta


def aggregate(source,a,root_ids,y=None):
    if y is not None:raise ProtocolViolation('No labels in source feature construction')
    expected=PREV_COLS if source=='previous_application' else INST_COLS+['_actual_observed']
    if list(a)!=expected:raise ProtocolViolation('Unexpected source fields, label or other history source')
    if len(np.unique(root_ids))!=len(root_ids):raise ProtocolViolation('Duplicate root IDs')
    if a[['SK_ID_CURR','SK_ID_PREV']].isna().any().any():raise ProtocolViolation('Missing source key')
    if source=='previous_application':
        if not a.SK_ID_PREV.is_unique:raise ProtocolViolation('Duplicate previous application key')
        if (a.DAYS_DECISION.isna()|a.DAYS_DECISION.gt(0)|a.DAYS_DECISION.eq(365243)).any():raise ProtocolViolation('Invalid past decision')
        if a.DAYS_FIRST_DRAWING.gt(0).any():raise ProtocolViolation('Unprepared or future actual drawing')
    else:
        known=a.DAYS_ENTRY_PAYMENT.notna()&a.DAYS_ENTRY_PAYMENT.le(0)&a.DAYS_ENTRY_PAYMENT.ne(365243)&a.AMT_PAYMENT.notna()
        if not np.array_equal(known,a['_actual_observed']):raise ProtocolViolation('Actual-payment mask inconsistent with raw time/amount')
    g=a.groupby('SK_ID_CURR',sort=False,observed=True);index=pd.Index(root_ids,name='SK_ID_CURR');size=g.size();out={};pre=prefix(source)
    def put(name,series,count=False,text=False):
        v=series.reindex(index,fill_value=0 if count else None)
        out[pre+name]=v.astype(pd.StringDtype(storage='python') if text else ('int64' if count else 'float64'))
    def stats(name,series):
        groups=series.groupby(a.SK_ID_CURR,sort=False)
        for stat,fn in STATS.items():put(name+'_'+stat,getattr(groups,fn)(),stat=='COUNT_KNOWN')
    put('RECORD_COUNT',size,True);out[pre+'HAS_RECORD']=size.reindex(index,fill_value=0).gt(0).astype('uint8')
    if source=='previous_application':
        for col in PREV_NUM:stats(p_name(col),a[col])
        for col in PREV_CAT:
            known=g[col].count();frequency=a.dropna(subset=[col]).groupby(['SK_ID_CURR',col],sort=False,observed=True).size().rename('frequency').reset_index()
            winner=frequency.sort_values(['SK_ID_CURR','frequency',col],ascending=[True,False,True],kind='mergesort').drop_duplicates('SK_ID_CURR').set_index('SK_ID_CURR')
            put(col+'_MODE',winner[col],text=True);put(col+'_NUNIQUE',g[col].nunique(dropna=True),True);put(col+'_MISSING_COUNT',size-known,True);put(col+'_MODE_SHARE',winner.frequency.div(known.replace(0,np.nan)))
        for name,value in STATUS.items():
            count=a.NAME_CONTRACT_STATUS.eq(value).fillna(False).astype('int64').groupby(a.SK_ID_CURR).sum()
            put(name+'_COUNT',count,True);put(name+'_SHARE',count.div(g.NAME_CONTRACT_STATUS.count().replace(0,np.nan)))
        for name,(num,den) in P_RATIOS.items():stats(name,pd.Series(safe_ratio(a[num],a[den]),index=a.index))
    else:
        actual=a['_actual_observed'].to_numpy(dtype=bool)
        put('CONTRACT_COUNT',g.SK_ID_PREV.nunique(),True)
        keycount=a.drop_duplicates(INST_KEYS).groupby('SK_ID_CURR').size();put('VERSIONED_SCHEDULE_KEY_COUNT',keycount,True);put('REPEATED_SCHEDULE_ROW_COUNT',size-keycount,True)
        actual_count=a['_actual_observed'].astype('int64').groupby(a.SK_ID_CURR).sum();put('ACTUAL_OBSERVED_RECORD_COUNT',actual_count,True);put('ACTUAL_UNKNOWN_RECORD_COUNT',size-actual_count,True)
        fields={'INSTALMENT_NUMBER':a.NUM_INSTALMENT_NUMBER,'PLANNED_DUE_DAY':a.DAYS_INSTALMENT.mask(a.DAYS_INSTALMENT.eq(365243)),'OBSERVED_PAYMENT_DAY':a.DAYS_ENTRY_PAYMENT.where(actual),'RECORD_PLANNED_AMOUNT':a.AMT_INSTALMENT,'OBSERVED_RECORD_PAYMENT_AMOUNT':a.AMT_PAYMENT.where(actual)}
        for name,series in fields.items():stats(name,series)
        delay=(a.DAYS_ENTRY_PAYMENT-a.DAYS_INSTALMENT).where(actual&a.DAYS_INSTALMENT.notna()&a.DAYS_INSTALMENT.ne(365243))
        derived={'OBSERVED_PAYMENT_DELAY':delay,'OBSERVED_POSITIVE_DELAY':delay.clip(lower=0),'OBSERVED_EARLY_DAYS':(-delay).clip(lower=0),'RECORD_PAYMENT_TO_PLANNED':pd.Series(safe_ratio(a.AMT_PAYMENT.where(actual),a.AMT_INSTALMENT),index=a.index)}
        for name,series in derived.items():stats(name,series)
        known=delay.notna().groupby(a.SK_ID_CURR).sum()
        for name,flag in [('LATE',delay.gt(0)),('EARLY',delay.lt(0)),('ON_DUE_DATE',delay.eq(0))]:
            count=flag.astype('int64').groupby(a.SK_ID_CURR).sum();put('OBSERVED_'+name+'_RECORD_COUNT',count,True);put('OBSERVED_'+name+'_SHARE',count.div(known.replace(0,np.nan)))
        put('DELAY_UNKNOWN_RECORD_COUNT',size-known,True)
        put('VERSION_NUNIQUE',g.NUM_INSTALMENT_VERSION.nunique(),True)
        zero=a.NUM_INSTALMENT_VERSION.eq(0).astype('int64').groupby(a.SK_ID_CURR).sum();put('VERSION_ZERO_RECORD_COUNT',zero,True);put('VERSION_ZERO_SHARE',zero.div(g.NUM_INSTALMENT_VERSION.count().replace(0,np.nan)))
    result=pd.DataFrame(out,index=index).reset_index(drop=True)
    definitions=specs(source)
    if list(result)!=[r['feature'] for r in definitions]:raise ProtocolViolation('Unregistered source feature')
    for r in definitions:result[r['feature']]=result[r['feature']].astype(pd.StringDtype(storage='python') if r['output_dtype']=='string' else r['output_dtype'])
    check_predictor_schema(list(result))
    if np.isinf(result.select_dtypes(include='number').to_numpy(dtype=float)).any():raise ProtocolViolation('Infinite derived feature')
    return result


def load_table(folder):
    folder=Path(folder);manifest=json.loads((folder/'freeze_manifest.json').read_text(encoding='utf-8'))
    for name in ['combined_features.csv.gz','feature_schema.json']:
        if digest(folder/name)!=manifest['artifacts'][name]['sha256']:raise ProtocolViolation('Frozen artifact changed')
    schema=json.loads((folder/'feature_schema.json').read_text(encoding='utf-8'))
    types={c:pd.StringDtype(storage='python') if t=='string' else t for c,t in schema['dtypes'].items()}
    result=pd.read_csv(folder/'combined_features.csv.gz',dtype=types,keep_default_na=False,na_values=[''],float_precision='round_trip')
    if list(result)!=schema['feature_order'] or len(result)!=schema['rows']:raise ProtocolViolation('Frozen schema changed')
    check_predictor_schema(list(result));return result
