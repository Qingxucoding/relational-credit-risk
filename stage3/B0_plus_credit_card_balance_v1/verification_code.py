"""Independent reductions, semantic fixtures and rejection tests before freezing."""
from pathlib import Path
import sys,json,argparse,shutil,gc
from unittest.mock import patch
import source_contract as c
from source_contract import ROOT,RAW,SOURCES,digest,dump,aggregate,prefix,category,key,ProtocolViolation
import numpy as np
import pandas as pd
sys.path.insert(0,str(ROOT/'stage3/B0_v1'))
from b0_contract import load_b0
from protocol_guards import check_predictor_schema,check_ablation_dependencies


def fixture(source):
    fields=c.columns(source);cat=category(source);parent=key(source)
    a=pd.DataFrame({col:[np.nan]*5 for col in fields})
    a.SK_ID_CURR=[10,10,10,20,40];a[parent]=[101,101,101,202,404];a.MONTHS_BALANCE=[-2,-1,0,0,-1]
    a[cat]=pd.Series(['1','X','5','5','C'] if source=='bureau_balance' else ['Active','Completed','Demand','Demand',pd.NA],dtype=pd.StringDtype(storage='python'))
    for col in c.numeric_columns(source):a[col]=[2.,4.,999999.,999999.,np.nan]
    if source!='bureau_balance':a.SK_DPD=[0.,10.,999999.,999999.,np.nan];a.SK_DPD_DEF=[0.,np.nan,999999.,999999.,np.nan]
    if source=='credit_card_balance':
        a.AMT_BALANCE=[50.,100.,999999.,999999.,np.nan];a.AMT_CREDIT_LIMIT_ACTUAL=[100.,0.,999999.,999999.,np.nan]
        a.AMT_PAYMENT_CURRENT=[10.,20.,999999.,999999.,np.nan];a.AMT_INST_MIN_REGULARITY=[5.,0.,999999.,999999.,np.nan]
    return a[fields],np.array([10,20,30,40])


def semantic_checks(source):
    a,ids=fixture(source);pre=prefix(source);cat=category(source);f=aggregate(source,a,ids)
    assert f.loc[0,pre+'RECORD_COUNT']==2 and f.loc[0,pre+'CONTRACT_COUNT']==1 and f.loc[0,pre+'OBSERVED_MONTH_COUNT']==2
    assert f.loc[0,pre+'HAS_MONTH0_RECORD']==1
    assert f.loc[1,pre+'HAS_MONTH0_RECORD']==1 and f.loc[1,pre+'RECORD_COUNT']==0
    assert f.loc[2,pre+'HAS_MONTH0_RECORD']==0 and f.loc[2,pre+'RECORD_COUNT']==0
    assert pd.isna(f.loc[1,pre+cat+'_MODE']) and pd.isna(f.loc[1,pre+cat+'_MODE_SHARE'])
    if source=='bureau_balance':
        assert f.loc[0,pre+'STATUS_5_COUNT']==0 and f.loc[0,pre+'KNOWN_NUMERIC_STATUS_COUNT']==1
        assert f.loc[0,pre+'DELINQUENT_SHARE_KNOWN_NUMERIC']==1 and pd.isna(f.loc[3,pre+'DELINQUENT_SHARE_KNOWN_NUMERIC'])
        assert f.loc[0,pre+'STATUS_MODE']=='1' and f.loc[0,pre+'STATUS_MODE_SHARE']==.5
    else:
        assert f.loc[0,pre+'SK_DPD_MEAN']==5 and np.isclose(f.loc[0,pre+'SK_DPD_STD'],np.sqrt(50))
        assert f.loc[0,pre+'SK_DPD_POSITIVE_SHARE_KNOWN']==.5
        assert pd.isna(f.loc[3,pre+'SK_DPD_POSITIVE_SHARE_KNOWN'])
        assert f.loc[0,pre+'NAME_CONTRACT_STATUS_MODE']=='Active'
        if source=='POS_CASH_balance':assert f.loc[0,pre+'PLANNED_CNT_INSTALMENT_MEAN']==3
        else:
            assert f.loc[0,pre+'BALANCE_TO_LIMIT_COUNT_KNOWN']==1 and f.loc[0,pre+'BALANCE_TO_LIMIT_MEAN']==.5
            assert f.loc[0,pre+'RECORD_PAYMENT_TO_MINIMUM_MEAN']==2
    changed=a.copy();zero=changed.MONTHS_BALANCE.eq(0)
    changed.loc[zero,cat]='INJECTED_ZERO_VALUE'
    for col in c.numeric_columns(source):changed.loc[zero,col]=np.inf
    pd.testing.assert_frame_equal(f,aggregate(source,changed,ids),check_exact=True)
    pd.testing.assert_frame_equal(f,aggregate(source,pd.concat([a,a.loc[zero]]*2,ignore_index=True).drop_duplicates(subset=c.columns(source)),ids),check_exact=True)
    duplicated_zero=pd.concat([a,a.loc[zero],a.loc[zero]],ignore_index=True)
    pd.testing.assert_frame_equal(f,aggregate(source,duplicated_zero,ids),check_exact=True)
    repeated=aggregate(source,pd.concat([a,a.iloc[[0]]],ignore_index=True),ids)
    assert repeated.loc[0,pre+'RECORD_COUNT']==3 and repeated.loc[0,pre+'REPEATED_CONTRACT_MONTH_ROW_COUNT']==1
    changed=a.copy();changed[key(source)]+=100000;changed.SK_ID_CURR+=7000
    pd.testing.assert_frame_equal(f,aggregate(source,changed,ids+7000),check_exact=True)
    separate=[aggregate(source,a.loc[a.SK_ID_CURR.eq(i)].copy(),np.array([i])) for i in ids]
    pd.testing.assert_frame_equal(f,pd.concat(separate,ignore_index=True),check_exact=True)
    pd.testing.assert_frame_equal(f,aggregate(source,a.iloc[::-1].copy(),ids),check_exact=True)
    failures=[]
    def no(name,fn):
        try:fn()
        except ProtocolViolation:failures.append({'case':name,'rejected':True});return
        raise AssertionError(name)
    no('TARGET_source_injection',lambda:aggregate(source,a.assign(TARGET=1),ids))
    no('evaluation_coverage_injection',lambda:aggregate(source,a.assign(eval_domain='both'),ids))
    no('other_history_business_field',lambda:aggregate(source,a.assign(DAYS_CREDIT_UPDATE=1),ids))
    no('label_argument',lambda:aggregate(source,a,ids,y=[0,1,0,1]))
    no('duplicate_root_key',lambda:aggregate(source,a,np.array([10,10,20,40])))
    no('future_month',lambda:aggregate(source,a.assign(MONTHS_BALANCE=1),ids))
    no('unknown_month',lambda:aggregate(source,a.assign(MONTHS_BALANCE=np.nan),ids))
    no('fractional_month',lambda:aggregate(source,a.assign(MONTHS_BALANCE=-.5),ids))
    no('outside_root_source_row',lambda:aggregate(source,a,ids[:2]))
    conflict=a.copy();conflict.loc[1,'SK_ID_CURR']=20
    no('conflicting_contract_owner',lambda:aggregate(source,conflict,ids))
    no('direct_ID_predictor',lambda:check_predictor_schema([pre+'SK_ID_PREV']))
    no('ablated_dependency_retained',lambda:check_ablation_dependencies([source],[]))
    bridge=pd.DataFrame({'SK_ID_BUREAU':[1,2],'SK_ID_CURR':[10,20]})
    no('bridge_business_value_injection',lambda:c.validate_bridge(bridge.assign(DAYS_CREDIT_UPDATE=1)))
    no('duplicate_bridge_key',lambda:c.validate_bridge(pd.concat([bridge,bridge.iloc[[0]]],ignore_index=True)))
    assert not any('AMT' in col and col.endswith('_SUM') for col in f)
    return failures


def main(source):
    out=ROOT/f'stage3/B0_plus_{source}_v1';candidate=json.loads((out/'candidate_manifest.json').read_text(encoding='utf-8'))
    for path,h in candidate['sources'].items():assert digest(path)==h,path
    for path,h in candidate['shared_code'].items():assert digest(path)==h,path
    for name,e in candidate['artifacts'].items():assert digest(out/name)==e['sha256'],name
    schema=json.loads((out/'feature_schema.json').read_text(encoding='utf-8'))
    types={k:pd.StringDtype(storage='python') if v=='string' else v for k,v in schema['dtypes'].items()}
    x=pd.read_csv(out/'combined_features.csv.gz',dtype=types,keep_default_na=False,na_values=[''],float_precision='round_trip')
    keys=pd.read_csv(out/'row_keys.csv');ids=keys.SK_ID_CURR.to_numpy();b0=load_b0(ROOT/'stage3/B0_v1')
    assert len(x)==307511 and keys.SK_ID_CURR.is_unique and keys.row_index.is_unique
    np.testing.assert_array_equal(keys.row_index,np.arange(307511));pd.testing.assert_frame_equal(keys,pd.read_csv(ROOT/'stage3/B0_v1/B0_row_keys.csv'),check_exact=True)
    assert list(x)==schema['feature_order'] and len(schema['combined_categorical_columns'])==17
    pd.testing.assert_frame_equal(x[b0.columns],b0,check_exact=True);del b0;gc.collect()
    check_predictor_schema(list(x));pre=prefix(source);block=x[schema['source_feature_order']]
    assert all(k.startswith(pre) for k in block)
    reads=[];original=pd.read_csv
    def monitored(path,*args,**kwargs):
        if Path(path).parent==RAW:
            assert Path(path).name in [source+'.csv','bureau.csv'] if source=='bureau_balance' else Path(path).name==source+'.csv'
            if Path(path).name=='bureau.csv':assert kwargs.get('usecols')==['SK_ID_BUREAU','SK_ID_CURR']
            reads.append({'file':Path(path).name,'usecols':kwargs.get('usecols')})
        return original(path,*args,**kwargs)
    with patch.object(c.pd,'read_csv',side_effect=monitored):frame,meta=c.load_source(source,ids)
    a=frame.loc[frame.MONTHS_BALANCE.lt(0)];cat=category(source);g=a.groupby('SK_ID_CURR',sort=True,observed=True);size=g.size();idx=pd.Index(ids,name='SK_ID_CURR')
    expected={}
    def put(name,s,count=False):expected[pre+name]=s.reindex(idx,fill_value=0 if count else None)
    def stats(name,s):
        summary=s.groupby(a.SK_ID_CURR).agg(['count','min','max','mean','std'])
        for suffix,op in [('COUNT_KNOWN','count'),('MIN','min'),('MAX','max'),('MEAN','mean'),('STD','std')]:put(name+'_'+suffix,summary[op],suffix=='COUNT_KNOWN')
    put('RECORD_COUNT',size,True);put('HAS_RECORD',size.gt(0).astype(int),True)
    put('CONTRACT_COUNT',g[key(source)].nunique(),True);put('OBSERVED_MONTH_COUNT',g.MONTHS_BALANCE.nunique(),True)
    zero=frame.loc[frame.MONTHS_BALANCE.eq(0)].groupby('SK_ID_CURR').size();put('HAS_MONTH0_RECORD',zero.gt(0).astype(int),True)
    uniq=a[['SK_ID_CURR',key(source),'MONTHS_BALANCE']].drop_duplicates().groupby('SK_ID_CURR').size()
    put('CONTRACT_MONTH_KEY_COUNT',uniq,True);put('REPEATED_CONTRACT_MONTH_ROW_COUNT',size-uniq,True)
    for col in c.numeric_columns(source):stats(c.numeric_name(col),a[col])
    known=g[cat].count();put(cat+'_NUNIQUE',g[cat].nunique(),True);put(cat+'_MISSING_COUNT',size-known,True)
    freq=a.groupby(['SK_ID_CURR',cat],dropna=True,observed=True).size().unstack(fill_value=0)
    freq=freq.reindex(sorted(freq.columns),axis=1)
    modes=freq.idxmax(axis=1).where(freq.sum(axis=1).gt(0));modal=freq.max(axis=1)
    put(cat+'_MODE',modes);put(cat+'_MODE_SHARE',modal.div(known.replace(0,np.nan)))
    def count_flag(flag):return flag.fillna(False).astype('int64').groupby(a.SK_ID_CURR).sum()
    if source=='bureau_balance':
        for status in ['0','1','2','3','4','5','C','X']:
            ct=count_flag(a.STATUS.eq(status));put('STATUS_'+status+'_COUNT',ct,True);put('STATUS_'+status+'_SHARE',ct.div(known.replace(0,np.nan)))
        kn=count_flag(a.STATUS.isin(list('012345')));dp=count_flag(a.STATUS.isin(list('12345')))
        put('KNOWN_NUMERIC_STATUS_COUNT',kn,True);put('DELINQUENT_RECORD_COUNT',dp,True);put('DELINQUENT_SHARE_KNOWN_NUMERIC',dp.div(kn.replace(0,np.nan)))
    else:
        for col in ['SK_DPD','SK_DPD_DEF']:
            ct=count_flag(a[col].gt(0));put(col+'_POSITIVE_COUNT',ct,True);put(col+'_POSITIVE_SHARE_KNOWN',ct.div(g[col].count().replace(0,np.nan)))
        for status in ['Active','Completed']:
            ct=count_flag(a[cat].eq(status));put('STATUS_'+status.upper()+'_COUNT',ct,True);put('STATUS_'+status.upper()+'_SHARE',ct.div(known.replace(0,np.nan)))
        if source=='credit_card_balance':
            for name,(num,den) in c.RATIOS.items():
                ratio=(a[num]/a[den]).where(a[den].gt(0)&np.isfinite(a[num])&np.isfinite(a[den]));stats(name,ratio)
    assert set(expected)==set(block)
    for col in block:
        v=expected[col].reset_index(drop=True)
        if schema['source_dtypes'][col]=='string':pd.testing.assert_series_equal(block[col],v.astype(pd.StringDtype(storage='python')),check_names=False,check_exact=True)
        else:np.testing.assert_allclose(block[col].to_numpy(dtype=float),v.to_numpy(dtype=float),rtol=1e-12,atol=1e-10,equal_nan=True,err_msg=col)
    summary=json.loads((out/'build_summary.json').read_text(encoding='utf-8'));impact=json.loads((ROOT/'stage2/impact_summary.json').read_text(encoding='utf-8'))
    assert summary['retained_root_records']==impact[source]['labeled_records']==len(frame)
    assert summary['source_applications']==impact['coverage']['source_coverage'][source]['frozen_information']
    assert summary['negative_history_applications']==impact['coverage']['source_coverage'][source]['frozen_value']
    assert summary['month0_marker_applications']==impact[source]['month0_applications_labeled']
    if source=='bureau_balance':assert summary['month0_only_applications']==185 and meta['unmatched_bridge_records']>0
    empty=block[pre+'RECORD_COUNT'].eq(0)
    for d in c.specs(source):
        assert d['history_source_dependencies']==[source]
        if d['feature']!=pre+'HAS_MONTH0_RECORD':
            if d['empty_value']=='0':assert block.loc[empty,d['feature']].eq(0).all()
            else:assert block.loc[empty,d['feature']].isna().all()
    del frame,a,x,block,expected;gc.collect()
    failures=semantic_checks(source)
    result={'status':'passed','source':source,'rows':307511,'source_features':len(schema['source_feature_order']),
        'combined_features':len(schema['feature_order']),'checks':['candidate_and_input_hashes','root_keys_and_B0_exactly_preserved','strict_single_business_source',
            'raw_read_columns_monitored_ID_bridge_only','stage2_masks_and_root_coverage_matched','all_population_independent_feature_reductions',
            'zero_month_business_mutation_and_repetition_invariance','unknown_status_and_ratio_boundaries','hand_calculated_and_empty_history_fixtures',
            'ID_magnitude_row_order_and_application_batch_invariance','repeated_negative_contract_months_explicitly_counted'],
        'failure_tests':failures,'raw_feature_source_reads':reads,'source_summary':summary,'training_performed':False,'H2_H3_V3_executed':False,
        'verifier_sha256':digest(Path(__file__))}
    dump(out/'verification.json',result);snapshot=out/'verification_code.py'
    if not snapshot.exists():shutil.copyfile(Path(__file__),snapshot)
    frozen=dict(candidate);frozen.update({'verification_status':'passed','freeze_requires_verification':False})
    for name in ['verification.json','verification_code.py']:frozen['artifacts'][name]={'sha256':digest(out/name),'bytes':(out/name).stat().st_size}
    if (out/'freeze_manifest.json').exists():raise RuntimeError('Already frozen; do not overwrite')
    dump(out/'freeze_manifest.json',frozen)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');p=argparse.ArgumentParser();p.add_argument('--source',choices=SOURCES,required=True);main(p.parse_args().source)
