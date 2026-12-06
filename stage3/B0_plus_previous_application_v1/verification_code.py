"""Independent source reductions and hand-calculated boundary fixtures; no model."""
from pathlib import Path
import sys,argparse,json,shutil
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'stage3/H1_batch2_tools'))
import source_contract as c
from source_contract import digest,dump,load_source,aggregate,SOURCES,ProtocolViolation
import numpy as np
import pandas as pd
sys.path.insert(0,str(ROOT/'stage3/B0_v1'))
from b0_contract import load_b0


def main(source):
    out=ROOT/'stage3'/('B0_plus_'+source+'_v1');candidate=json.loads((out/'candidate_manifest.json').read_text(encoding='utf-8'))
    for path,h in candidate['sources'].items():assert digest(path)==h,path
    for path,h in candidate['shared_code'].items():assert digest(path)==h,path
    for name,info in candidate['artifacts'].items():assert digest(out/name)==info['sha256'],name
    schema=json.loads((out/'feature_schema.json').read_text(encoding='utf-8'));keys=pd.read_csv(out/'row_keys.csv')
    dtypes={k:pd.StringDtype(storage='python') if t=='string' else t for k,t in schema['dtypes'].items()}
    x=pd.read_csv(out/'combined_features.csv.gz',dtype=dtypes,keep_default_na=False,na_values=[''],float_precision='round_trip')
    b0=load_b0(ROOT/'stage3/B0_v1');pd.testing.assert_frame_equal(x[b0.columns],b0,check_exact=True)
    pd.testing.assert_frame_equal(keys,pd.read_csv(ROOT/'stage3/B0_v1/B0_row_keys.csv'),check_exact=True)
    assert len(keys)==keys.SK_ID_CURR.nunique()==307511 and list(x)==schema['feature_order']
    block=x[schema['source_feature_order']];pre=c.prefix(source)
    assert all(name.startswith(pre) for name in block) and not any('bureau__' in name for name in x)
    assert len(block.columns)==(184 if source=='previous_application' else 62)
    a,meta=load_source(source,keys.SK_ID_CURR.to_numpy());idx=pd.Index(keys.SK_ID_CURR)
    g=a.groupby('SK_ID_CURR');size=g.size()
    position=idx.get_indexer(a.SK_ID_CURR);np.testing.assert_array_equal(block[pre+'RECORD_COUNT'],np.bincount(position,minlength=len(keys)))
    assert a.SK_ID_CURR.nunique()==(291057 if source=='previous_application' else 291643)
    def compare(name,s,count=False):
        expected=s.reindex(idx,fill_value=0 if count else None)
        if count:np.testing.assert_array_equal(block[pre+name],expected.to_numpy(dtype=np.int64))
        else:np.testing.assert_allclose(block[pre+name].to_numpy(dtype=float),expected.to_numpy(dtype=float),equal_nan=True,rtol=1e-11,atol=1e-9)
    def statistics(name,s):
        rg=s.groupby(a.SK_ID_CURR)
        for stat,fn in c.STATS.items():compare(name+'_'+stat,getattr(rg,fn)(),stat=='COUNT_KNOWN')
    if source=='previous_application':
        assert len(a)==1413701 and a.SK_ID_PREV.is_unique
        for col in c.PREV_NUM:statistics(c.p_name(col),a[col])
        for col in c.PREV_CAT:
            freq=g[col].value_counts(dropna=True).rename('n');mx=freq.groupby(level=0).transform('max')
            mode=freq[freq.eq(mx)].reset_index().groupby('SK_ID_CURR')[col].min().reindex(idx).astype('string')
            pd.testing.assert_series_equal(block[pre+col+'_MODE'],mode.reset_index(drop=True),check_names=False)
            compare(col+'_NUNIQUE',g[col].nunique(),True);compare(col+'_MISSING_COUNT',size-g[col].count(),True);compare(col+'_MODE_SHARE',freq.groupby(level=0).max()/g[col].count().replace(0,np.nan))
        for name,text in c.STATUS.items():
            num=a.NAME_CONTRACT_STATUS.eq(text).groupby(a.SK_ID_CURR).sum();compare(name+'_COUNT',num,True);compare(name+'_SHARE',num/g.NAME_CONTRACT_STATUS.count().replace(0,np.nan))
        for name,(num,den) in c.P_RATIOS.items():statistics(name,(a[num]/a[den]).where(a[num].notna()&a[den].notna()&a[den].gt(0)))
        assert all(not a[k].eq(365243).any() for k in c.PREV_NUM if k.startswith('DAYS_'))
    else:
        assert len(a)==11591592 and meta['future_actual_records']==0
        known=a.DAYS_ENTRY_PAYMENT.notna()&a.DAYS_ENTRY_PAYMENT.le(0)&a.AMT_PAYMENT.notna()
        np.testing.assert_array_equal(known,a['_actual_observed'])
        compare('CONTRACT_COUNT',g.SK_ID_PREV.nunique(),True)
        key_count=a.drop_duplicates(c.INST_KEYS).groupby('SK_ID_CURR').size();compare('VERSIONED_SCHEDULE_KEY_COUNT',key_count,True);compare('REPEATED_SCHEDULE_ROW_COUNT',size-key_count,True)
        actual=known.groupby(a.SK_ID_CURR).sum();compare('ACTUAL_OBSERVED_RECORD_COUNT',actual,True);compare('ACTUAL_UNKNOWN_RECORD_COUNT',size-actual,True)
        fields={'INSTALMENT_NUMBER':a.NUM_INSTALMENT_NUMBER,'PLANNED_DUE_DAY':a.DAYS_INSTALMENT,'OBSERVED_PAYMENT_DAY':a.DAYS_ENTRY_PAYMENT.where(known),'RECORD_PLANNED_AMOUNT':a.AMT_INSTALMENT,'OBSERVED_RECORD_PAYMENT_AMOUNT':a.AMT_PAYMENT.where(known)}
        delay=(a.DAYS_ENTRY_PAYMENT-a.DAYS_INSTALMENT).where(known&a.DAYS_INSTALMENT.notna()&a.DAYS_INSTALMENT.ne(365243))
        fields.update({'OBSERVED_PAYMENT_DELAY':delay,'OBSERVED_POSITIVE_DELAY':delay.where(delay.ge(0),0).where(delay.notna()),'OBSERVED_EARLY_DAYS':(-delay).where(delay.le(0),0).where(delay.notna()),'RECORD_PAYMENT_TO_PLANNED':(a.AMT_PAYMENT/a.AMT_INSTALMENT).where(known&a.AMT_INSTALMENT.gt(0))})
        for name,s in fields.items():statistics(name,s)
        delay_count=delay.notna().groupby(a.SK_ID_CURR).sum()
        for name,flag in [('LATE',delay>0),('EARLY',delay<0),('ON_DUE_DATE',delay==0)]:
            num=flag.groupby(a.SK_ID_CURR).sum();compare('OBSERVED_'+name+'_RECORD_COUNT',num,True);compare('OBSERVED_'+name+'_SHARE',num/delay_count.replace(0,np.nan))
        compare('DELAY_UNKNOWN_RECORD_COUNT',size-delay_count,True);compare('VERSION_NUNIQUE',g.NUM_INSTALMENT_VERSION.nunique(),True)
        zero=a.NUM_INSTALMENT_VERSION.eq(0).groupby(a.SK_ID_CURR).sum();compare('VERSION_ZERO_RECORD_COUNT',zero,True);compare('VERSION_ZERO_SHARE',zero/g.NUM_INSTALMENT_VERSION.count().replace(0,np.nan))
    empty=block[pre+'HAS_RECORD'].eq(0)
    for spec in c.specs(source):
        if spec['empty_value']=='0':assert block.loc[empty,spec['feature']].eq(0).all()
        else:assert block.loc[empty,spec['feature']].isna().all()
    assert not np.isinf(block.select_dtypes(include='number').to_numpy(dtype=float)).any()
    # Hand-calculated source-specific semantics.
    if source=='previous_application':
        rows=[]
        for k,status,credit in [(1,'Approved',100.0),(2,'Refused',0.0)]:
            row={col:1.0 for col in c.PREV_NUM};row.update({col:'A' for col in c.PREV_CAT})
            row.update({'SK_ID_CURR':10,'SK_ID_PREV':k,'NAME_CONTRACT_STATUS':status,'AMT_CREDIT':credit,'AMT_APPLICATION':100.0,'DAYS_DECISION':-20.0,'DAYS_FIRST_DRAWING':-10.0,'DAYS_FIRST_DUE':30.0,'DAYS_LAST_DUE_1ST_VERSION':60.0,'DAYS_LAST_DUE':50.0,'DAYS_TERMINATION':80.0});rows.append(row)
        fixture=pd.DataFrame(rows,columns=c.PREV_COLS);ids=np.array([10,20]);f=aggregate(source,fixture,ids)
        assert f.loc[0,pre+'APPROVED_COUNT']==1 and f.loc[0,pre+'APPROVED_SHARE']==0.5
        assert f.loc[0,pre+'CREDIT_TO_APPLICATION_MEAN']==0.5 and f.loc[0,pre+'PLANNED_DAYS_TERMINATION_MAX']==80
        assert f.loc[1,pre+'RECORD_COUNT']==0 and pd.isna(f.loc[1,pre+'AMT_CREDIT_MEAN'])
    else:
        fixture=pd.DataFrame([
            [100,10,1.0,1,-10.0,-12.0,100.0,50.0,True],
            [100,10,1.0,1,-10.0,-8.0,100.0,50.0,True],
            [200,20,1.0,1,-10.0,np.nan,100.0,np.nan,False],
        ],columns=c.INST_COLS+['_actual_observed'])
        ids=np.array([10,20,30]);f=aggregate(source,fixture,ids)
        assert f.loc[0,pre+'RECORD_COUNT']==2 and f.loc[0,pre+'VERSIONED_SCHEDULE_KEY_COUNT']==1
        assert f.loc[0,pre+'OBSERVED_LATE_RECORD_COUNT']==1 and f.loc[0,pre+'OBSERVED_EARLY_RECORD_COUNT']==1
        assert f.loc[0,pre+'RECORD_PAYMENT_TO_PLANNED_MEAN']==0.5  # partial records, not an underpaid-installment flag
        assert f.loc[1,pre+'ACTUAL_UNKNOWN_RECORD_COUNT']==1 and pd.isna(f.loc[1,pre+'OBSERVED_PAYMENT_DELAY_MEAN'])
        assert f.loc[2,pre+'RECORD_COUNT']==0
        assert not any('SUM' in name and 'AMOUNT' in name for name in f)
    changed=fixture.copy();changed.SK_ID_PREV+=100000
    pd.testing.assert_frame_equal(f,aggregate(source,changed,ids),check_exact=True)
    separate=[aggregate(source,fixture.loc[fixture.SK_ID_CURR.eq(k)].copy(),np.array([k])) for k in ids]
    pd.testing.assert_frame_equal(f,pd.concat(separate,ignore_index=True),check_exact=True)
    failures=[]
    def no(name,fn):
        try:fn()
        except ProtocolViolation:failures.append({'case':name,'rejected':True});return
        raise AssertionError(name)
    no('TARGET_source_input',lambda:aggregate(source,fixture.assign(TARGET=1),ids))
    no('evaluation_coverage_input',lambda:aggregate(source,fixture.assign(eval_domain='both'),ids))
    no('other_history_source_input',lambda:aggregate(source,fixture.assign(MONTHS_BALANCE=-1),ids))
    no('label_argument',lambda:aggregate(source,fixture,ids,y=[0,1]))
    no('duplicate_root_key',lambda:aggregate(source,fixture,np.array([10,10])))
    bad=fixture.copy()
    if source=='previous_application':
        bad.loc[0,'DAYS_DECISION']=5;no('future_decision',lambda:aggregate(source,bad,ids))
        bad=fixture.copy();bad.loc[0,'DAYS_FIRST_DRAWING']=3;no('future_actual_drawing',lambda:aggregate(source,bad,ids))
    else:
        bad.loc[0,'DAYS_ENTRY_PAYMENT']=5;no('forged_observed_future_payment',lambda:aggregate(source,bad,ids))
    report={'status':'passed','source':source,'checks':['source_and_candidate_hashes','all_applications_and_B0_preserved','strict_single_source_feature_names','stage2_time_mask_and_population_counts','independent_all_population_statistic_reductions','missing_and_infinite_boundaries','hand_calculated_semantic_fixture','ID_magnitude_and_application_batch_invariance','illegal_source_label_and_time_injection_rejected'],
        'failure_tests':failures,'rows':307511,'source_features':len(block.columns),'combined_features':len(x.columns),'source_covered_applications':int(size.size),'source_missing_applications':int(empty.sum()),'training_performed':False,'H2_H3_V3_executed':False,'verifier_sha256':digest(Path(__file__))}
    dump(out/'verification.json',report)
    # A snapshot keeps an earlier verified source independent of later test-only fixes.
    snapshot=out/'verification_code.py'
    if not snapshot.exists():shutil.copyfile(Path(__file__),snapshot)
    frozen=dict(candidate);frozen['freeze_requires_verification']=False;frozen['verification_status']='passed'
    for name in ['verification.json','verification_code.py']:frozen['artifacts'][name]={'sha256':digest(out/name),'bytes':(out/name).stat().st_size}
    if (out/'freeze_manifest.json').exists():
        old=json.loads((out/'freeze_manifest.json').read_text(encoding='utf-8'))
        assert old['verification_status']=='passed'
    else:dump(out/'freeze_manifest.json',frozen)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');p=argparse.ArgumentParser();p.add_argument('--source',choices=SOURCES,required=True);main(p.parse_args().source)
