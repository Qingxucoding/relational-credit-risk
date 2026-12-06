"""Independent raw-source aggregation checks and adversarial fixture tests. No models."""
import bureau_contract as contract
from bureau_contract import ROOT,SOURCE_COLUMNS,CATEGORICAL,NUMERIC,MONEY,SUM_FIELDS,STATUS,RATIOS,DATE_NAMES,aggregate_bureau,read_frozen_table,digest,dump
from pathlib import Path
import ast,json,sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(ROOT/'stage3/B0_v1'))
from b0_contract import load_b0
from protocol_guards import ProtocolViolation,check_predictor_schema

OUT=Path(__file__).resolve().parent;B0=ROOT/'stage3/B0_v1';PARENT=ROOT/'stage2'
SOURCE=ROOT/'data/raw/bureau.csv'


def main():
    if sys.flags.optimize:raise RuntimeError('Run without -O')
    checks=[];failed=[]
    def ok(name):checks.append({'check':name,'passed':True})
    def reject(name,fn):
        try:fn()
        except ProtocolViolation:failed.append({'case':name,'rejected':True});return
        raise AssertionError(name)
    frozen=json.loads((OUT/'freeze_manifest.json').read_text(encoding='utf-8'))
    for path,h in frozen['sources'].items():assert digest(path)==h,path
    for name,info in frozen['artifacts'].items():assert digest(OUT/name)==info['sha256'],name
    ok('all_sources_parent_artifacts_and_frozen_outputs_hashes')
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    schema=json.loads((OUT/'feature_schema.json').read_text(encoding='utf-8'))
    lineage=json.loads((OUT/'feature_lineage.json').read_text(encoding='utf-8'))
    block=read_frozen_table(OUT,'bureau_features.csv.gz','block')
    combined=read_frozen_table(OUT,'B0_plus_bureau_features.csv.gz','combined')
    b0=load_b0(B0);keys=pd.read_csv(OUT/'row_keys.csv');original_keys=pd.read_csv(B0/'B0_row_keys.csv')
    pd.testing.assert_frame_equal(keys,original_keys,check_exact=True)
    assert len(keys)==307511 and keys.SK_ID_CURR.nunique()==307511 and not keys.SK_ID_CURR.isna().any()
    assert block.shape==(307511,103) and combined.shape==(307511,224)
    pd.testing.assert_frame_equal(combined[b0.columns],b0,check_exact=True)
    pd.testing.assert_frame_equal(combined[block.columns],block,check_exact=True)
    check_predictor_schema(list(combined));assert len(schema['combined_categorical_columns'])==19
    ok('all_applications_unique_keys_order_B0_verbatim_and_block_roundtrip')
    raw=pd.read_csv(SOURCE,keep_default_na=False,na_values=[''],float_precision='round_trip')
    eligible=raw.DAYS_CREDIT_UPDATE.notna()&raw.DAYS_CREDIT_UPDATE.le(0)
    saved_mask=np.load(PARENT/'source_row_permissions.npz',allow_pickle=False)['bureau__predictive_record']
    np.testing.assert_array_equal(eligible,saved_mask)
    roots=pd.Index(keys.SK_ID_CURR)
    valid=raw.loc[eligible & raw.SK_ID_CURR.isin(roots)].copy()
    assert len(valid)==1465308 and valid.SK_ID_CURR.nunique()==263490
    assert raw.DAYS_CREDIT_UPDATE.gt(0).sum()==17
    assert raw.loc[raw.DAYS_CREDIT_UPDATE.gt(0),'SK_ID_CURR'].isin(roots).all()
    valid[[c for c in DATE_NAMES]]=valid[list(DATE_NAMES)].replace(365243,np.nan)
    g=valid.groupby('SK_ID_CURR',sort=True)
    count=g.size();known_currency=g.CREDIT_CURRENCY.count();currencies=g.CREDIT_CURRENCY.nunique()
    homogeneous=currencies.eq(1)&known_currency.eq(count)
    pos=roots.get_indexer(valid.SK_ID_CURR)
    independent_count=np.bincount(pos,minlength=len(keys))
    np.testing.assert_array_equal(block.bureau__RECORD_COUNT,independent_count)
    np.testing.assert_array_equal(block.bureau__HAS_RECORD,independent_count>0)
    np.testing.assert_array_equal(block.bureau__MONETARY_AGG_DEFINED,homogeneous.reindex(roots,fill_value=False).astype(int))
    assert block.bureau__HAS_RECORD.eq(0).sum()==44021
    assert currencies.gt(1).sum()==934
    ok('stage2_time_mask_17_rows_excluded_all_applications_retained_and_currency_gate')
    def compare(name,series,count_type=False,gate=False):
        if gate:series=series.where(homogeneous)
        expected=series.reindex(roots,fill_value=0 if count_type else np.nan)
        if count_type:np.testing.assert_array_equal(block[name].to_numpy(),expected.to_numpy(dtype=np.int64))
        else:np.testing.assert_allclose(block[name].to_numpy(dtype=float),expected.to_numpy(dtype=float),equal_nan=True,rtol=1e-12,atol=1e-9)
    op={'COUNT_KNOWN':'count','MIN':'min','MAX':'max','MEAN':'mean','STD':'std'}
    for col in NUMERIC:
        base=DATE_NAMES.get(col,col)
        for stat,function in op.items():compare('bureau__'+base+'_'+stat,getattr(g[col],function)(),stat=='COUNT_KNOWN',col in MONEY and stat!='COUNT_KNOWN')
    for col in SUM_FIELDS:compare('bureau__'+DATE_NAMES.get(col,col)+'_SUM',g[col].sum(min_count=1),gate=col in MONEY)
    ok('all_population_numeric_aggregates_counts_sums_and_sample_standard_deviations')
    # Independent mode selection: retain every max-count category, then lexical minimum.
    for col in CATEGORICAL:
        frequency=g[col].value_counts(dropna=True).rename('frequency')
        top=frequency.groupby(level=0).transform('max')
        tied=frequency[frequency.eq(top)].reset_index()
        mode=tied.groupby('SK_ID_CURR')[col].min().reindex(roots).astype('string')
        pd.testing.assert_series_equal(block['bureau__'+col+'_MODE'],mode.reset_index(drop=True),check_names=False,check_exact=True)
        compare('bureau__'+col+'_NUNIQUE',g[col].nunique(),True)
        compare('bureau__'+col+'_MISSING_COUNT',count-g[col].count(),True)
        compare('bureau__'+col+'_MODE_SHARE',frequency.groupby(level=0).max()/g[col].count())
    statuses={}
    for label,text in STATUS.items():
        statuses[label]=valid.CREDIT_ACTIVE.eq(text).groupby(valid.SK_ID_CURR).sum()
        compare('bureau__'+label+'_COUNT',statuses[label],True)
    for name,(numerator,denominator) in RATIOS.items():
        ratio=(valid[numerator]/valid[denominator]).where(valid[numerator].notna()&valid[denominator].notna()&valid[denominator].gt(0))
        rg=ratio.groupby(valid.SK_ID_CURR)
        for stat,function in op.items():compare('bureau__'+name+'_'+stat,getattr(rg,function)(),stat=='COUNT_KNOWN')
    past_due=valid.CREDIT_DAY_OVERDUE.gt(0).groupby(valid.SK_ID_CURR).sum()
    compare('bureau__PAST_DUE_COUNT',past_due,True)
    compare('bureau__ACTIVE_SHARE_AMONG_KNOWN',statuses['ACTIVE']/g.CREDIT_ACTIVE.count().replace(0,np.nan))
    compare('bureau__PAST_DUE_SHARE_AMONG_KNOWN',past_due/g.CREDIT_DAY_OVERDUE.count().replace(0,np.nan))
    ok('all_population_category_modes_ties_fixed_statuses_and_record_ratios')
    definitions=lineage['bureau_features'];assert len(definitions)==103
    assert [r['feature'] for r in definitions]==list(block)
    assert all(r['source_table']=='bureau' and r['history_source_dependencies']==['bureau'] and not r['join_only_dependencies'] and not r['uses_TARGET'] and not r['uses_evaluation_coverage'] for r in definitions)
    assert all(not any(c in ['SK_ID_CURR','SK_ID_BUREAU','TARGET'] for c in r['prediction_value_columns']) for r in definitions)
    assert all(r['time_role']=='planned_only' and r['feature'].startswith('bureau__PLANNED_') for r in definitions if 'DAYS_CREDIT_ENDDATE' in r['prediction_value_columns'])
    numeric=block.select_dtypes(include='number');assert not np.isinf(numeric.to_numpy(dtype=float)).any()
    no_source=block.bureau__HAS_RECORD.eq(0)
    for r in definitions:
        if r['empty_application_value']=='0':assert block.loc[no_source,r['feature']].eq(0).all()
        else:assert block.loc[no_source,r['feature']].isna().all()
        if r['currency_homogeneity_required_for_value']:
            bad_ids=homogeneous.index[~homogeneous]
            assert block.loc[keys.SK_ID_CURR.isin(bad_ids),r['feature']].isna().all()
    assert not protocol['training_authorized'] and not protocol['hypotheses']['H2_enabled'] and not protocol['hypotheses']['H3_enabled']
    ok('per_column_source_time_lineage_no_bureau_balance_no_labels_IDs_or_cohort_inputs')

    # Hand-computed fixture: same-currency / mixed-currency / late-only / no-record.
    rows=[]
    def loan(curr,record,currency,status,credit,debt,update,planned,fact,prolong=0):
        row={c:np.nan for c in SOURCE_COLUMNS}
        row.update({'SK_ID_CURR':curr,'SK_ID_BUREAU':record,'CREDIT_ACTIVE':status,'CREDIT_CURRENCY':currency,'DAYS_CREDIT':-100,'CREDIT_DAY_OVERDUE':0,'DAYS_CREDIT_ENDDATE':planned,'DAYS_ENDDATE_FACT':fact,'AMT_CREDIT_MAX_OVERDUE':0,'CNT_CREDIT_PROLONG':prolong,'AMT_CREDIT_SUM':credit,'AMT_CREDIT_SUM_DEBT':debt,'AMT_CREDIT_SUM_LIMIT':credit,'AMT_CREDIT_SUM_OVERDUE':0,'CREDIT_TYPE':'Consumer credit','DAYS_CREDIT_UPDATE':update,'AMT_ANNUITY':5})
        rows.append(row)
    loan(100,1,'currency 1','Active',100,40,-1,50,np.nan)
    loan(100,2,'currency 1','Closed',200,100,-2,-1,-5,1)
    loan(200,3,'currency 1','Closed',100,30,-1,-5,-10)
    loan(200,4,'currency 2','Active',100000,50000,-1,30,np.nan)
    loan(300,5,'currency 1','Bad debt',999999,888888,20,100,np.nan)
    fixture=pd.DataFrame(rows,columns=SOURCE_COLUMNS);ids=np.array([100,200,300,400]);mask=np.array([True,True,True,True,False])
    f,_=aggregate_bureau(fixture,ids,mask)
    assert f.bureau__RECORD_COUNT.tolist()==[2,2,0,0]
    assert f.bureau__HAS_RECORD.tolist()==[1,1,0,0]
    assert f.bureau__MONETARY_AGG_DEFINED.tolist()==[1,0,0,0]
    assert f.loc[0,'bureau__AMT_CREDIT_SUM_SUM']==300 and pd.isna(f.loc[1,'bureau__AMT_CREDIT_SUM_SUM'])
    assert abs(f.loc[0,'bureau__DEBT_TO_REPORTED_CREDIT_MEAN']-0.45)<1e-12
    assert abs(f.loc[1,'bureau__DEBT_TO_REPORTED_CREDIT_MEAN']-0.4)<1e-12
    assert f.loc[0,'bureau__PLANNED_CREDIT_END_DAY_MAX']==50 and f.bureau__PAST_DUE_COUNT.eq(0).all()
    assert f.loc[0,'bureau__CREDIT_ACTIVE_MODE']=='Active' and f.loc[0,'bureau__CREDIT_ACTIVE_MODE_SHARE']==0.5
    assert pd.isna(f.loc[0,'bureau__OBSERVED_ENDDATE_FACT_DAY_STD'])
    mutated=fixture.copy();mutated['AMT_CREDIT_SUM']=mutated['AMT_CREDIT_SUM'].astype('float64');mutated.loc[4,'AMT_CREDIT_SUM']=1e100;mutated.loc[4,'CREDIT_ACTIVE']='FUTURE_POISON'
    pd.testing.assert_frame_equal(f,aggregate_bureau(mutated,ids,mask)[0],check_exact=True)
    changed_ids=fixture.copy();changed_ids.SK_ID_BUREAU+=123456
    pd.testing.assert_frame_equal(f,aggregate_bureau(changed_ids,ids,mask)[0],check_exact=True)
    separately=[]
    for key in ids:
        which=fixture.SK_ID_CURR.eq(key).to_numpy()
        separately.append(aggregate_bureau(fixture.loc[which].copy(),np.array([key]),mask[which])[0])
    pd.testing.assert_frame_equal(f,pd.concat(separately,ignore_index=True),check_exact=True)
    ok('hand_calculated_fixture_late_row_poison_ID_permutation_and_application_batch_invariance')
    reject('TARGET_source_column',lambda:aggregate_bureau(fixture.assign(TARGET=1),ids,mask))
    reject('bureau_balance_source_column',lambda:aggregate_bureau(fixture.assign(MONTHS_BALANCE=-1),ids,mask))
    reject('coverage_source_column',lambda:aggregate_bureau(fixture.assign(eval_domain='both_domains'),ids,mask))
    reject('labels_argument',lambda:aggregate_bureau(fixture,ids,mask,y=[0,1,0,1]))
    bad=mask.copy();bad[-1]=True
    reject('late_update_row_permission_override',lambda:aggregate_bureau(fixture,ids,bad))
    duplicate=fixture.copy();duplicate.loc[1,'SK_ID_BUREAU']=1
    reject('duplicate_bureau_record_ID',lambda:aggregate_bureau(duplicate,ids,mask))
    reject('duplicate_root_application_ID',lambda:aggregate_bureau(fixture,np.array([100,100]),mask))
    future=fixture.copy();future.loc[0,'DAYS_ENDDATE_FACT']=10
    reject('future_actual_end_event',lambda:aggregate_bureau(future,ids,mask))
    future_origination=fixture.copy();future_origination.loc[0,'DAYS_CREDIT']=2
    reject('future_actual_credit_event',lambda:aggregate_bureau(future_origination,ids,mask))
    reject('ID_predictor',lambda:check_predictor_schema(['bureau__SK_ID_BUREAU']))
    reject('TARGET_predictor',lambda:check_predictor_schema(['bureau__TARGET']))
    reject('evaluation_group_predictor',lambda:check_predictor_schema(['eval_domain']))
    ok('illegal_label_source_time_permission_and_ID_injection_requests_rejected')
    for filename in ['bureau_contract.py','build_bureau.py','verify_bureau.py']:
        tree=ast.parse((OUT/filename).read_text(encoding='utf-8'))
        assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr in ['fit','fit_transform','train','predict','predict_proba'] for n in ast.walk(tree))
    for path,h in frozen['sources'].items():assert digest(path)==h,path
    ok('no_model_calls_no_H2_H3_V3_no_source_or_parent_changes')
    report={'status':'passed','date':'2026-11-14','checks':checks,'rejection_tests':failed,'root_rows':307511,'bureau_features':103,'combined_features':224,'bureau_categorical_modes':3,'all_B0_values_and_dtypes_preserved':True,'eligible_labeled_bureau_records':1465308,'bureau_covered_applications':263490,'no_bureau_applications_retained':44021,'mixed_currency_applications':934,'training_performed':False,'H1_gain_evaluated':False,'H2_H3_V3_executed':False,'limitations':['Currency-homogeneity gating is a conservative modeling convention; common-currency codes do not prove identical economic units across applicants.','Precomputation is legitimate here only because every aggregation is fixed, label-free and local to a single application.','Upstream snapshot completeness and calendar/true-customer generalization remain unproven.']}
    dump(OUT/'verification.json',report)
    assert json.loads((OUT/'verification.json').read_text(encoding='utf-8'))['status']=='passed'
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
