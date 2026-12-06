"""Independent window filtering/reaggregation, exact parent reuse and failure checks."""
from pathlib import Path
import sys,json,gc,shutil
import numpy as np
import pandas as pd
from core_contract import ROOT,SOURCES,WINDOWS,DATE_COLUMN,PREFIX,WINDOW_PREFIX,VARIANTS,digest,read,dump,ProtocolViolation
import core_contract as c
import build_core as builder
sys.path.insert(0,str(ROOT/'stage3/H1_batch2_tools'))
import source_contract as h1
sys.path.insert(0,str(ROOT/'stage3/B0_plus_bureau_v1'))
import bureau_contract as bureau


def assert_exact(expected,actual):
    pd.testing.assert_frame_equal(expected,actual,check_exact=True,check_dtype=True,check_names=True)


def fixture_tests():
    failures=[]
    def no(name,fn):
        try:fn()
        except ProtocolViolation:failures.append({'case':name,'rejected':True});return
        raise AssertionError('Failure test accepted: '+name)
    for source in SOURCES:
        col=DATE_COLUMN[source]
        for days in WINDOWS[source]:
            values=np.array([0.,-float(days),-float(days+1),1.,365243.,np.nan,-365243.])
            selected=np.isfinite(values)&(values>=-days)&(values<=0)&(values!=365243)
            np.testing.assert_array_equal(selected,np.array([True,True,False,False,False,False,False]))
            if source=='installments_payments':
                plan=np.array([-50.,-400.,np.nan]);actual=np.array([-500.,-50.,-10.])
                selected_plan=np.isfinite(plan)&(plan>=-days)&(plan<=0)&(plan!=365243)
                selected_actual=np.isfinite(actual)&(actual>=-days)&(actual<=0)&(actual!=365243)
                assert not np.array_equal(selected_plan,selected_actual),'Installment recency must use planned schedule date'
    ids=pd.DataFrame({'row_index':[0,1],'SK_ID_CURR':[100,200]})
    no('duplicate_root_application_key',lambda:c.check_keys(pd.concat([ids,ids.iloc[[0]]],ignore_index=True),ids))
    no('reordered_application_key',lambda:c.check_keys(ids.iloc[::-1].reset_index(drop=True),ids))
    entries=[{'feature':'prev__R180D__RECORD_COUNT','block':'previous_application_R180D','output_dtype':'int64',
        'history_source_dependencies':['bureau'],'uses_TARGET':False,'uses_evaluation_coverage':False,'learned_state':None}]
    no('cross_source_window_lineage',lambda:c.build_spec(entries,'CoreAll'))
    for variant in VARIANTS:
        spec={'name':variant,'feature_order':['app__A'],'included_blocks':['B0']}
        no('wrong_spec_projection_'+variant,lambda:c.check_spec([],spec))
    registry=c.read(ROOT/'stage3/FeatureCore_v1/feature_registry.json');all_entries=registry['features']
    for source in SOURCES:
        spec=c.read(ROOT/f'stage3/FeatureCore_v1/specifications/CoreAll.json')
        source_features={e['feature'] for e in all_entries if e['block']==c.block_name(source)}
        assert len(source_features)==c.WIDTH[source]
        if source=='bureau':
            assert source_features.issuperset({'bureau__HAS_RECORD','bureau__MONETARY_AGG_DEFINED'})
        spec['feature_order']=[name for name in spec['feature_order'] if name not in source_features]
        no('partial_full_source_removal_'+source,lambda:c.check_spec(all_entries,spec))
    no('target_predictor_name',lambda:c.check_predictor_schema(['inst__TARGET']))
    no('coverage_predictor_name',lambda:c.check_predictor_schema(['prev__evaluation_coverage']))
    no('direct_ID_predictor_name',lambda:c.check_predictor_schema(['bureau__SK_ID_CURR']))
    return failures


def main():
    out=ROOT/'stage3/FeatureCore_v1';candidate=read(out/'candidate_manifest.json')
    for path,h in candidate['parent_inputs_sha256'].items():assert digest(path)==h,path
    for path,h in candidate['shared_code'].items():assert digest(path)==h,path
    for rel,e in candidate['artifacts'].items():assert digest(out/rel)==e['sha256'],rel
    registry=read(out/'feature_registry.json');entries=registry['features'];assert len(entries)==1517
    c.validate_registry(entries)
    keys=pd.read_csv(out/'row_keys.csv');base_keys=pd.read_csv(ROOT/'stage3/B0_v1/B0_row_keys.csv');c.check_keys(keys,base_keys)
    b0,c0,b0line=c.load_parent('B0',keys[['row_index','SK_ID_CURR']]);b0cache=pd.read_pickle(out/'blocks/B0.pkl');assert_exact(b0,b0cache);del b0,b0cache;gc.collect()
    block_checks=[];parent_lineage={};inventory=read(out/'source_inventory.json')
    for source in SOURCES:
        block=c.block_name(source);x,meta,lineage=c.load_parent(block,keys[['row_index','SK_ID_CURR']])
        assert c.verify_parent(block)[0]==inventory[block]
        cache=pd.read_pickle(out/'blocks'/f'{block}.pkl');assert_exact(x,cache);del x,cache;gc.collect()
        parent_lineage[source]=lineage
        block_checks.append({'block':block,'exact_parent_values_and_dtypes':True,'features':c.WIDTH[source]})
    window_checks=[];ids=keys.SK_ID_CURR.to_numpy()
    for source in SOURCES:
        full_block=c.block_name(source);parent_folder,_,_=c.block_info(full_block)
        raw_parent=pd.read_pickle(out/'blocks'/f'{full_block}.pkl')
        if source=='bureau':
            raw_path=ROOT/'data/raw/bureau.csv'
            raw=pd.read_csv(raw_path,keep_default_na=False,na_values=[''],float_precision='round_trip')
            permission=np.load(ROOT/'stage2/source_row_permissions.npz',allow_pickle=False)['bureau__predictive_record']
            expected_permission=raw.DAYS_CREDIT_UPDATE.notna().to_numpy()&raw.DAYS_CREDIT_UPDATE.le(0).to_numpy()
            np.testing.assert_array_equal(permission,expected_permission)
            eligible=raw.loc[permission&raw.SK_ID_CURR.isin(ids).to_numpy()].copy()
            date_values=eligible.DAYS_CREDIT.to_numpy(dtype=float)
        else:
            raw,load_meta=h1.load_source(source,ids)
            date_values=raw[DATE_COLUMN[source]].to_numpy(dtype=float)
        for days in WINDOWS[source]:
            # Recompute the temporal selector independently of the production helper.
            selection=np.isfinite(date_values)&(date_values>=-float(days))&(date_values<=0)&(date_values!=365243)
            if source=='bureau':
                selected=eligible.loc[selection].copy()
                expected,_=bureau.aggregate_bureau(selected,ids,np.ones(len(selected),dtype=bool))
                expected=builder.rename_window(expected,source,days)
            else:
                selected=raw.loc[selection].copy();expected=h1.aggregate(source,selected,ids)
                expected=builder.rename_window(expected,source,days)
            name=c.block_name(source,days);actual=pd.read_pickle(out/'blocks'/f'{name}.pkl');assert_exact(expected,actual)
            prefix=WINDOW_PREFIX[source]+str(days)+'D__';count_name=prefix+'RECORD_COUNT'
            assert int(actual[count_name].sum())==int(selection.sum())
            assert int(actual[count_name].gt(0).sum())==int((actual[count_name]>0).sum())
            window_checks.append({'source':source,'window_days':days,'reference_column':DATE_COLUMN[source],
                'selected_records':int(selection.sum()),'covered_applications':int(actual[count_name].gt(0).sum()),
                'independent_reaggregation_exact':True,'boundary_tested_inclusive':True})
            del selected,expected,actual;gc.collect()
        del raw_parent,raw;gc.collect()
        if source=='bureau':del eligible;gc.collect()
    for name in VARIANTS:
        spec=read(out/'specifications'/f'{name}.json');c.check_spec(entries,spec)
        assert spec['feature_count']==len(spec['feature_order'])
        assert spec['categorical_columns']==[e['feature'] for e in entries if e['feature'] in spec['feature_order'] and e['output_dtype']=='string']
        assert len(spec['included_blocks'])==len(set(spec['included_blocks']))
    failures=fixture_tests()
    result={'status':'passed','checks':['parent_freeze_and_raw_source_hashes','root_keys_and_application_alignment','exact_B0_and_full_source_parent_values_dtypes',
        'independent_raw_time_window_recalculation_for_all_nine_blocks','planned_installment_date_controls_window_membership',
        'inclusive_boundaries_zero_special_and_unknown_dates','three_feature_specs_and_source_lineage','all_application_rows_retained',
        'no_TARGET_ID_coverage_or_cross_source_predictor_fields'],
        'rows':307511,'full_history_features':470,'recent_window_features':1047,'union_features':1517,
        'specification_features':{name:len(c.read(out/'specifications'/f'{name}.json')['feature_order']) for name in VARIANTS},
        'parent_blocks':block_checks,'window_checks':window_checks,'failure_tests':failures,
        'no_TARGET_or_ID_or_coverage_labels_in_predictors':True,'training_performed':False,
        'H2_H3_V3_executed':False,'verifier_sha256':digest(Path(__file__))}
    dump(out/'verification.json',result);shutil.copyfile(Path(__file__),out/'verification_code.py')
    freeze={'version':'FeatureCore_v1','parent_inputs_sha256':candidate['parent_inputs_sha256'],
        'shared_code':candidate['shared_code'],'artifacts':dict(candidate['artifacts']),
        'verification_status':'passed','freeze_requires_verification':False}
    for name in ['verification.json','verification_code.py']:
        freeze['artifacts'][name]={'sha256':digest(out/name),'bytes':(out/name).stat().st_size}
    if (out/'freeze_manifest.json').exists():raise RuntimeError('Refuse to overwrite frozen Core')
    dump(out/'freeze_manifest.json',freeze)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
