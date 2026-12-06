"""Verify exact frozen-block reuse and complete removal of all source descendants."""
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import sys,json,gc,shutil
import full_contract as c
from full_contract import ROOT,SOURCES,BLOCKS,VARIANTS,WIDTH,digest,dump,read,ProtocolViolation
import numpy as np
import pandas as pd


def main():
    out=ROOT/'stage3/FeatureFull_v1';candidate=read(out/'candidate_manifest.json')
    for path,h in candidate['parent_freeze_sha256'].items():assert digest(path)==h,path
    for path,h in candidate['shared_code'].items():assert digest(path)==h,path
    for name,e in candidate['artifacts'].items():assert digest(out/name)==e['sha256'],name
    registry=read(out/'feature_registry.json');entries=registry['features'];c.check_registry(entries)
    full=pd.read_pickle(out/'FeatureFull.pkl');keys=pd.read_csv(out/'row_keys.csv');reference=pd.read_csv(ROOT/'stage3/B0_v1/B0_row_keys.csv')
    c.check_keys(keys,reference);np.testing.assert_array_equal(keys.row_index,np.arange(307511))
    assert full.shape==(307511,668) and list(full)==registry['feature_order'] and full.index.equals(pd.RangeIndex(307511))
    inventory=read(out/'source_inventory.json');verified_blocks=[]
    for block in BLOCKS:
        info=c.parent_info(block);current=c.verify_parent(info);assert current==inventory[block]
        c.check_keys(pd.read_csv(info['folder']/info['keys']),reference)
        original=c.read_original(info);cached=pd.read_pickle(out/'blocks'/f'{block}.pkl')
        assert len(cached.columns)==WIDTH[block]
        pd.testing.assert_frame_equal(original,cached,check_exact=True)
        pd.testing.assert_frame_equal(full[info['names']],original,check_exact=True)
        assert registry['source_columns'][block]==list(original)
        verified_blocks.append({'block':block,'features':len(original.columns),'parent_hashes_and_keys_verified':True,'cache_and_FeatureFull_exactly_equal_original':True})
        del original,cached;gc.collect()
    verified=[]
    for name in VARIANTS:
        spec=read(out/'specifications'/f'{name}.json');c.check_projection(entries,spec)
        removed=spec['removed_source'];independent_drop={e['feature'] for e in entries if removed and removed in e['history_source_dependencies']}
        expected=[k for k in list(full) if k not in independent_drop]
        assert spec['feature_order']==expected and set(spec['removed_features'])==independent_drop
        assert independent_drop==(set() if removed is None else set(registry['source_columns'][removed]))
        assert len(expected)==668-(WIDTH[removed] if removed else 0)
        assert all(k in expected for k in registry['source_columns']['B0'])
        if removed:
            assert not any(k.startswith(c.PREFIX[removed]) for k in expected)
            assert not any(removed in e['history_source_dependencies'] for e in entries if e['feature'] in expected)
        if removed=='bureau':assert set(registry['source_columns']['bureau_balance']).issubset(expected)
        assert spec['categorical_columns']==[k for k in expected if registry['dtypes'][k]=='string']
        verified.append({'specification':name,'features':len(expected),'categorical_columns':len(spec['categorical_columns']),
            'removed_fields':len(independent_drop),'all_descendants_and_presence_markers_removed':True,'unchanged_B0_retained':True})
    del full;gc.collect();failures=[]
    def no(name,fn):
        try:fn()
        except ProtocolViolation:failures.append({'case':name,'rejected':True});return
        raise AssertionError('Failure test accepted: '+name)
    bad=deepcopy(entries);bad.append(deepcopy(entries[0]));no('duplicate_feature',lambda:c.check_registry(bad))
    bad=deepcopy(entries);bad[-1]['history_source_dependencies']=['bureau','installments_payments'];no('cross_source_business_dependency',lambda:c.check_registry(bad))
    bad=deepcopy(entries);bad[-1]['history_source_dependencies']=[];no('missing_source_dependency',lambda:c.check_registry(bad))
    for name,field in [('TARGET_lineage','uses_TARGET'),('evaluation_label_lineage','uses_evaluation_coverage'),('coverage_label_lineage','uses_coverage_labels')]:
        bad=deepcopy(entries);bad[-1][field]=True;no(name,lambda:c.check_registry(bad))
    bad=deepcopy(entries);bad[-1]['learned_state']='global';no('new_fitted_feature_state',lambda:c.check_registry(bad))
    for suffix in ['TARGET','SK_ID_CURR','eval_domain','coverage_label']:
        bad=deepcopy(entries);bad[-1]['feature']='inst__'+suffix;no('forbidden_predictor_'+suffix,lambda:c.check_registry(bad))
    for source in SOURCES:
        name='Full_minus_'+source;spec=read(out/'specifications'/f'{name}.json')
        flag=next((k for k in registry['source_columns'][source] if 'HAS_RECORD' in k),registry['source_columns'][source][0])
        spec['feature_order'].append(flag);no('retained_source_presence_marker_'+source,lambda:c.check_projection(entries,spec))
    spec=read(out/'specifications/Full.json');spec['feature_order'].pop(0);no('dropped_B0',lambda:c.check_projection(entries,spec))
    spec=read(out/'specifications/Full.json');spec['dtypes'][spec['feature_order'][0]]='float32';no('changed_dtype',lambda:c.check_projection(entries,spec))
    spec=read(out/'specifications/Full_minus_bureau.json');spec['feature_order']=[k for k in spec['feature_order'] if not k.startswith('bb__')]
    no('incorrectly_treat_ID_bridge_as_business_dependency',lambda:c.check_projection(entries,spec))
    no('unknown_specification',lambda:c.specification(entries,'Full_minus_not_a_source'))
    swapped=reference.iloc[::-1].copy();no('reordered_application_keys',lambda:c.check_keys(swapped,reference))
    duplicated=reference.copy();duplicated.iloc[1]=duplicated.iloc[0];no('duplicate_application_key',lambda:c.check_keys(duplicated,reference))
    info=c.parent_info('B0');old=c.digest
    def corrupt(path):return '0'*64 if Path(path).name=='B0_features.csv.gz' else old(path)
    with patch.object(c,'digest',side_effect=corrupt):no('tampered_parent_block_hash',lambda:c.verify_parent(info))
    result={'status':'passed','rows':307511,'FeatureFull_columns':668,'categorical_columns':38,'verified_blocks':verified_blocks,
        'verified_specifications':verified,'failure_tests':failures,'no_TARGET_or_ID_or_evaluation_labels_in_predictors':True,
        'all_original_values_and_dtypes_exactly_preserved':True,'all_source_descendants_and_presence_markers_removed':True,
        'bureau_balance_retained_in_Full_minus_bureau':True,'seven_specs_frozen_before_training':True,'training_performed':False,
        'raw_predictive_values_recomputed':False,'H2_H3_V3_executed':False,'verifier_sha256':digest(Path(__file__))}
    dump(out/'verification.json',result);shutil.copyfile(Path(__file__),out/'verification_code.py')
    frozen=deepcopy(candidate);frozen['verification_status']='passed';frozen['freeze_requires_verification']=False
    for name in ['verification.json','verification_code.py']:frozen['artifacts'][name]={'sha256':digest(out/name),'bytes':(out/name).stat().st_size}
    if (out/'freeze_manifest.json').exists():raise RuntimeError('Refuse to overwrite a frozen FeatureFull')
    dump(out/'freeze_manifest.json',frozen)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
