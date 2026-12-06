"""Prepare seven unchanged-parameter learners, with equivalent lower-copy slicing."""
from pathlib import Path
import json
from full_contract import ROOT,VARIANTS

TEMPLATE=ROOT/'experiments/B0_plus_credit_card_balance_lightgbm_cpu_v1'


def once(code,old,new):
    assert code.count(old)==1,(old,code.count(old));return code.replace(old,new)


def main():
    for variant in VARIANTS:
        out=ROOT/f'experiments/{variant}_lightgbm_cpu_v1';out.mkdir(exist_ok=False)
        support=(TEMPLATE/'lgbm_support.py').read_text(encoding='utf-8')
        support=once(support,'    result=x.copy()','    result=x.copy(deep=False)  # pandas 3 copy-on-write; values and dtypes unchanged')
        (out/'lgbm_support.py').write_text(support,encoding='utf-8')
        for filename in ['run_lightgbm.py','verify_lightgbm.py']:
            code=(TEMPLATE/filename).read_text(encoding='utf-8')
            code=code.replace("sys.path.insert(0,str(ROOT/'stage3/H1_batch3_tools'))\nfrom source_contract import load_table", "sys.path.insert(0,str(ROOT/'stage3/Full_ablation_tools'))\nfrom full_contract import load_variant")
            code=code.replace("FEATURES=ROOT/'stage3/B0_plus_credit_card_balance_v1'", "FEATURES=ROOT/'stage3/FeatureFull_v1'")
            marker="OUT=Path(__file__).resolve().parent;FEATURES=ROOT/'stage3/FeatureFull_v1';PARENT=ROOT/'stage2';REFERENCE=ROOT/'experiments/B0_lightgbm_cpu_v1'"
            code=once(code,marker,marker+f"\nVARIANT={variant!r}")
            code=code.replace('load_table(FEATURES)','load_variant(FEATURES,VARIANT)')
            code=code.replace("FEATURES/'feature_schema.json'", "FEATURES/'specifications'/f'{VARIANT}.json'")
            code=code.replace("schema['combined_categorical_columns']", "schema['categorical_columns']")
            code=code.replace("FEATURES/'combined_features.csv.gz'", "FEATURES/'FeatureFull.pkl'")
            code=code.replace("'version':'B0_plus_credit_card_balance_lightgbm_cpu_v1'", "'version':OUT.name")
            code=code.replace("'input':'frozen B0_plus_credit_card_balance_v1, unchanged B0 subset and V2 indices'", "'input':f'frozen FeatureFull_v1::{VARIANT}, exact frozen block values and V2 indices'")
            code=code.replace("'active_history_sources':['credit_card_balance']", "'active_history_sources':schema['active_history_sources'],'feature_specification':VARIANT,'removed_source':schema['removed_source'],'feature_count':len(schema['feature_order'])")
            code=code.replace('frozen B0 plus credit_card_balance numeric values and NaN','unchanged frozen block numeric values and NaN')
            code=code.replace("'17 native categorical columns;", "f\"{len(cats)} native categorical columns;").replace("native missing',", 'native missing\",')
            code=code.replace('x.shape==(307511,250) and len(cats)==17', "x.shape==(307511,len(schema['feature_order'])) and cats==schema['categorical_columns']")
            code=code.replace('model.n_features_in_==250', "model.n_features_in_==len(schema['feature_order'])")
            code=code.replace("b0_manifest['sources']", "b0_manifest['parent_freeze_sha256']")
            code=code.replace('experiments/H1_batch3_v1/batch_pre_registration.json','experiments/Full_ablation_v1/batch_pre_registration.json')
            code=code.replace('This compares fixed B0 and B0+ credit_card_balance feature variants under the same LightGBM protocol; other history-source redundancy is not assessed.', 'Conditional ablation compares Full and independently refitted Full-minus-source pipelines under the same protocol; differences are not causal.')
            # Select narrow series before row indexing; do not repeatedly copy a wide table per category.
            code=code.replace('x.iloc[train][col]','x[col].iloc[train]').replace('x.iloc[valid][col]','x[col].iloc[valid]')
            if filename=='run_lightgbm.py':
                code=once(code,"            vocabulary=fit_categories(x.iloc[train],cats,train,train)","            train_x=x.iloc[train];valid_x=x.iloc[valid]\n            vocabulary=fit_categories(train_x,cats,train,train)")
                code=once(code,"            xt=align_categories(x.iloc[train],vocabulary,list(x));xv=align_categories(x.iloc[valid],vocabulary,list(x))", "            xt=align_categories(train_x,vocabulary,list(x));xv=align_categories(valid_x,vocabulary,list(x))")
                code=once(code,"            unknown={c:int((x.iloc[valid][c].notna()&~x.iloc[valid][c].isin(vocabulary[c])).sum()) for c in cats}","            unknown={c:int((valid_x[c].notna()&~valid_x[c].isin(vocabulary[c])).sum()) for c in cats}\n            del train_x,valid_x;gc.collect()")
                marker="            'class_weight':None,'sample_weight':None,'parallel_fits':1"
                code=once(code,marker,"            'memory_implementation':'pandas 3 shallow copy-on-write alignment; one train/validation slice each; no numeric cast, value/category/parameter change',\n"+marker)
                code=once(code,"        dump(OUT/'run_spec.json',spec)","        spec['input_sha256'][str(FEATURES/'specifications'/f'{VARIANT}.json')]=digest(FEATURES/'specifications'/f'{VARIANT}.json')\n        dump(OUT/'run_spec.json',spec)")
            assert 'load_table(' not in code and 'B0_plus_credit_card_balance_v1' not in code and '==250' not in code
            compile(code,str(out/filename),'exec');(out/filename).write_text(code,encoding='utf-8')
        print(json.dumps({'prepared_code':out.name,'feature_specification':variant}),flush=True)


if __name__=='__main__':main()
