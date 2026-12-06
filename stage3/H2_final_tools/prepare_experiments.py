"""Prepare three Core runs from the audited Full run implementation."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
TEMPLATE=ROOT/'experiments/Full_lightgbm_cpu_v1'
VARIANTS=['CoreAll','CoreRecent','CoreAll_plus_Recent']


def once(code,old,new):
    assert code.count(old)==1,(old,code.count(old));return code.replace(old,new)


def main():
    for variant in VARIANTS:
        out=ROOT/f'experiments/{variant}_lightgbm_cpu_v1'
        if out.exists():
            if (out/'run_spec.json').exists() or list((out/'fit_audits').glob('*.json')) if (out/'fit_audits').exists() else False:
                raise RuntimeError('Refusing to overwrite a registered/trained Core run: '+variant)
        else:out.mkdir()
        support=(TEMPLATE/'lgbm_support.py').read_bytes();(out/'lgbm_support.py').write_bytes(support)
        for filename in ['run_lightgbm.py','verify_lightgbm.py']:
            code=(TEMPLATE/filename).read_text(encoding='utf-8')
            code=code.replace("sys.path.insert(0,str(ROOT/'stage3/Full_ablation_tools'))\nfrom full_contract import load_variant", "sys.path.insert(0,str(ROOT/'stage3/H2_final_tools'))\nfrom core_contract import load_variant")
            code=code.replace("FEATURES=ROOT/'stage3/FeatureFull_v1'", "FEATURES=ROOT/'stage3/FeatureCore_v1'")
            code=code.replace("VARIANT='Full'",f"VARIANT={variant!r}")
            code=code.replace("experiments/Full_ablation_v1/batch_pre_registration.json","experiments/H2_core_v1/batch_pre_registration.json")
            code=code.replace("b0_manifest['parent_freeze_sha256']","b0_manifest['parent_inputs_sha256']")
            code=code.replace("'FeatureFull.pkl'","'not_a_single_feature_matrix.pkl'")
            code=code.replace("'frozen FeatureFull_v1::", "'frozen FeatureCore_v1::")
            code=code.replace("'removed_source':schema['removed_source']", "'removed_or_replaced_full_history_sources':schema['removed_or_replaced_full_history_sources']")
            code=code.replace('Conditional ablation compares Full and independently refitted Full-minus-source pipelines under the same protocol; differences are not causal.',
                'H2 compares CoreAll, CoreRecent and CoreAll plus Recent with separately selected inner rounds; differences are descriptive and not causal.')
            if filename=='run_lightgbm.py':
                code=once(code,"'input_sha256':{str(FEATURES/'freeze_manifest.json'):digest(FEATURES/'freeze_manifest.json'),str(FEATURES/'not_a_single_feature_matrix.pkl'):digest(FEATURES/'not_a_single_feature_matrix.pkl'),str(FEATURES/'row_keys.csv'):digest(FEATURES/'row_keys.csv'),",
                    "'input_sha256':{str(FEATURES/'freeze_manifest.json'):digest(FEATURES/'freeze_manifest.json'),str(FEATURES/'row_keys.csv'):digest(FEATURES/'row_keys.csv'),**{str(FEATURES/'blocks'/f'{block}.pkl'):digest(FEATURES/'blocks'/f'{block}.pkl') for block in schema['included_blocks']},")
            code=code.replace("'H2','H3','V3'", "'H3','V3'")
            assert 'FeatureFull' not in code and 'Full_ablation' not in code and 'not_a_single_feature_matrix' not in code
            compile(code,str(out/filename),'exec');(out/filename).write_text(code,encoding='utf-8')
        print(json.dumps({'prepared_code':out.name,'features':len(json.loads((ROOT/'stage3/FeatureCore_v1/specifications'/f'{variant}.json').read_text(encoding='utf-8'))['feature_order'])}),flush=True)


if __name__=='__main__':main()
