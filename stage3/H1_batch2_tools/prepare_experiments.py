"""Prepare two independent, unchanged-protocol source experiments before fitting."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / 'experiments/B0_plus_bureau_lightgbm_cpu_v1'


def replace_once(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def main():
    for source, width, ncat in [('previous_application', 305, 32), ('installments_payments', 183, 16)]:
        out = ROOT / f'experiments/B0_plus_{source}_lightgbm_cpu_v1'
        out.mkdir(exist_ok=False)
        support = (TEMPLATE / 'lgbm_support.py').read_bytes()
        (out / 'lgbm_support.py').write_bytes(support)
        for filename in ['run_lightgbm.py', 'verify_lightgbm.py']:
            code = (TEMPLATE / filename).read_text(encoding='utf-8')
            code = code.replace("sys.path.insert(0,str(ROOT/'stage3/B0_plus_bureau_v1'))\nfrom bureau_contract import read_frozen_table", "sys.path.insert(0,str(ROOT/'stage3/H1_batch2_tools'))\nfrom source_contract import load_table")
            code = code.replace("read_frozen_table(FEATURES,'B0_plus_bureau_features.csv.gz','combined')", 'load_table(FEATURES)')
            code = code.replace("FEATURES/'B0_plus_bureau_features.csv.gz'", "FEATURES/'combined_features.csv.gz'")
            code = code.replace('B0_plus_bureau', f'B0_plus_{source}')
            code = code.replace('==224', f'=={width}').replace('(307511,224)', f'(307511,{width})').replace('len(cats)==19', f'len(cats)=={ncat}')
            code = code.replace("    assert 'bureau__CREDIT_CURRENCY_NUNIQUE' in x and 'bureau__CREDIT_CURRENCY_MISSING_COUNT' in x\n", '')
            code = code.replace("'currency_policy_confirmed_by_user':True,'currency_count_features_retained':True,", '')
            code = code.replace("'currency_count_features_retained':True,", '')
            code = code.replace("'active_history_sources':['bureau']", f"'active_history_sources':['{source}']")
            code = code.replace('B0 plus bureau', f'B0 plus {source}').replace('B0+ bureau', f'B0+ {source}')
            code = code.replace('19 native categorical columns', f'{ncat} native categorical columns')
            if filename == 'run_lightgbm.py':
                code = replace_once(code, 'def main(resume=False):', 'def main(resume=False,prepare_only=False):')
                code = replace_once(code, "    for path,h in b0_manifest['sources'].items(): assert digest(path)==h, path", "    for path,h in b0_manifest['sources'].items(): assert digest(path)==h, path\n    for path,h in b0_manifest['shared_code'].items(): assert digest(path)==h, path\n    assert b0_manifest['verification_status']=='passed'\n    bureau_spec=json.loads((ROOT/'experiments/B0_plus_bureau_lightgbm_cpu_v1/run_spec.json').read_text(encoding='utf-8'))\n    assert parameters(2000)==bureau_spec['inner_parameters']\n    assert reference_spec['early_stopping']==bureau_spec['early_stopping']")
                code = replace_once(code, "    spec_hash=digest(OUT/'run_spec.json');records=[]", "    if prepare_only:\n        print(json.dumps({'status':'prepared_without_training','experiment':OUT.name,'run_spec_sha256':digest(OUT/'run_spec.json')},ensure_ascii=False),flush=True)\n        return\n    batch_path=ROOT/'experiments/H1_batch2_v1/batch_pre_registration.json'\n    batch=json.loads(batch_path.read_text(encoding='utf-8'))\n    for run,entry in batch['runs'].items():\n        folder=ROOT/'experiments'/run\n        assert digest(folder/'run_spec.json')==entry['run_spec_sha256']\n        assert digest(ROOT/entry['feature_freeze_path'])==entry['feature_freeze_sha256']\n    spec_hash=digest(OUT/'run_spec.json');records=[]")
                code = replace_once(code, "'status':'completed','spec_sha256':spec_hash", "'status':'completed','batch_pre_registration_sha256':digest(batch_path),'spec_sha256':spec_hash")
                code = replace_once(code, "parser.add_argument('--resume',action='store_true');main(parser.parse_args().resume)", "parser.add_argument('--resume',action='store_true');parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args();main(args.resume,args.prepare_only)")
            else:
                code = replace_once(code, "    result=json.loads((OUT/'results.json').read_text(encoding='utf-8'))", "    result=json.loads((OUT/'results.json').read_text(encoding='utf-8'))\n    batch_path=ROOT/'experiments/H1_batch2_v1/batch_pre_registration.json'\n    assert digest(batch_path)==result['batch_pre_registration_sha256']\n    batch=json.loads(batch_path.read_text(encoding='utf-8'))\n    assert digest(OUT/'run_spec.json')==batch['runs'][OUT.name]['run_spec_sha256']")
            # The old source may occur only as the audited protocol-reference path.
            assert 'bureau__' not in code and 'read_frozen_table' not in code
            compile(code, str(out / filename), 'exec')
            (out / filename).write_text(code, encoding='utf-8')
        assert (out / 'lgbm_support.py').read_bytes() == support
        print(json.dumps({'prepared_code':str(out),'features':width,'categorical_columns':ncat},ensure_ascii=False))


if __name__ == '__main__':
    main()
