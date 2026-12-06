"""Reuse the audited protocol byte-for-byte except source/schema metadata."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
TEMPLATE=ROOT/'experiments/B0_plus_previous_application_lightgbm_cpu_v1'


def main():
    for source,width in [('bureau_balance',151),('POS_CASH_balance',160),('credit_card_balance',250)]:
        out=ROOT/f'experiments/B0_plus_{source}_lightgbm_cpu_v1';out.mkdir(exist_ok=False)
        support=(TEMPLATE/'lgbm_support.py').read_bytes();(out/'lgbm_support.py').write_bytes(support)
        for name in ['run_lightgbm.py','verify_lightgbm.py']:
            code=(TEMPLATE/name).read_text(encoding='utf-8')
            code=code.replace('previous_application',source).replace('H1_batch2_tools','H1_batch3_tools').replace('H1_batch2_v1','H1_batch3_v1')
            code=code.replace('2026-11-14','2026-11-16').replace('(307511,305)',f'(307511,{width})').replace('==305',f'=={width}').replace('len(cats)==32','len(cats)==17').replace('32 native categorical columns','17 native categorical columns')
            marker="    batch=json.loads(batch_path.read_text(encoding='utf-8'))\n"
            assert code.count(marker)==1
            code=code.replace(marker,marker+"    for path,h in batch['shared_protocol_sha256'].items():assert digest(path)==h,path\n")
            assert 'H1_batch2' not in code and 'previous_application' not in code and '==305' not in code
            compile(code,str(out/name),'exec');(out/name).write_text(code,encoding='utf-8')
        assert (out/'lgbm_support.py').read_bytes()==support
        print(json.dumps({'prepared_code':out.name,'features':width,'categorical_columns':17}))


if __name__=='__main__':main()
