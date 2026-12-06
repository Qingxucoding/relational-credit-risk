"""No refitting: verify each persisted pipeline against its frozen training rows."""
import logistic_support as support
from logistic_support import ROOT,digest,rows_digest,state,state_digest,metrics,independent_training_state_check,write_json
from pathlib import Path
import gc
import json
import sys
import numpy as np
import pandas as pd
import joblib
import threadpoolctl
from b0_contract import load_b0

OUT=Path(__file__).resolve().parent;B0=ROOT/'stage3/B0_v1';PARENT=ROOT/'stage2'


def main():
    if sys.flags.optimize:raise RuntimeError('Run without -O')
    spec=json.loads((OUT/'run_spec.json').read_text(encoding='utf-8'))
    result=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
    manifest=json.loads((OUT/'output_manifest.json').read_text(encoding='utf-8'))
    for name,entry in manifest['artifacts'].items():assert digest(OUT/name)==entry['sha256'],name
    for path,h in spec['input_sha256'].items():assert digest(path)==h,path
    for name,h in spec['code_sha256'].items():assert digest(OUT/name)==h,name
    x=load_b0(B0);schema=json.loads((B0/'feature_schema.json').read_text(encoding='utf-8'))
    categorical=schema['categorical_columns'];numeric=[c for c in x if c not in categorical]
    keys=pd.read_csv(B0/'B0_row_keys.csv')
    labels=pd.read_csv(ROOT/'data/raw/application_train.csv',usecols=['SK_ID_CURR','TARGET'])
    np.testing.assert_array_equal(keys.SK_ID_CURR,labels.SK_ID_CURR);y=labels.TARGET.to_numpy();del labels
    folds=np.load(PARENT/'nested_fold_indices.npz',allow_pickle=False)
    records=pd.read_csv(OUT/'fit_metrics.csv')
    assert len(records)==20 and set(records.role)=={'inner','outer'}
    seen=np.zeros(len(x),dtype=np.int8);assembled=np.full(len(x),np.nan);verified=[]
    with threadpoolctl.threadpool_limits(limits=2):
        for outer in range(1,6):
            for inner in [1,2,3,None]:
                fit_id=f'outer_{outer}_inner_{inner}' if inner else f'outer_{outer}'
                prefix=f'outer_{outer}_inner_{inner}' if inner else f'outer_{outer}'
                tr=folds[prefix+'_train_idx'];va=folds[prefix+'_validation_idx']
                audit=json.loads((OUT/'fit_audits'/f'{fit_id}.json').read_text(encoding='utf-8'))
                assert audit['train_indices_sha256']==rows_digest(tr) and audit['validation_indices_sha256']==rows_digest(va)
                assert audit['preprocessor_fit_X_only'] and audit['validation_transformation_did_not_change_state']
                assert not np.intersect1d(tr,va).size
                pipeline=joblib.load(OUT/'models'/f'{fit_id}.joblib')
                model=pipeline.named_steps['model'];processor=pipeline.named_steps['preprocessor']
                assert model.penalty=='l2' and model.C==1.0 and model.solver=='lbfgs' and model.class_weight is None
                assert model.tol==0.0001 and model.fit_intercept
                median=processor.named_transformers_['numeric'].named_steps['median'];scale=processor.named_transformers_['numeric'].named_steps['standardize']
                cat=processor.named_transformers_['categorical'];onehot=cat.named_steps['onehot']
                assert median.strategy=='median' and median.add_indicator and median.keep_empty_features
                assert scale.with_mean and scale.with_std
                assert cat.named_steps['missing'].strategy=='constant' and cat.named_steps['missing'].fill_value=='__MISSING__'
                assert onehot.min_frequency==0.001 and onehot.handle_unknown=='infrequent_if_exist' and onehot.drop is None and onehot.sparse_output
                learned=independent_training_state_check(processor,x.iloc[tr],numeric,categorical)
                assert state_digest(learned)==audit['fit_state_sha256']==state_digest(audit['fit_state'])
                saved=np.load(OUT/'validation_predictions'/f'{fit_id}.npz',allow_pickle=False)
                np.testing.assert_array_equal(saved['row_index'],va)
                predicted=pipeline.predict_proba(x.iloc[va])[:,1]
                np.testing.assert_allclose(predicted,saved['probability'],rtol=1e-12,atol=1e-12)
                assert state_digest(state(processor))==audit['fit_state_sha256']
                score=metrics(y[va],predicted)
                for key,value in score.items():assert abs(value-audit['metrics'][key])<1e-12
                row=records.loc[records.fit_id==fit_id].iloc[0]
                for key,value in score.items():assert abs(value-row[key])<1e-12
                names=learned['output_feature_names']
                indicator='numeric__missingindicator_app__DAYS_EMPLOYED'
                original='numeric__app__DAYS_EMPLOYED_ANOMALY'
                assert indicator in names and original in names
                sample=processor.transform(x.iloc[va[:128]])
                np.testing.assert_allclose(sample[:,names.index(indicator)].toarray(),sample[:,names.index(original)].toarray(),rtol=1e-12,atol=1e-12)
                if inner is None:seen[va]+=1;assembled[va]=predicted
                verified.append({'fit_id':fit_id,'training_only_preprocessor_statistics':True,'training_only_categories_and_rare_threshold':True,'predictions_reproduced':True,'metrics_reproduced':True,'converged':audit['converged']})
                print(json.dumps({'verified':fit_id,'roc_auc':score['roc_auc']},ensure_ascii=False),flush=True)
                del pipeline,processor,learned,predicted,sample;gc.collect()
    assert np.all(seen==1) and np.isfinite(assembled).all()
    oof=pd.read_csv(OUT/'outer_oof_predictions.csv',float_precision='round_trip')
    assert len(oof)==307511 and oof.SK_ID_CURR.is_unique and 'TARGET' not in oof
    np.testing.assert_array_equal(oof.SK_ID_CURR,keys.SK_ID_CURR)
    np.testing.assert_allclose(oof.probability_target1,assembled,rtol=0,atol=1e-15)
    outer=records[records.role=='outer']
    assert abs(result['outer_mean_roc_auc']-outer.roc_auc.mean())<1e-12
    assert abs(result['outer_sample_sd_roc_auc']-outer.roc_auc.std(ddof=1))<1e-12
    for key,value in metrics(y,assembled).items():assert abs(result['pooled_outer_oof'][key]-value)<1e-12
    assert spec['model']['class_weight'] is None and spec['model']['sample_weight'] is None
    assert not result['LightGBM_trained'] and not result['H2_H3_V3_executed'] and not result['full_population_deployment_model_trained']
    for path,h in spec['input_sha256'].items():assert digest(path)==h
    report={'status':'passed','verified_real_data_fits':len(verified),'fits':verified,'outer_validation_once_per_application':True,'preprocessors_fit_with_X_only_on_canonical_training_rows':True,'all_medians_scales_vocabularies_and_infrequent_groups_independently_recomputed_from_training_X':True,'all_saved_predictions_and_scores_reproduced':True,'class_weight':None,'fixed_C':1.0,'preflight':json.loads((OUT/'preflight_checks.json').read_text(encoding='utf-8')),'all_20_fits_converged':all(x['converged'] for x in verified),'employment_indicator_duplicate_retained_and_verified':True,'LightGBM_trained':False,'limitations':['This verifies the implemented folds and pipeline; it does not establish time-based or true-customer generalization.','The five fold scores are correlated; their sample SD is descriptive, not a confidence interval.']}
    write_json(OUT/'verification.json',report)
    assert json.loads((OUT/'verification.json').read_text(encoding='utf-8'))['status']=='passed'
    print(json.dumps({k:v for k,v in report.items() if k not in {'fits','preflight'}},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
