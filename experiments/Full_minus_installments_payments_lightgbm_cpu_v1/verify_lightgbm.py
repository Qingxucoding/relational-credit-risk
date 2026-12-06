"""Read back all saved LightGBM fits; never refit or choose a baseline."""
import lgbm_support as support
from lgbm_support import ROOT,digest,row_digest,state_digest,dump,align_categories,metrics,choose_rounds
from pathlib import Path
import gc,json,sys
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib,threadpoolctl
sys.path.insert(0,str(ROOT/'stage3/Full_ablation_tools'))
from full_contract import load_variant

OUT=Path(__file__).resolve().parent;FEATURES=ROOT/'stage3/FeatureFull_v1';PARENT=ROOT/'stage2';REFERENCE=ROOT/'experiments/B0_lightgbm_cpu_v1'
VARIANT='Full_minus_installments_payments'


def main():
    if sys.flags.optimize:raise RuntimeError('Run without -O')
    spec=json.loads((OUT/'run_spec.json').read_text(encoding='utf-8'))
    result=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
    batch_path=ROOT/'experiments/Full_ablation_v1/batch_pre_registration.json'
    assert digest(batch_path)==result['batch_pre_registration_sha256']
    batch=json.loads(batch_path.read_text(encoding='utf-8'))
    for path,h in batch['shared_protocol_sha256'].items():assert digest(path)==h,path
    assert digest(OUT/'run_spec.json')==batch['runs'][OUT.name]['run_spec_sha256']
    manifest=json.loads((OUT/'output_manifest.json').read_text(encoding='utf-8'))
    for name,entry in manifest['artifacts'].items():assert digest(OUT/name)==entry['sha256'],name
    for path,h in spec['input_sha256'].items():assert digest(path)==h,path
    for name,h in spec['code_sha256'].items():assert digest(OUT/name)==h,name
    x=load_variant(FEATURES,VARIANT);schema=json.loads((FEATURES/'specifications'/f'{VARIANT}.json').read_text(encoding='utf-8'));cats=schema['categorical_columns']
    keys=pd.read_csv(FEATURES/'row_keys.csv');source=ROOT/'data/raw/application_train.csv'
    labels=pd.read_csv(source,usecols=['SK_ID_CURR','TARGET']);np.testing.assert_array_equal(keys.SK_ID_CURR,labels.SK_ID_CURR);y=labels.TARGET.to_numpy();del labels
    indices=np.load(PARENT/'nested_fold_indices.npz',allow_pickle=False)
    selection=json.loads((OUT/'selected_rounds.json').read_text(encoding='utf-8'))
    table=pd.read_csv(OUT/'fit_metrics.csv');assert len(table)==20 and table.fit_id.is_unique
    assembled=np.full(len(x),np.nan);visits=np.zeros(len(x),dtype=np.int8);verified=[]
    with threadpoolctl.threadpool_limits(limits=2):
        for outer in range(1,6):
            inner_best=[]
            for inner in [1,2,3,None]:
                name=f'outer_{outer}_inner_{inner}' if inner else f'outer_{outer}'
                train=indices[name+'_train_idx'];valid=indices[name+'_validation_idx'];ov=indices[f'outer_{outer}_validation_idx']
                assert not np.intersect1d(train,valid).size
                if inner:assert not np.intersect1d(np.r_[train,valid],ov).size
                a=json.loads((OUT/'fit_audits'/f'{name}.json').read_text(encoding='utf-8'))
                assert a['train_index_sha256']==row_digest(train) and a['validation_index_sha256']==row_digest(valid)
                assert a['vocabulary_fit_X_only'] and a['validation_did_not_change_vocabulary']
                for rel,h in a['artifact_sha256'].items():assert digest(OUT/rel)==h
                vocab=a['vocabulary']
                for col in cats:assert vocab[col]==sorted(x[col].iloc[train].dropna().unique().tolist())
                assert state_digest(vocab)==a['vocabulary_sha256']
                bundle=joblib.load(OUT/'models'/f'{name}.joblib');model=bundle['model']
                assert bundle['vocabulary']==vocab and bundle['feature_order']==list(x) and bundle['categorical_columns']==cats
                p=model.get_params()
                reference_audit=json.loads((REFERENCE/'fit_audits'/f'{name}.json').read_text(encoding='utf-8'))
                original_parameters=reference_audit['estimator_parameters'].copy();actual_parameters=p.copy()
                original_parameters.pop('n_estimators');actual_parameters.pop('n_estimators')
                assert actual_parameters==original_parameters, 'An unapproved learning parameter changed'
                assert p['learning_rate']==0.05 and p['num_leaves']==31 and p['min_child_samples']==50
                assert p['class_weight'] is None and p['n_jobs']==2 and p['device_type']=='cpu'
                assert 'max_iter' not in p
                assert model.n_features_in_==len(schema['feature_order']) and model.booster_.feature_name()==list(x) and model.classes_.tolist()==[0,1]
                assert model.booster_.pandas_categorical==[vocab[c] for c in cats]
                history=json.loads((OUT/'evaluation_history'/f'{name}.json').read_text(encoding='utf-8'))
                rounds=int(a['prediction_rounds'])
                if inner:
                    assert p['n_estimators']==a['requested_rounds']==2000
                    assert set(history)=={'inner_validation'} and set(history['inner_validation'])=={'auc'}
                    auc=np.asarray(history['inner_validation']['auc'])
                    assert np.isfinite(auc).all() and rounds==int(auc.argmax()+1)==model.best_iteration_
                    assert 1<=rounds<=2000 and len(auc)<=2000
                    assert len(auc)==2000 or len(auc)-rounds==100
                    inner_best.append(rounds)
                else:
                    assert not history and not model.evals_result_ and a['outer_eval_set_supplied'] is False
                    assert selection[str(outer)]['inner_best_iterations']==inner_best
                    assert choose_rounds(inner_best)==selection[str(outer)]['outer_refit_rounds']==rounds==p['n_estimators']
                    assert model.booster_.current_iteration()==rounds
                    assert int(model.booster_.params['num_iterations'])==rounds
                transformed=align_categories(x.iloc[valid],vocab,list(x))
                # Verify mapping independently against pandas' explicit training categories.
                for col in cats:
                    expected=pd.Categorical(x[col].iloc[valid],categories=vocab[col],ordered=False)
                    np.testing.assert_array_equal(transformed[col].cat.codes.to_numpy(),expected.codes)
                    unseen=x[col].iloc[valid].notna()&~x[col].iloc[valid].isin(vocab[col])
                    assert int(unseen.sum())==a['unknown_validation_counts'][col]
                    assert (transformed.loc[unseen,col].cat.codes==-1).all()
                probability=model.predict_proba(transformed,num_iteration=rounds)[:,1]
                native=lgb.Booster(model_str=(OUT/'models'/f'{name}.txt').read_text(encoding='utf-8'))
                np.testing.assert_allclose(native.predict(transformed,num_iteration=rounds,num_threads=2),probability,rtol=1e-12,atol=1e-12)
                assert native.current_iteration()==rounds
                saved=np.load(OUT/'validation_predictions'/f'{name}.npz',allow_pickle=False)
                np.testing.assert_array_equal(saved['row_index'],valid)
                np.testing.assert_allclose(saved['probability'],probability,rtol=1e-12,atol=1e-12)
                score=metrics(y[valid],probability)
                for key,value in score.items():assert abs(value-a['record'][key])<1e-12
                if inner:assert abs(score['roc_auc']-max(history['inner_validation']['auc']))<1e-12
                if inner is None:assembled[valid]=probability;visits[valid]+=1
                verified.append({'fit_id':name,'fold_scope_verified':True,'train_only_category_vocabulary_verified':True,'early_stopping_or_median_rounds_verified':True,'native_and_joblib_predictions_reproduced':True,'scores_reproduced':True})
                print(json.dumps({'verified':name,'rounds':rounds,'roc_auc':score['roc_auc']},ensure_ascii=False),flush=True)
                del bundle,model,native,transformed,probability;gc.collect()
    assert np.all(visits==1) and np.isfinite(assembled).all()
    oof=pd.read_csv(OUT/'outer_oof_predictions.csv',float_precision='round_trip')
    assert len(oof)==307511 and oof.SK_ID_CURR.is_unique and 'TARGET' not in oof
    np.testing.assert_array_equal(oof.SK_ID_CURR,keys.SK_ID_CURR)
    np.testing.assert_allclose(oof.probability_target1,assembled,rtol=0,atol=1e-15)
    outer=table[table.role=='outer']
    assert abs(outer.roc_auc.mean()-result['outer_mean_roc_auc'])<1e-12
    assert abs(outer.roc_auc.std(ddof=1)-result['outer_sample_sd_roc_auc'])<1e-12
    for key,value in metrics(y,assembled).items():assert abs(value-result['pooled_outer_oof'][key])<1e-12
    assert not result['source_variant_promoted_for_user'] and not result['H2_H3_V3_executed'] and not result['full_population_deployment_model_trained']
    for path,h in spec['input_sha256'].items():assert digest(path)==h
    report={'status':'passed','verified_real_data_fits':len(verified),'fits':verified,'outer_validation_once_per_application':True,'train_only_vocabularies_verified':True,'all_learning_parameters_match_B0_except_protocol_selected_rounds':True,'all_15_inner_best_iterations_and_patience_verified':True,'all_5_median_round_refits_verified':True,'outer_eval_sets_and_outer_early_stopping_absent':True,'native_text_and_joblib_predictions_reproduced':True,'all_predictions_and_metrics_reproduced':True,'preflight':json.loads((OUT/'preflight_checks.json').read_text(encoding='utf-8')),'source_variant_promoted_for_user':False,'H2_H3_V3_executed':False,'limitations':['Conditional ablation compares Full and independently refitted Full-minus-source pipelines under the same protocol; differences are not causal.','Random nested CV does not prove time-based or true-customer generalization.','Repeatedly changing configurations after observing outer scores would create selection optimism.']}
    dump(OUT/'verification.json',report);assert json.loads((OUT/'verification.json').read_text(encoding='utf-8'))['status']=='passed'
    print(json.dumps({k:v for k,v in report.items() if k not in {'fits','preflight'}},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
