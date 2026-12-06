"""Read every native model, mapping, early-stop trace and OOF; never refit."""
from pathlib import Path
import sys,argparse,gc,time
from support import *
import engine
import threadpoolctl


def main(kind):
    plan=validate_batch();out=RUNS[kind];result=read(out/'results.json');spec=read(out/'run_spec.json');cfg=engine.configuration()[kind]
    verify_files(read(out/'output_manifest.json'),out)
    assert result['status']=='completed' and result['new_real_data_fits']==20 and result['run_spec_sha256']==digest(out/'run_spec.json')
    assert result['batch_sha256']==digest(BATCH/'batch_pre_registration.json')
    store=FeatureStore();y=labels(store);folds=np.load(ROOT/'stage2/nested_fold_indices.npz',allow_pickle=False)
    selection=read(out/'selected_rounds.json');all_metrics=pd.read_csv(out/'fit_metrics.csv');assert len(all_metrics)==20 and all_metrics.fit_id.is_unique
    assembled=np.full(307511,np.nan);visits=np.zeros(307511,dtype=np.uint8);checks=[]
    with threadpoolctl.threadpool_limits(limits=2):
        for outer in range(1,6):
            inner_best=[]
            for inner in [1,2,3,None]:
                name=f'outer_{outer}_inner_{inner}' if inner else f'outer_{outer}';train=folds[name+'_train_idx'];valid=folds[name+'_validation_idx'];ov=folds[f'outer_{outer}_validation_idx']
                a=read(out/'fit_audits'/f'{name}.json');mapping=read(out/'mappings'/f'{name}.json')
                assert a['run_spec_sha256']==digest(out/'run_spec.json') and a['batch_sha256']==digest(BATCH/'batch_pre_registration.json')
                assert a['train_index_sha256']==row_digest(train) and a['validation_index_sha256']==row_digest(valid)
                assert not np.intersect1d(train,valid).size
                if inner:assert not np.intersect1d(np.r_[train,valid],ov).size
                for rel,h in a['artifact_sha256'].items():assert digest(out/rel)==h,rel
                expected=store.fit_vocabulary(train,train);assert mapping['vocabulary']==expected
                assert mapping['train_index_sha256']==row_digest(train) and mapping['vocabulary_sha256']==state_digest(expected)
                assert mapping['unknown_validation_counts']==store.unknown_counts(valid,expected)
                assert mapping['feature_order']==store.names and mapping['categorical_columns']==store.cats and mapping['fit_X_only']
                assert not a['outer_labels_given_to_estimator_or_preprocessing'] and a['training_only_quantization']
                frame=store.frame(valid,expected,kind)
                native_record=read(out/'native_parameters'/f'{name}.json');history=read(out/'evaluation_history'/f'{name}.json');rounds=int(a['prediction_rounds'])
                suffix='.cbm' if kind=='catboost' else '.ubj';model=engine.load_model(kind,out/'models'/(name+suffix))
                assert native_record['model_info']['feature_names']==store.names and native_record['model_info']['tree_count']==rounds
                if kind=='catboost':
                    assert model.feature_names_==store.names and model.get_cat_feature_indices()==[store.names.index(c) for c in store.cats]
                    actual=model.get_params()
                    for key,value in cfg['parameters'].items():
                        assert key in actual,(key,actual)
                        if isinstance(value,float):assert abs(float(actual[key])-value)<1e-6,(key,actual[key],value)
                        else:assert actual[key]==value,(key,actual[key],value)
                    assert model.classes_.tolist()==[0,1] and int(model.tree_count_)==rounds
                    assert actual['thread_count']==2 and actual['task_type']=='CPU' and actual['counter_calc_method']=='SkipTest'
                    values=history['validation']['AUC'] if inner else []
                    if inner:assert actual['od_type']=='Iter' and actual['od_wait']==100 and actual['use_best_model'] is True
                    else:assert actual['use_best_model'] is False and 'validation' not in history
                else:
                    assert model.num_features()==1517 and model.feature_names==store.names and model.feature_types.count('c')==92 and model.num_boosted_rounds()==rounds
                    native=native_record['parameters']['learner'];generic=native['generic_param'];tree=native['gradient_booster']['tree_train_param']
                    assert generic['device']=='cpu' and int(generic['nthread'])==2 and int(generic['seed'])==20261114
                    assert native['objective']['name']=='binary:logistic'
                    for key in ['max_depth','max_bin','max_cat_to_onehot','max_cat_threshold']:assert int(tree[key])==cfg['parameters'][key]
                    for key,stored_key in [('eta','eta'),('min_child_weight','min_child_weight'),('reg_alpha','alpha'),('reg_lambda','lambda'),('subsample','subsample'),('colsample_bytree','colsample_bytree')]:
                        assert abs(float(tree[stored_key])-cfg['parameters'][key])<1e-6,(key,tree[stored_key])
                    values=history['inner_validation']['auc'] if inner else []
                    if inner:assert set(history)=={'inner_validation'} and set(history['inner_validation'])=={'auc'} and int(model.best_iteration)+1==rounds
                    else:assert not history
                if inner:
                    assert a['requested_iterations']==2000 and rounds==int(np.argmax(values)+1)
                    assert len(values)<=2000 and (len(values)==2000 or len(values)-rounds==100)
                    inner_best.append(rounds)
                else:
                    assert selection[str(outer)]['inner_best_iterations']==inner_best
                    assert rounds==choose_rounds(inner_best)==selection[str(outer)]['outer_refit_rounds']==a['requested_iterations']
                    assert a['outer_eval_set_supplied'] is False
                fresh=engine.prediction_matrix(kind,frame,store.cats);p=engine.predict(kind,model,fresh,rounds)
                saved=np.load(out/'predictions'/f'{name}.npz',allow_pickle=False)
                np.testing.assert_array_equal(saved['row_index'],valid);np.testing.assert_allclose(p,saved['probability'],rtol=1e-12,atol=1e-12)
                score=metrics(y[valid],p)
                for key,value in score.items():assert abs(value-a['record'][key])<2e-11,(name,key,value,a['record'][key])
                if inner:assert abs(score['roc_auc']-max(values))<2e-11
                else:assembled[valid]=p;visits[valid]+=1
                checks.append({'fit':name,'scope_mapping_quantization_audit_verified':True,'early_stopping_or_median_rounds_verified':True,
                    'native_saved_model_fresh_prediction_reproduced':True,'all_metrics_reproduced':True})
                print({'learner_verified':kind,'fit':name,'rounds':rounds,'auc':score['roc_auc']},flush=True)
                del model,frame,fresh,p,expected;gc.collect()
    assert (visits==1).all() and np.isfinite(assembled).all()
    oof=pd.read_csv(out/'outer_oof_predictions.csv',float_precision='round_trip');np.testing.assert_array_equal(oof.SK_ID_CURR,store.keys.SK_ID_CURR)
    np.testing.assert_allclose(oof.probability_target1,assembled,rtol=0,atol=1e-12)
    outer=all_metrics[all_metrics.role=='outer']
    assert abs(outer.roc_auc.mean()-result['outer_mean_roc_auc'])<1e-12 and abs(outer.roc_auc.std(ddof=1)-result['outer_sample_sd_roc_auc'])<1e-12
    for key,value in metrics(y,assembled).items():assert abs(value-result['pooled_outer_oof'][key])<2e-11
    validate_batch()
    dump(out/'verification.json',{'status':'passed','learner':kind,'verified_real_data_fits':20,'fits':checks,
        'all_20_training_side_mappings_independently_recomputed':True,'original_1517_columns_and_92_categories_preserved':True,
        'all_native_models_and_predictions_reloaded_and_reproduced':True,'all_early_stops_and_median_round_refits_verified':True,
        'outer_labels_used_only_for_scoring':True,'OOF_each_application_once':True,'device':'CPU','threads':2})
    print({'status':'passed','learner':kind,'verified_real_data_fits':20},flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');p=argparse.ArgumentParser();p.add_argument('--learner',choices=['catboost','xgboost'],required=True);main(p.parse_args().learner)
