"""Fixed 5x3 LightGBM: inner early stopping, median rounds, outer scoring only."""
import lgbm_support as support
from lgbm_support import ROOT,digest,row_digest,state_digest,dump,fit_categories,align_categories,choose_rounds,parameters,metrics,memory_mib
from pathlib import Path
import argparse,gc,json,sys,time,threading,warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import sklearn,scipy,joblib,threadpoolctl
sys.path.insert(0,str(ROOT/'stage3/H2_final_tools'))
from core_contract import load_variant
from protocol_guards import check_predictor_schema
from protocol_guards import authorize_labels

OUT=Path(__file__).resolve().parent;FEATURES=ROOT/'stage3/FeatureCore_v1';PARENT=ROOT/'stage2';REFERENCE=ROOT/'experiments/B0_lightgbm_cpu_v1'
VARIANT='CoreAll_plus_Recent'


def main(resume=False,prepare_only=False):
    started=time.perf_counter()
    for name in ['models','fit_audits','validation_predictions','evaluation_history']:(OUT/name).mkdir(exist_ok=True)
    x=load_variant(FEATURES,VARIANT);check_predictor_schema(list(x));keys=pd.read_csv(FEATURES/'row_keys.csv')
    schema=json.loads((FEATURES/'specifications'/f'{VARIANT}.json').read_text(encoding='utf-8'));cats=schema['categorical_columns']
    raw_labels=ROOT/'data/raw/application_train.csv'
    labels=pd.read_csv(raw_labels,usecols=['SK_ID_CURR','TARGET']);np.testing.assert_array_equal(keys.SK_ID_CURR,labels.SK_ID_CURR)
    y=labels.TARGET.to_numpy(dtype=np.int8);del labels
    parent_manifest=json.loads((PARENT/'freeze_manifest.json').read_text(encoding='utf-8'))
    assert digest(PARENT/'nested_fold_indices.npz')==parent_manifest['artifacts']['nested_fold_indices.npz']['sha256']
    b0_manifest=json.loads((FEATURES/'freeze_manifest.json').read_text(encoding='utf-8'))
    for name,info in b0_manifest['artifacts'].items():assert digest(FEATURES/name)==info['sha256'],name
    reference_spec=json.loads((REFERENCE/'run_spec.json').read_text(encoding='utf-8'))
    assert parameters(2000)==reference_spec['inner_parameters'], 'Learning parameters must remain identical to B0'
    assert reference_spec['early_stopping']=={'stopping_rounds':100,'first_metric_only':True,'min_delta':0.0}
    assert x.shape==(307511,len(schema['feature_order'])) and cats==schema['categorical_columns']
    for path,h in b0_manifest['parent_inputs_sha256'].items(): assert digest(path)==h, path
    for path,h in b0_manifest['shared_code'].items(): assert digest(path)==h, path
    assert b0_manifest['verification_status']=='passed'
    bureau_spec=json.loads((ROOT/'experiments/B0_plus_bureau_lightgbm_cpu_v1/run_spec.json').read_text(encoding='utf-8'))
    assert parameters(2000)==bureau_spec['inner_parameters']
    assert reference_spec['early_stopping']==bureau_spec['early_stopping']
    folds=np.load(PARENT/'nested_fold_indices.npz',allow_pickle=False)
    if (OUT/'run_spec.json').exists():
        if not resume:raise RuntimeError('Run already frozen; use --resume only after checking the checkpoint.')
        spec=json.loads((OUT/'run_spec.json').read_text(encoding='utf-8'))
        for path,h in spec['input_sha256'].items():assert digest(path)==h
        for name,h in spec['code_sha256'].items():assert digest(OUT/name)==h
    else:
        dump(OUT/'preflight_checks.json',support.preflight())
        spec={'version':OUT.name,'project_date':'2026-11-16','training_authorized_by_current_user_request':True,
            'input':f'frozen FeatureCore_v1::{VARIANT}, exact frozen block values and V2 indices','reference_experiment':'B0_lightgbm_cpu_v1','learning_parameters_identical_to_reference':True,'active_history_sources':schema['active_history_sources'],'feature_specification':VARIANT,'removed_or_replaced_full_history_sources':schema['removed_or_replaced_full_history_sources'],'feature_count':len(schema['feature_order']),'user_parameters':{'learning_rate':0.05,'num_leaves':31,'min_child_samples':50,'max_iter':2000,'inner_patience':100},
            'max_iter_mapping':'inner LGBMClassifier.n_estimators=2000; no max_iter alias is passed; outer n_estimators equals median inner best_iteration',
            'inner_parameters':parameters(2000),'inner_metric':'auc only','early_stopping':{'stopping_rounds':100,'first_metric_only':True,'min_delta':0.0},
            'outer_round_selection':'median of all three inner best_iteration values; no outer validation read for selection',
            'outer_refit':'fit complete outer_train without eval_set or early-stopping callback',
            'preprocessing':{'numeric':'unchanged frozen block numeric values and NaN; no scaling, fill or extra missing indicators',
                'categorical':f"{len(cats)} native categorical columns; sorted vocabulary from current training X only; original missing and unseen validation levels become categorical code -1 / native missing",
                'onehot_or_target_encoding':False,'global_vocabulary':False,'label_argument_for_vocabulary':False},
            'memory_implementation':'pandas 3 shallow copy-on-write alignment; one train/validation slice each; no numeric cast, value/category/parameter change',
            'class_weight':None,'sample_weight':None,'parallel_fits':1,'CPU_thread_limit':2,'parameter_search':False,
            'primary_summary':'mean and sample SD of five outer ROC-AUCs','OOF_auc':'secondary descriptive summary',
            'do_not_execute':['automatic source-variant promotion','Logistic retraining','B0 retraining','other history-source experiments','H3','V3','full-population deployment refit'],
            'versions':{'lightgbm':lgb.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__,'pandas':pd.__version__,'numpy':np.__version__,'joblib':joblib.__version__},
            'input_sha256':{str(FEATURES/'freeze_manifest.json'):digest(FEATURES/'freeze_manifest.json'),str(FEATURES/'row_keys.csv'):digest(FEATURES/'row_keys.csv'),**{str(FEATURES/'blocks'/f'{block}.pkl'):digest(FEATURES/'blocks'/f'{block}.pkl') for block in schema['included_blocks']},str(PARENT/'nested_fold_indices.npz'):digest(PARENT/'nested_fold_indices.npz'),str(raw_labels):digest(raw_labels),str(REFERENCE/'run_spec.json'):digest(REFERENCE/'run_spec.json'),str(REFERENCE/'results.json'):digest(REFERENCE/'results.json'),str(REFERENCE/'outer_oof_predictions.csv'):digest(REFERENCE/'outer_oof_predictions.csv'),str(REFERENCE/'outer_fold_metrics.csv'):digest(REFERENCE/'outer_fold_metrics.csv'),str(REFERENCE/'output_manifest.json'):digest(REFERENCE/'output_manifest.json')},
            'code_sha256':{n:digest(OUT/n) for n in ['lgbm_support.py','run_lightgbm.py','verify_lightgbm.py']},
            'documentation':['https://lightgbm.readthedocs.io/en/v4.6.0/pythonapi/lightgbm.LGBMClassifier.html','https://lightgbm.readthedocs.io/en/v4.6.0/pythonapi/lightgbm.early_stopping.html']}
        spec['input_sha256'][str(FEATURES/'specifications'/f'{VARIANT}.json')]=digest(FEATURES/'specifications'/f'{VARIANT}.json')
        dump(OUT/'run_spec.json',spec)
    if prepare_only:
        print(json.dumps({'status':'prepared_without_training','experiment':OUT.name,'run_spec_sha256':digest(OUT/'run_spec.json')},ensure_ascii=False),flush=True)
        return
    batch_path=ROOT/'experiments/H2_core_v1/batch_pre_registration.json'
    batch=json.loads(batch_path.read_text(encoding='utf-8'))
    for path,h in batch['shared_protocol_sha256'].items():assert digest(path)==h,path
    for run,entry in batch['runs'].items():
        folder=ROOT/'experiments'/run
        assert digest(folder/'run_spec.json')==entry['run_spec_sha256']
        assert digest(ROOT/entry['feature_freeze_path'])==entry['feature_freeze_sha256']
    spec_hash=digest(OUT/'run_spec.json');records=[];selection={};oof=np.full(len(x),np.nan);visits=np.zeros(len(x),dtype=np.int8)
    def log(event):
        event={'elapsed_seconds':time.perf_counter()-started,**event}
        with (OUT/'progress.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(event,ensure_ascii=False)+'\n')
        print(json.dumps(event,ensure_ascii=False),flush=True)
    def fit_one(name,train,valid,outer_valid,role,rounds):
        audit_file=OUT/'fit_audits'/f'{name}.json'
        if audit_file.exists():
            audit=json.loads(audit_file.read_text(encoding='utf-8'))
            assert audit['spec_sha256']==spec_hash and audit['train_index_sha256']==row_digest(train) and audit['validation_index_sha256']==row_digest(valid)
            assert audit['requested_rounds']==rounds
            for rel,h in audit['artifact_sha256'].items():assert digest(OUT/rel)==h
            pred=np.load(OUT/'validation_predictions'/f'{name}.npz',allow_pickle=False)
            np.testing.assert_array_equal(pred['row_index'],valid);records.append(audit['record'])
            log({'fit':name,'status':'verified_checkpoint_reused'})
            return pred['probability'],int(audit['prediction_rounds'])
        stamp=time.perf_counter();done=threading.Event();iteration={'value':0}
        def heartbeat():
            while not done.wait(30):log({'fit':name,'status':'running','iteration':iteration['value'],'fit_seconds':time.perf_counter()-stamp,**memory_mib()})
        class Progress:
            order=40;before_iteration=False
            def __call__(self,env):iteration['value']=env.iteration+1
        thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        try:
            assert not np.intersect1d(train,valid).size
            if role=='inner':assert not np.intersect1d(np.r_[train,valid],outer_valid).size
            log({'fit':name,'status':'start','role':role,'train_rows':len(train),'validation_rows':len(valid),'round_limit':rounds,**memory_mib()})
            train_x=x.iloc[train];valid_x=x.iloc[valid]
            vocabulary=fit_categories(train_x,cats,train,train)
            vocab_hash=state_digest(vocabulary)
            xt=align_categories(train_x,vocabulary,list(x));xv=align_categories(valid_x,vocabulary,list(x))
            assert state_digest(vocabulary)==vocab_hash
            unknown={c:int((valid_x[c].notna()&~valid_x[c].isin(vocabulary[c])).sum()) for c in cats}
            del train_x,valid_x;gc.collect()
            authorize_labels(train,'estimator_fit',train,valid if role=='inner' else (),outer_valid)
            model=lgb.LGBMClassifier(**parameters(rounds))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                if role=='inner':
                    authorize_labels(valid,'early_stopping',train,valid,outer_valid)
                    model.fit(xt,y[train],categorical_feature=cats,eval_set=[(xv,y[valid])],eval_names=['inner_validation'],eval_metric='auc',
                        callbacks=[lgb.early_stopping(100,first_metric_only=True,verbose=False),Progress()])
                else:
                    # Deliberately no eval_set, eval_metric or early-stopping callback.
                    model.fit(xt,y[train],categorical_feature=cats,callbacks=[Progress()])
            history=model.evals_result_ if role=='inner' else {}
            if role=='inner':
                assert set(history)=={'inner_validation'} and set(history['inner_validation'])=={'auc'}
                values=history['inner_validation']['auc'];best=int(model.best_iteration_)
                assert best==int(np.argmax(values)+1) and 1<=best<=2000 and len(values)<=2000
                assert len(values)==2000 or len(values)-best==100
            else:
                assert not model.evals_result_;best=int(rounds)
                assert int(model.booster_.current_iteration())==rounds
            assert model.n_features_in_==len(schema['feature_order']) and model.booster_.feature_name()==list(x)
            assert model.classes_.tolist()==[0,1]
            assert model.booster_.pandas_categorical==[vocabulary[c] for c in cats]
            probability=model.predict_proba(xv,num_iteration=best)[:,1]
            assert np.isfinite(probability).all() and ((probability>=0)&(probability<=1)).all()
            purpose='early_stopping' if role=='inner' else 'outer_scoring'
            authorize_labels(valid,purpose,train,valid if role=='inner' else (),outer_valid,feature_state_frozen=True)
            score=metrics(y[valid],probability)
            if role=='inner':assert abs(score['roc_auc']-max(history['inner_validation']['auc']))<1e-12
            bundle={'model':model,'vocabulary':vocabulary,'feature_order':list(x),'categorical_columns':cats,'prediction_rounds':best,'fit_id':name,'spec_sha256':spec_hash}
            joblib.dump(bundle,OUT/'models'/f'{name}.joblib',compress=3)
            (OUT/'models'/f'{name}.txt').write_text(model.booster_.model_to_string(num_iteration=best),encoding='utf-8')
            np.savez_compressed(OUT/'validation_predictions'/f'{name}.npz',row_index=np.asarray(valid,dtype=np.int32),probability=probability)
            dump(OUT/'evaluation_history'/f'{name}.json',history)
            record={'fit_id':name,'role':role,'train_rows':len(train),'validation_rows':len(valid),'prediction_rounds':best,'evaluation_rounds':len(history['inner_validation']['auc']) if role=='inner' else 0,'cap_hit':bool(role=='inner' and len(history['inner_validation']['auc'])==2000),'elapsed_seconds':time.perf_counter()-stamp,**score}
            files=[f'models/{name}.joblib',f'models/{name}.txt',f'validation_predictions/{name}.npz',f'evaluation_history/{name}.json']
            audit={'fit_id':name,'role':role,'spec_sha256':spec_hash,'train_index_sha256':row_digest(train),'validation_index_sha256':row_digest(valid),'requested_rounds':rounds,'prediction_rounds':best,'vocabulary':vocabulary,'vocabulary_sha256':vocab_hash,'vocabulary_fit_X_only':True,'validation_did_not_change_vocabulary':True,'unknown_validation_counts':unknown,'outer_eval_set_supplied':False if role=='outer' else None,'estimator_parameters':model.get_params(),'native_booster_parameters':model.booster_.params,'warnings':[{'category':w.category.__name__,'message':str(w.message)} for w in caught],'record':record,'artifact_sha256':{rel:digest(OUT/rel) for rel in files},'memory':memory_mib()}
            dump(audit_file,audit);records.append(record);pd.DataFrame(records).to_csv(OUT/'fit_metrics.csv',index=False)
            log({'fit':name,'status':'complete','best_or_refit_rounds':best,'evaluation_rounds':record['evaluation_rounds'],'roc_auc':score['roc_auc'],'fit_seconds':record['elapsed_seconds'],**memory_mib()})
            return probability,best
        finally:done.set();thread.join(timeout=1);gc.collect()
    with threadpoolctl.threadpool_limits(limits=2):
        log({'status':'run_started','real_data_fits_planned':20,'early_stopping_patience':100,**memory_mib()})
        for outer in range(1,6):
            ov=folds[f'outer_{outer}_validation_idx'];ot=folds[f'outer_{outer}_train_idx'];best=[]
            for inner in range(1,4):
                _,n=fit_one(f'outer_{outer}_inner_{inner}',folds[f'outer_{outer}_inner_{inner}_train_idx'],folds[f'outer_{outer}_inner_{inner}_validation_idx'],ov,'inner',2000);best.append(n)
            rounds=choose_rounds(best);selection[str(outer)]={'inner_best_iterations':best,'outer_refit_rounds':rounds,'rule':'median of three inner values'}
            dump(OUT/'selected_rounds.json',selection)
            probability,_=fit_one(f'outer_{outer}',ot,ov,ov,'outer',rounds);oof[ov]=probability;visits[ov]+=1
    assert np.all(visits==1) and np.isfinite(oof).all()
    frame=pd.DataFrame([r for r in records if r['role']=='outer']);pd.DataFrame(records).to_csv(OUT/'fit_metrics.csv',index=False)
    assignment=pd.read_csv(PARENT/'fold_assignments.csv',usecols=['outer_validation_fold'])
    pd.DataFrame({'row_index':keys.row_index,'SK_ID_CURR':keys.SK_ID_CURR,'outer_fold':assignment.outer_validation_fold,'probability_target1':oof}).to_csv(OUT/'outer_oof_predictions.csv',index=False)
    frame.to_csv(OUT/'outer_fold_metrics.csv',index=False)
    result={'status':'completed','batch_pre_registration_sha256':digest(batch_path),'spec_sha256':spec_hash,'outer_folds':5,'inner_early_stopping_fits':15,'outer_refits':5,'total_committed_fits':len(records),'applications_scored_once':len(x),'outer_mean_roc_auc':float(frame.roc_auc.mean()),'outer_sample_sd_roc_auc':float(frame.roc_auc.std(ddof=1)),'outer_mean_log_loss':float(frame.log_loss.mean()),'outer_mean_average_precision':float(frame.average_precision.mean()),'outer_mean_brier_score':float(frame.brier_score.mean()),'pooled_outer_oof':metrics(y,oof),'selected_rounds':selection,'inner_fits_hitting_2000_cap':sum(bool(r['cap_hit']) for r in records if r['role']=='inner'),'wall_seconds_this_execution':time.perf_counter()-started,'memory':memory_mib(),'source_variant_promoted_for_user':False,'H2_H3_V3_executed':False,'full_population_deployment_model_trained':False}
    dump(OUT/'results.json',result);log({'status':'training_complete','result':result})
    files=[p for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='output_manifest.json']
    dump(OUT/'output_manifest.json',{'spec_sha256':spec_hash,'artifacts':{str(p.relative_to(OUT)):{'sha256':digest(p),'bytes':p.stat().st_size} for p in files}})
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');parser=argparse.ArgumentParser();parser.add_argument('--resume',action='store_true');parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args();main(args.resume,args.prepare_only)
