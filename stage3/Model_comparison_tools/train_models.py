"""Two fixed CPU learners: 5x3 early stopping, median refits, scoring-only outer labels."""
from pathlib import Path
import sys,json,time,gc,argparse,threading,warnings
from support import *
import engine
import threadpoolctl


def main(kind,resume=False):
    plan=validate_batch();config=engine.configuration();out=RUNS[kind];spec=read(out/'run_spec.json');spec_hash=digest(out/'run_spec.json')
    if (out/'results.json').exists():raise RuntimeError('Completed learner must not be refitted')
    for name in ['models','mappings','predictions','evaluation_history','fit_audits','quantization','native_parameters']:(out/name).mkdir(exist_ok=True)
    store=FeatureStore();y=labels(store);folds=np.load(ROOT/'stage2/nested_fold_indices.npz',allow_pickle=False)
    started=time.perf_counter();records=[];selection={};oof=np.full(307511,np.nan);visits=np.zeros(307511,dtype=np.uint8)
    def log(event):
        event={'learner':kind,'run_elapsed_seconds':time.perf_counter()-started,**event}
        with (out/'progress.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(event,ensure_ascii=False)+'\n')
        print(json.dumps(event,ensure_ascii=False),flush=True)
    def fit_one(name,train,valid,outer_valid,role,rounds):
        audit_path=out/'fit_audits'/f'{name}.json'
        if audit_path.exists():
            if not resume:raise RuntimeError('Existing committed fits; inspect then use --resume')
            a=read(audit_path)
            assert a['run_spec_sha256']==spec_hash and a['batch_sha256']==digest(BATCH/'batch_pre_registration.json')
            assert a['train_index_sha256']==row_digest(train) and a['validation_index_sha256']==row_digest(valid) and a['requested_iterations']==rounds
            for rel,h in a['artifact_sha256'].items():assert digest(out/rel)==h,rel
            saved=np.load(out/'predictions'/f'{name}.npz',allow_pickle=False);np.testing.assert_array_equal(saved['row_index'],valid)
            records.append(a['record']);log({'fit':name,'status':'verified_checkpoint_reused'})
            return saved['probability'],int(a['prediction_rounds'])
        assert not np.intersect1d(train,valid).size
        if role=='inner':assert not np.intersect1d(np.r_[train,valid],outer_valid).size
        stamp=time.perf_counter();done=threading.Event();iteration={'value':0};native_stage={'value':'prepare'}
        def heartbeat():
            while not done.wait(30):log({'fit':name,'status':'running','stage':native_stage['value'],'iteration':iteration['value'],'fit_seconds':time.perf_counter()-stamp,**memory_mib()})
        thread=threading.Thread(target=heartbeat,daemon=True);thread.start()
        log({'fit':name,'status':'start','role':role,'train_rows':len(train),'validation_rows':len(valid),'iteration_budget':rounds,**memory_mib()})
        try:
            t=time.perf_counter();vocab=store.fit_vocabulary(train,train);vocab_hash=state_digest(vocab);unknown=store.unknown_counts(valid,vocab)
            train_x=store.frame(train,vocab,kind);valid_x=store.frame(valid,vocab,kind)
            store.release_numeric_pages()
            prepare_seconds=time.perf_counter()-t
            authorize_labels(train,'estimator_fit',train,valid if role=='inner' else (),outer_valid)
            if role=='inner':authorize_labels(valid,'early_stopping',train,valid,outer_valid)
            mapping={'kind':kind,'vocabulary':vocab,'vocabulary_sha256':vocab_hash,'categorical_columns':store.cats,'feature_order':store.names,
                'train_index_sha256':row_digest(train),'fit_X_only':True,'unknown_validation_counts':unknown,
                'category_policy':config[kind]['category_mapping'],'numeric_policy':'exact frozen numeric values/dtypes, native NaN, no imputation or scaling'}
            dump(out/'mappings'/f'{name}.json',mapping)
            native_stage['value']='train_only_quantization';t=time.perf_counter();borders=None
            if kind=='catboost':
                train_native,valid_native,borders=engine.catboost_pools(train_x,valid_x,y[train],y[valid] if role=='inner' else None,store.cats,out/'quantization',name)
            else:train_native,valid_native=engine.xgboost_matrices(train_x,valid_x,y[train],y[valid] if role=='inner' else None)
            native_prepare_seconds=time.perf_counter()-t
            del train_x,valid_x;gc.collect();native_stage['value']='model_fit'
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                fit=engine.fit_catboost if kind=='catboost' else engine.fit_xgboost
                fit_options={'borders':borders} if kind=='catboost' else {}
                model,best,history,values,training_seconds=fit(train_native,valid_native,rounds,role,iteration,**fit_options)
            assert state_digest(vocab)==vocab_hash and 1<=best<=2000
            # Save native weights and selection evidence before any external prediction.
            model_path,params,info=engine.save_model(kind,model,out/'models',name)
            dump(out/'native_parameters'/f'{name}.json',{'parameters':params,'model_info':info})
            dump(out/'evaluation_history'/f'{name}.json',history)
            dump(out/'trained_checkpoints'/f'{name}.json',{'run_spec_sha256':spec_hash,'batch_sha256':digest(BATCH/'batch_pre_registration.json'),
                'train_index_sha256':row_digest(train),'validation_index_sha256':row_digest(valid),'prediction_rounds':best,
                'native_fit_seconds':training_seconds,'model_path':str(model_path),'model_sha256':digest(model_path),
                'mapping_sha256':digest(out/'mappings'/f'{name}.json'),'requested_iterations':rounds})
            native_stage['value']='prediction';t=time.perf_counter();p=engine.predict(kind,model,valid_native,best);prediction_seconds=time.perf_counter()-t
            assert len(p)==len(valid) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
            authorize_labels(valid,'early_stopping' if role=='inner' else 'outer_scoring',train,valid if role=='inner' else (),outer_valid,feature_state_frozen=True)
            score=metrics(y[valid],p)
            if role=='inner':assert abs(score['roc_auc']-max(values))<2e-11,(kind,name,score['roc_auc'],max(values))
            native_stage['value']='serialization';t=time.perf_counter()
            # Native files above are already durable; retain their exact bytes.
            assert info['tree_count']==best and info['feature_names']==store.names
            if kind=='catboost':assert info['classes']==[0,1] and model.get_cat_feature_indices()==[store.names.index(c) for c in store.cats]
            else:assert model.num_features()==1517 and info['feature_types'].count('c')==92
            dump(out/'native_parameters'/f'{name}.json',{'parameters':params,'model_info':info})
            dump(out/'evaluation_history'/f'{name}.json',history)
            np.savez_compressed(out/'predictions'/f'{name}.npz',row_index=np.asarray(valid,dtype=np.int32),probability=np.asarray(p,dtype=float))
            serialization_seconds=time.perf_counter()-t
            record={'fit_id':name,'learner':kind,'role':role,'device':'CPU','threads':2,'train_rows':len(train),'validation_rows':len(valid),
                'prediction_rounds':best,'evaluation_rounds':len(values),'cap_hit':bool(role=='inner' and len(values)==2000),
                'preprocessing_seconds':prepare_seconds,'native_quantization_seconds':native_prepare_seconds,'native_fit_seconds':training_seconds,
                'prediction_seconds':prediction_seconds,'serialization_seconds':serialization_seconds,'elapsed_seconds':time.perf_counter()-stamp,**score}
            files=[model_path,out/'mappings'/f'{name}.json',out/'native_parameters'/f'{name}.json',out/'evaluation_history'/f'{name}.json',out/'predictions'/f'{name}.npz']
            if borders is not None:files.append(borders)
            audit={'fit_id':name,'learner':kind,'role':role,'run_spec_sha256':spec_hash,'batch_sha256':digest(BATCH/'batch_pre_registration.json'),
                'train_index_sha256':row_digest(train),'validation_index_sha256':row_digest(valid),'requested_iterations':rounds,'prediction_rounds':best,
                'training_only_mapping':True,'training_only_quantization':True,'outer_labels_given_to_estimator_or_preprocessing':False,
                'outer_eval_set_supplied':False if role=='outer' else None,'warnings':[{'category':w.category.__name__,'message':str(w.message)} for w in caught],
                'artifact_sha256':{str(path.relative_to(out)).replace('\\','/'):digest(path) for path in files},'record':record,'memory':memory_mib()}
            dump(audit_path,audit);records.append(record);pd.DataFrame(records).to_csv(out/'fit_metrics.csv',index=False)
            log({'fit':name,'status':'complete','rounds':best,'roc_auc':score['roc_auc'],'elapsed_seconds':record['elapsed_seconds'],**memory_mib()})
            del model,train_native,valid_native,p,vocab;gc.collect()
            return np.load(out/'predictions'/f'{name}.npz',allow_pickle=False)['probability'],best
        finally:done.set();thread.join(timeout=1);gc.collect()
    with threadpoolctl.threadpool_limits(limits=2):
        for outer in range(1,6):
            train=folds[f'outer_{outer}_train_idx'];valid=folds[f'outer_{outer}_validation_idx'];best=[]
            for inner in range(1,4):
                _,n=fit_one(f'outer_{outer}_inner_{inner}',folds[f'outer_{outer}_inner_{inner}_train_idx'],folds[f'outer_{outer}_inner_{inner}_validation_idx'],valid,'inner',2000);best.append(n)
            rounds=choose_rounds(best);selection[str(outer)]={'inner_best_iterations':best,'outer_refit_rounds':rounds}
            dump(out/'selected_rounds.json',selection);p,_=fit_one(f'outer_{outer}',train,valid,valid,'outer',rounds);oof[valid]=p;visits[valid]+=1
    assert (visits==1).all() and np.isfinite(oof).all();table=pd.DataFrame(records);outer=table[table.role=='outer']
    table.to_csv(out/'fit_metrics.csv',index=False);outer.to_csv(out/'outer_fold_metrics.csv',index=False)
    assignments=pd.read_csv(ROOT/'stage2/fold_assignments.csv',usecols=['outer_validation_fold'])
    pd.DataFrame({'row_index':store.keys.row_index,'SK_ID_CURR':store.keys.SK_ID_CURR,'outer_fold':assignments.outer_validation_fold,'probability_target1':oof}).to_csv(out/'outer_oof_predictions.csv',index=False)
    result={'status':'completed','learner':kind,'device':'CPU','threads':2,'features':1517,'categorical_columns':92,'new_real_data_fits':len(records),
        'outer_mean_roc_auc':float(outer.roc_auc.mean()),'outer_sample_sd_roc_auc':float(outer.roc_auc.std(ddof=1)),
        'outer_mean_log_loss':float(outer.log_loss.mean()),'outer_mean_average_precision':float(outer.average_precision.mean()),'pooled_outer_oof':metrics(y,oof),
        'selected_rounds':selection,'inner_fits_hitting_cap':int(table.loc[table.role=='inner','cap_hit'].sum()),
        'sum_fit_pipeline_seconds':float(table.elapsed_seconds.sum()),'sum_native_fit_seconds':float(table.native_fit_seconds.sum()),
        'run_wall_seconds_this_execution':time.perf_counter()-started,'run_spec_sha256':spec_hash,'batch_sha256':digest(BATCH/'batch_pre_registration.json'),
        'ensemble_fitted':False,'feature_selection_performed':False,'H3_V3_executed':False}
    dump(out/'results.json',result);log({'status':'training_complete','mean_outer_auc':result['outer_mean_roc_auc']})
    files=[p for p in out.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='output_manifest.json']
    dump(out/'output_manifest.json',{'artifacts':{str(p.relative_to(out)).replace('\\','/'):{'sha256':digest(p),'bytes':p.stat().st_size} for p in files}})
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');parser=argparse.ArgumentParser();parser.add_argument('--learner',choices=['catboost','xgboost'],required=True);parser.add_argument('--resume',action='store_true');args=parser.parse_args();main(args.learner,args.resume)
