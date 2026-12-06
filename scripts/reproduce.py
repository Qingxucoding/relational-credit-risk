"""Portable entry point. Default tasks inspect/recompute evidence, never train.

All paths resolve from this file's package root. Archived absolute paths are
historical provenance, not executable dependencies of this entry point.
"""
from pathlib import Path
import sys,os,json,hashlib,argparse,math,re,time,gc,subprocess,importlib.util,platform
ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()
def need(ok,message):
    if not ok:raise ValueError(message)
def numerics():
    import numpy as np
    import pandas as pd
    return np,pd
def locate_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module
def labels():
    np,pd=numerics();frame=pd.read_csv(ROOT/'evaluation/labels_keys.csv');need(frame.SK_ID_CURR.is_unique and len(frame)==307511,'Evaluation key failure');np.testing.assert_array_equal(frame.row_index,np.arange(len(frame)));return frame
def oof(folder,keys):
    np,pd=numerics();path=folder/'outer_oof_predictions.csv'
    if folder.name=='Model_comparison_v1':path=folder/'ensemble_outer_oof_predictions.csv'
    frame=pd.read_csv(path,float_precision='round_trip');need(len(frame)==len(keys) and frame.SK_ID_CURR.is_unique,'OOF key uniqueness')
    for col in ['row_index','SK_ID_CURR','outer_fold']:np.testing.assert_array_equal(frame[col],keys[col])
    p=frame.probability_target1.to_numpy();need(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'OOF probability range');return p
def score(y,p):
    from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss
    return {'roc_auc':float(roc_auc_score(y,p)),'average_precision':float(average_precision_score(y,p)),'brier':float(brier_score_loss(y,p)),'log_loss':float(log_loss(y,p,labels=[0,1]))}
def capacity(y,p,rows,q):
    np,pd=numerics();k=int(math.floor(len(rows)*q));chosen=np.lexsort((rows,-p))[:k];tp=int(y[chosen].sum());fp=k-tp;pos=int(y.sum());neg=len(y)-pos
    return {'n':len(y),'positives':pos,'reviewed':k,'TP':tp,'FP':fp,'FN':pos-tp,'TN':neg-fp,'precision':tp/k if k else None,'recall':tp/pos if pos else None,'FPR':fp/neg if neg else None,'lift':(tp/k)/(pos/len(y)) if k and pos else None}


def metrics(output):
    np,pd=numerics();keys=labels();y=keys.TARGET_evaluation_only.to_numpy(dtype=np.int8);scopes=[('pooled',np.arange(len(y)))]+[(f'fold_{i}',np.flatnonzero(keys.outer_fold.to_numpy()==i)) for i in range(1,6)];rows=[];summary=[];ps={}
    for folder in sorted((ROOT/'experiments').iterdir()):
        if not (folder/'results.json').exists() or not (folder/'outer_oof_predictions.csv').exists():continue
        p=oof(folder,keys);ps[folder.name]=p;old=read(folder/'results.json');fold_scores=[]
        for scope,ix in scopes:
            s=score(y[ix],p[ix]);rows.append({'experiment':folder.name,'scope':scope,**s})
            if scope!='pooled':fold_scores.append(s)
        pooled=score(y,p)
        for metric in ['roc_auc','average_precision','log_loss']:need(abs(pooled[metric]-old['pooled_outer_oof'][metric])<2e-11,'Stored OOF metric mismatch: '+folder.name+' '+metric)
        mean=float(np.mean([s['roc_auc'] for s in fold_scores]));need(abs(mean-old['outer_mean_roc_auc'])<2e-11,'Stored outer mean mismatch: '+folder.name)
        summary.append({'experiment':folder.name,'protocol':'V2; Logistic inner diagnostic only' if 'logistic' in folder.name else 'V2; 3 inner early stops, median refit','mean_outer_auc':mean,'sample_sd_outer_auc':float(np.std([s['roc_auc'] for s in fold_scores],ddof=1)),'pooled_OOF_auc':pooled['roc_auc'],'pooled_OOF_AP':pooled['average_precision'],'pooled_OOF_Brier':pooled['brier']})
    blend=np.mean(np.column_stack([ps[x] for x in ['CoreAll_plus_Recent_lightgbm_cpu_v1','CoreAllRecent_catboost_cpu_v1','CoreAllRecent_xgboost_cpu_v1']]),axis=1,dtype=np.float64);np.testing.assert_array_equal(blend,oof(ROOT/'experiments/Model_comparison_v1',keys));fold_blend=[]
    for scope,ix in scopes:
        result=score(y[ix],blend[ix]);rows.append({'experiment':'equal_probability_ensemble','scope':scope,**result})
        if scope!='pooled':fold_blend.append(result['roc_auc'])
    old=read(ROOT/'experiments/Model_comparison_v1/recommendation.json');cat=ps['CoreAllRecent_catboost_cpu_v1'];delta=[float(roc_auc(y[ix],blend[ix])-roc_auc(y[ix],cat[ix])) for scope,ix in scopes if scope!='pooled'];need(abs(np.mean(delta)-old['mean_auc_gain_vs_best_global_single'])<1e-12,'Ensemble delta mismatch');need((np.mean(delta)>=.0005 and sum(x>0 for x in delta)>=4)==old['ensemble_recommended'],'Ensemble rule mismatch')
    audit=[]
    for scope,ix in scopes:
        for q in [.01,.05,.10,.20]:audit.append({'scope':scope,'capacity':q,**capacity(y[ix],blend[ix],ix,q)})
    for q in [.01,.05,.10,.20]:
        r=[x for x in audit if x['scope'].startswith('fold_') and x['capacity']==q];pooled={key:sum(a[key] for a in r) for key in ['n','positives','reviewed','TP','FP','FN','TN']};pooled.update({'scope':'fold_decisions_pooled','capacity':q});pooled.update({'precision':pooled['TP']/pooled['reviewed'],'recall':pooled['TP']/pooled['positives'],'FPR':pooled['FP']/(pooled['FP']+pooled['TN']),'lift':(pooled['TP']/pooled['reviewed'])/(pooled['positives']/pooled['n'])});audit.append(pooled)
    existing=pd.read_csv(ROOT/'experiments/Diagnostics_H3_v1/tables/audit_capacity.csv');existing=existing[existing.predictor=='ensemble'].set_index(['scope','capacity'])
    for row in audit:
        saved=existing.loc[(row['scope'],row['capacity'])]
        for key in ['reviewed','TP','FP','FN','TN']:need(int(saved[key])==row[key],'Audit count mismatch')
    output=Path(output);output.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(output/'all_run_metrics.csv',index=False);pd.DataFrame(summary).to_csv(output/'all_run_summary.csv',index=False);pd.DataFrame(audit).to_csv(output/'ensemble_capacity.csv',index=False)
    dump(output/'metrics_verification.json',{'status':'passed','saved_experiments_recomputed':len(summary),'ensemble_formula_reproduced':True,'paired_delta_auc':float(np.mean(delta)),'positive_folds':sum(x>0 for x in delta),'labels_evaluation_only':True,'raw_data_required':False,'models_refit':0,'calibrators_fit':0})
    print(json.dumps(read(output/'metrics_verification.json'),ensure_ascii=False));return pd.DataFrame(rows)
def roc_auc(y,p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y,p)


def replay_models(output):
    np,pd=numerics();from scipy.special import expit
    import joblib,lightgbm as lgb
    from catboost import CatBoostClassifier,Pool
    import xgboost as xgb
    frame=pd.read_pickle(ROOT/'evaluation/replay_features_1000.pkl.gz');sample=pd.read_csv(ROOT/'evaluation/replay_rows_1000.csv');keys=labels();all_predictions={name:oof(ROOT/'experiments'/name,keys) for name in ['CoreAll_plus_Recent_lightgbm_cpu_v1','CoreAllRecent_catboost_cpu_v1','CoreAllRecent_xgboost_cpu_v1']};checks=[]
    for fold in range(1,6):
        take=np.flatnonzero(sample.outer_fold.to_numpy()==fold);rows=sample.row_index.to_numpy()[take];raw=frame.iloc[take].reset_index(drop=True);pred={}
        bundle=joblib.load(ROOT/f'experiments/CoreAll_plus_Recent_lightgbm_cpu_v1/models/outer_{fold}.joblib');xt=raw.copy()
        for c,vocab in bundle['vocabulary'].items():xt[c]=pd.Categorical(raw[c],categories=vocab)
        pred['CoreAll_plus_Recent_lightgbm_cpu_v1']=bundle['model'].predict_proba(xt[bundle['feature_order']],num_iteration=bundle['prediction_rounds'])[:,1]
        for kind in ['catboost','xgboost']:
            folder=ROOT/f'experiments/CoreAllRecent_{kind}_cpu_v1';mapping=read(folder/f'mappings/outer_{fold}.json');xt=raw.copy()
            for col,vocab in mapping['vocabulary'].items():
                cat=pd.Categorical(raw[col],categories=vocab)
                if kind=='catboost':xt[col]=np.asarray(['__MISSING_OR_UNSEEN__' if code<0 else 'v_'+str(code) for code in cat.codes],dtype=object)
                else:xt[col]=cat
            xt=xt[mapping['feature_order']]
            if kind=='catboost':
                model=CatBoostClassifier();old_cwd=Path.cwd()
                try:
                    os.chdir(folder/'models');model.load_model(f'outer_{fold}.cbm')
                finally:os.chdir(old_cwd)
                pool=Pool(xt,cat_features=mapping['categorical_columns'],thread_count=2);p=model.predict_proba(pool,thread_count=2)[:,1];sv=np.asarray(model.get_feature_importance(pool,type='ShapValues',shap_calc_type='Regular',thread_count=2));raw_margin=np.asarray(model.predict(pool,prediction_type='RawFormulaVal',thread_count=2));need(np.max(np.abs(sv.sum(axis=1)-raw_margin))<1e-7,'Replayed SHAP additivity')
                np.testing.assert_allclose(expit(raw_margin),p,rtol=0,atol=2e-12)
            else:
                model=xgb.Booster(params={'nthread':2,'device':'cpu'});model.load_model(bytearray((folder/f'models/outer_{fold}.ubj').read_bytes()));p=model.predict(xgb.DMatrix(xt,enable_categorical=True,nthread=2))
            pred[f'CoreAllRecent_{kind}_cpu_v1']=np.asarray(p,dtype=float)
        for name,p in pred.items():np.testing.assert_allclose(p,all_predictions[name][rows],rtol=0,atol=2e-12)
        blend=np.mean(np.column_stack([pred[n] for n in all_predictions]),axis=1);expected=oof(ROOT/'experiments/Model_comparison_v1',keys)[rows];np.testing.assert_allclose(blend,expected,rtol=0,atol=2e-12)
        checks.append({'outer_fold':fold,'heldout_rows':len(rows),'three_saved_models_reproduced':True,'ensemble_reproduced':True,'CatBoost_SHAP_additivity_reproduced':True});print(json.dumps(checks[-1]),flush=True)
    dump(Path(output)/'model_replay_verification.json',{'status':'passed','models':15,'sample_rows':1000,'no_model_fit':True,'checks':checks});return checks


def verify_data(directory):
    expected=read(ROOT/'data/expected_raw_files.json')['files'];missing=[]
    for name,entry in expected.items():
        p=Path(directory)/name
        if not p.is_file():missing.append(name);continue
        need(p.stat().st_size==entry['bytes'] and sha(p)==entry['sha256'],'Raw data fingerprint mismatch: '+name)
    need(not missing,'Place original release CSV files in --data-dir. Missing: '+', '.join(missing));print(json.dumps({'status':'passed','original_files_verified':len(expected)}));return expected


def rebuild_features(directory,output):
    """Use the frozen label-free aggregators, write only a fresh output folder."""
    np,pd=numerics();verify_data(directory);directory=Path(directory).resolve();output=Path(output).resolve();need(not output.exists(),'Choose a new output folder for rebuilt features');output.mkdir(parents=True);(output/'blocks').mkdir();checks=[]
    sys.path.insert(0,str(ROOT/'stage2'));b0=locate_module('portable_b0_contract',ROOT/'stage3/B0_v1/b0_contract.py');bureau=locate_module('portable_bureau_contract',ROOT/'stage3/B0_plus_bureau_v1/bureau_contract.py');previous=locate_module('portable_previous_contract',ROOT/'stage3/H1_batch2_tools/source_contract.py');monthly=locate_module('portable_monthly_contract',ROOT/'stage3/H1_batch3_tools/source_contract.py')
    # Redirect raw reads through a mirrored source tree. Frozen stage2 masks remain the same bytes.
    bridge=output/'source_tree';(bridge/'stage2').mkdir(parents=True);target=bridge/'data/raw';target.mkdir(parents=True)
    import shutil
    for name in read(ROOT/'data/expected_raw_files.json')['files']:
        src=directory/name;dst=target/name
        try:os.link(src,dst)
        except OSError:shutil.copy2(src,dst)
    shutil.copy2(ROOT/'stage2/source_row_permissions.npz',bridge/'stage2/source_row_permissions.npz');previous.ROOT=bridge;monthly.ROOT=bridge;monthly.RAW=target
    schema=read(ROOT/'stage3/B0_v1/feature_schema.json');raw=b0.read_snapshot(directory/'application_train.csv',schema['source_read_dtypes']);x,keys=b0.make_b0(raw,schema['expected_source_columns_excluding_TARGET']);expected_keys=pd.read_csv(ROOT/'evaluation/labels_keys.csv');np.testing.assert_array_equal(keys.SK_ID_CURR,expected_keys.SK_ID_CURR);keys.to_csv(output/'row_keys.csv',index=False);x.to_pickle(output/'blocks/B0.pkl');ids=keys.SK_ID_CURR.to_numpy();del x,raw;gc.collect()
    masks=np.load(ROOT/'stage2/source_row_permissions.npz',allow_pickle=False);raw=pd.read_csv(directory/'bureau.csv',keep_default_na=False,na_values=[''],float_precision='round_trip');permission=masks['bureau__predictive_record'];block,meta=bureau.aggregate_bureau(raw,ids,permission);block.to_pickle(output/'blocks/bureau.pkl');eligible=raw.loc[permission & raw.SK_ID_CURR.isin(ids).to_numpy()].copy();del raw,block;gc.collect()
    for days in [180,365,730]:
        time_values=eligible.DAYS_CREDIT.to_numpy(dtype=float);selected=np.isfinite(time_values)&(time_values>=-days)&(time_values<=0)&(time_values!=365243);subset=eligible.loc[selected].copy();block,_=bureau.aggregate_bureau(subset,ids,np.ones(len(subset),dtype=bool));block.columns=[f'bureau__R{days}D__'+c[len('bureau__'):] for c in block];block.to_pickle(output/f'blocks/bureau_R{days}D.pkl');del block,subset;gc.collect()
    del eligible;gc.collect();print('B0 and bureau windows rebuilt',flush=True)
    for source,windows,date_col,prefix in [('previous_application',[180,365,730],'DAYS_DECISION','prev__'),('installments_payments',[90,180,365],'DAYS_INSTALMENT','inst__')]:
        raw,meta=previous.load_source(source,ids);block=previous.aggregate(source,raw,ids);block.to_pickle(output/f'blocks/{source}.pkl');del block;gc.collect()
        for days in windows:
            time_values=raw[date_col].to_numpy(dtype=float);selected=np.isfinite(time_values)&(time_values>=-days)&(time_values<=0)&(time_values!=365243);block=previous.aggregate(source,raw.loc[selected].copy(),ids);block.columns=[prefix[:-2]+f'__R{days}D__'+c[len(prefix):] for c in block];block.to_pickle(output/f'blocks/{source}_R{days}D.pkl');del block;gc.collect()
        del raw;gc.collect();print(source+' and windows rebuilt',flush=True)
    for source in monthly.SOURCES:
        raw,meta=monthly.load_source(source,ids);block=monthly.aggregate(source,raw,ids);block.to_pickle(output/f'blocks/{source}.pkl');del raw,block;gc.collect();print(source+' rebuilt',flush=True)
    registry=read(ROOT/'stage3/FeatureCore_v1/feature_registry.json')['features'];source_cols={}
    for entry in registry:source_cols.setdefault(entry['block'],[]).append(entry['feature'])
    # Reproduce exact feature order/types from frozen schemas. Column lists, not local paths, define projections.
    for block,cols in source_cols.items():
        filename='B0' if block=='B0' else block.removesuffix('_all');frame=pd.read_pickle(output/f'blocks/{filename}.pkl');need(list(frame)==cols,'Rebuilt Core feature order changed: '+block);checks.append({'block':block,'features':len(cols),'rows':len(frame)})
    dump(output/'feature_rebuild.json',{'status':'passed_schema_and_population','values_bitwise_comparison_to_omitted_caches':False,'note':'Exact frozen algorithms and raw hashes used; cache pickle bytes are not guaranteed portable. Full feature rebuilding is distinct from a no-data OOF replay.','blocks':checks,'new_model_fits':0});print(json.dumps({'rebuilt_blocks':len(list((output/'blocks').glob('*.pkl'))),'output':str(output)}));return output


def load_feature_spec(variant,features):
    np,pd=numerics();features=Path(features)
    if variant=='B0':spec=read(ROOT/'stage3/B0_v1/feature_schema.json');names=spec['feature_order'];blocks=['B0'];cats=spec['categorical_columns']
    elif variant.startswith('B0_plus_'):source=variant[len('B0_plus_'):];blocks=['B0',source];frames=[pd.read_pickle(features/f'blocks/{b}.pkl') for b in blocks];return pd.concat(frames,axis=1)
    elif variant.startswith('Core'):
        spec=read(ROOT/f'stage3/FeatureCore_v1/specifications/{variant}.json');blocks=['B0' if b=='B0' else b.removesuffix('_all') for b in spec['included_blocks']];names=spec['feature_order']
    else:
        spec=read(ROOT/f'stage3/FeatureFull_v1/specifications/{variant}.json');blocks=['B0']+spec['active_history_sources'];names=spec['feature_order']
    result=pd.concat([pd.read_pickle(features/f'blocks/{b}.pkl') for b in blocks],axis=1);need(list(result)==names,'Rebuilt variant schema differs');return result


def refit(learner,variant,features,output,execute=False):
    np,pd=numerics();keys=labels();folds=np.load(ROOT/'stage2/nested_fold_indices.npz',allow_pickle=False);plan={'learner':learner,'variant':variant,'inner_fits':15,'outer_refits':5,'threads':2,'device':'CPU','iterations_max':2000,'patience':None if learner=='logistic' else 100,'inner_role':'fixed-C diagnostic' if learner=='logistic' else 'early stopping','no_parameter_search':True,'new_output':str(Path(output).resolve())}
    if not execute:print(json.dumps({'status':'plan_only','note':'Add --execute to run frozen training. Final packaging did not execute this expensive stage.','plan':plan},ensure_ascii=False,indent=2));return plan
    output=Path(output).resolve();need(not output.exists(),'Refuse to overwrite an existing refit folder');output.mkdir(parents=True);dump(output/'frozen_replay_plan.json',plan)
    if learner in ['catboost','xgboost']:need(variant=='CoreAll_plus_Recent','CatBoost/XGBoost fixed comparison uses CoreAll_plus_Recent only')
    if learner=='logistic':need(variant=='B0','Logistic reference uses B0 only')
    x=load_feature_spec(variant,features);y=keys.TARGET_evaluation_only.to_numpy(dtype=np.int8);cats=[c for c in x if pd.api.types.is_string_dtype(x[c].dtype)];config=read(ROOT/'experiments/Model_comparison_v1/frozen_model_configuration.json');params=read(ROOT/'experiments/B0_lightgbm_cpu_v1/run_spec.json')['inner_parameters'];records=[];oof_probability=np.full(len(y),np.nan)
    import threadpoolctl
    with threadpoolctl.threadpool_limits(limits=2):
        for outer in range(1,6):
            best=[]
            for inner in [1,2,3,None]:
                name=f'outer_{outer}_inner_{inner}' if inner else f'outer_{outer}';train=folds[name+'_train_idx'];valid=folds[name+'_validation_idx'];rounds=2000 if inner or learner=='logistic' else int(np.median(best));vocabulary={c:sorted(x[c].iloc[train].dropna().unique().tolist()) for c in cats};xt=x.iloc[train].copy();xv=x.iloc[valid].copy()
                for col,v in vocabulary.items():
                    if learner=='catboost':
                        for frame in [xt,xv]:frame[col]=np.asarray(['__MISSING_OR_UNSEEN__' if code<0 else 'v_'+str(code) for code in pd.Categorical(frame[col],categories=v).codes],dtype=object)
                    elif learner!='logistic':xt[col]=pd.Categorical(xt[col],categories=v);xv[col]=pd.Categorical(xv[col],categories=v)
                start=time.perf_counter();model_path=output/(name+{'lightgbm':'.joblib','logistic':'.joblib','catboost':'.cbm','xgboost':'.ubj'}[learner])
                if learner=='logistic':
                    from sklearn.linear_model import LogisticRegression
                    from sklearn.pipeline import Pipeline
                    import joblib,warnings
                    from sklearn.exceptions import ConvergenceWarning
                    helper=locate_module('logistic_support',ROOT/'experiments/B0_logistic_l2_cpu_v1/logistic_support.py');preprocess=helper.make_preprocessor([c for c in x if c not in cats],cats);estimator=LogisticRegression(penalty='l2',C=1.,solver='lbfgs',tol=.0001,max_iter=2000,class_weight=None,fit_intercept=True,random_state=20261114,warm_start=True);model=Pipeline([('preprocessor',preprocess),('model',estimator)])
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always');model.fit(xt,y[train])
                    if any(issubclass(w.category,ConvergenceWarning) for w in caught):
                        estimator.set_params(max_iter=6000);estimator.fit(model.named_steps['preprocessor'].transform(xt),y[train])
                    n=int(estimator.n_iter_.max());p=model.predict_proba(xv)[:,1];joblib.dump(model,model_path,compress=3)
                elif learner=='lightgbm':
                    import lightgbm as lgb,joblib
                    parameters=dict(params);parameters['n_estimators']=rounds;model=lgb.LGBMClassifier(**parameters)
                    if inner:model.fit(xt,y[train],eval_set=[(xv,y[valid])],eval_metric='auc',callbacks=[lgb.early_stopping(100,first_metric_only=True,verbose=False,min_delta=0),lgb.log_evaluation(0)])
                    else:model.fit(xt,y[train])
                    n=int(model.best_iteration_) if inner else rounds;p=model.predict_proba(xv,num_iteration=n)[:,1];joblib.dump({'model':model,'vocabulary':vocabulary,'feature_order':list(x),'categorical_columns':cats,'prediction_rounds':n},model_path,compress=3)
                elif learner=='catboost':
                    from catboost import CatBoostClassifier,Pool
                    pool=Pool(xt,label=y[train],cat_features=cats,thread_count=2);borders=output/(name+'_borders.tsv')
                    if os.name=='nt':
                        import ctypes
                        k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=ctypes.c_void_p;process=k.GetCurrentProcess();old=ctypes.c_size_t();system=ctypes.c_size_t();need(k.GetProcessAffinityMask(ctypes.c_void_p(process),ctypes.byref(old),ctypes.byref(system)),'Cannot inspect own affinity');bits=[1<<i for i in range(64) if old.value&(1<<i)];need(k.SetProcessAffinityMask(ctypes.c_void_p(process),ctypes.c_size_t(sum(bits[:2]))),'Cannot cap quantization affinity')
                    try:pool.quantize(border_count=config['catboost']['parameters']['border_count'],feature_border_type=config['catboost']['parameters']['feature_border_type'],nan_mode='Min',task_type='CPU',random_seed=20261114)
                    finally:
                        if os.name=='nt':need(k.SetProcessAffinityMask(ctypes.c_void_p(process),ctypes.c_size_t(old.value)),'Cannot restore affinity')
                    pool.save_quantization_borders(str(borders));del pool;gc.collect();pool=Pool(xt,label=y[train],cat_features=cats,thread_count=2);vp=Pool(xv,label=y[valid] if inner else None,cat_features=cats,thread_count=2);model=CatBoostClassifier(iterations=rounds,input_borders=str(borders),**config['catboost']['parameters'])
                    if inner:model.fit(pool,eval_set=vp,early_stopping_rounds=100,use_best_model=True)
                    else:model.fit(pool,use_best_model=False)
                    n=int(model.get_best_iteration())+1 if inner else rounds;p=model.predict_proba(vp,thread_count=2)[:,1];model.save_model(str(model_path))
                else:
                    import xgboost as xgb
                    train_matrix=xgb.QuantileDMatrix(xt,label=y[train],enable_categorical=True,max_bin=256,nthread=2);valid_matrix=xgb.QuantileDMatrix(xv,label=y[valid] if inner else None,ref=train_matrix,enable_categorical=True,max_bin=256,nthread=2);callbacks=[xgb.callback.EarlyStopping(100,metric_name='auc',data_name='inner_validation',maximize=True,save_best=True,min_delta=0)] if inner else [];model=xgb.train(config['xgboost']['parameters'],train_matrix,num_boost_round=rounds,evals=[(valid_matrix,'inner_validation')] if inner else [],callbacks=callbacks,verbose_eval=False);n=int(model.best_iteration)+1 if inner else rounds;p=model.predict(valid_matrix,iteration_range=(0,n));model.save_model(str(model_path))
                if inner:best.append(n)
                else:oof_probability[valid]=p
                dump(output/(name+'_mapping.json'),{'vocabulary':vocabulary,'train_rows':len(train),'feature_order':list(x),'fit_X_only':True});record={'fit':name,'best_or_refit_rounds':n,'elapsed_seconds':time.perf_counter()-start,**score(y[valid],p)};records.append(record);dump(output/'progress_records.json',records);print(json.dumps(record),flush=True);del xt,xv,model;gc.collect()
    need(np.isfinite(oof_probability).all(),'Incomplete refit OOF');frame=keys[['row_index','SK_ID_CURR','outer_fold']].copy();frame['probability_target1']=oof_probability;frame.to_csv(output/'outer_oof_predictions.csv',index=False);dump(output/'results.json',{'status':'completed_replay_run','pooled_outer_oof':score(y,oof_probability),'records':records,'note':'This is a new replay, never overwrites the original frozen experiment.'});return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('metrics');p.add_argument('--output',type=Path,default=ROOT/'reproduced/metrics');p=sub.add_parser('replay-models');p.add_argument('--output',type=Path,default=ROOT/'reproduced/model_replay');p=sub.add_parser('verify-data');p.add_argument('--data-dir',type=Path,default=ROOT/'data/raw');p=sub.add_parser('rebuild-features');p.add_argument('--data-dir',type=Path,default=ROOT/'data/raw');p.add_argument('--output',type=Path,default=ROOT/'reproduced/features');p=sub.add_parser('refit');p.add_argument('--learner',choices=['lightgbm','logistic','catboost','xgboost'],default='lightgbm');p.add_argument('--variant',default='CoreAll_plus_Recent');p.add_argument('--features',type=Path,default=ROOT/'reproduced/features');p.add_argument('--output',type=Path,default=ROOT/'reproduced/refit');p.add_argument('--execute',action='store_true');args=parser.parse_args()
    if args.command=='metrics':metrics(args.output)
    elif args.command=='replay-models':replay_models(args.output)
    elif args.command=='verify-data':verify_data(args.data_dir)
    elif args.command=='rebuild-features':rebuild_features(args.data_dir,args.output)
    else:refit(args.learner,args.variant,args.features,args.output,args.execute)

if __name__=='__main__':sys.stdout.reconfigure(encoding='utf-8');main()
