"""Native CPU learners with explicit train-side quantization and fixed iteration logic."""
from pathlib import Path
import gc,time,json
from support import BATCH,cwd,read,dump,quantization_cpu_budget
import numpy as np


def configuration():return read(BATCH/'frozen_model_configuration.json')


def catboost_pools(train_x,valid_x,train_y,valid_y,cat_columns,quantization_folder,fit_id):
    from catboost import Pool
    params=configuration()['catboost']['parameters'];folder=Path(quantization_folder);folder.mkdir(exist_ok=True,parents=True)
    names=list(train_x);quantizer=Pool(train_x,label=train_y,cat_features=cat_columns,feature_names=names,thread_count=2)
    with quantization_cpu_budget():
        quantizer.quantize(border_count=params['border_count'],feature_border_type=params['feature_border_type'],
            nan_mode=params['nan_mode'],task_type='CPU',used_ram_limit=params['used_ram_limit'],random_seed=params['random_seed'])
    borders=folder/(fit_id+'.tsv')
    with cwd(folder):quantizer.save_quantization_borders(borders.name)
    del quantizer;gc.collect()
    # The validation labels, if present, are metric labels. All transform state
    # was fixed on train_pool before this Pool is created.
    train_pool=Pool(train_x,label=train_y,cat_features=cat_columns,feature_names=names,thread_count=2)
    valid_pool=Pool(valid_x,label=valid_y,cat_features=cat_columns,feature_names=names,thread_count=2)
    return train_pool,valid_pool,borders


def fit_catboost(train_pool,valid_pool,rounds,role,iteration,borders=None):
    from catboost import CatBoostClassifier
    params=configuration()['catboost']['parameters']
    kwargs={'input_borders':Path(borders).name} if borders is not None else {}
    model=CatBoostClassifier(iterations=int(rounds),**params,**kwargs)
    class Progress:
        def after_iteration(self,info):iteration['value']=int(info.iteration);return True
    start=time.perf_counter()
    def train():
        if role=='inner':model.fit(train_pool,eval_set=valid_pool,early_stopping_rounds=100,use_best_model=True,callbacks=[Progress()])
        else:model.fit(train_pool,use_best_model=False,callbacks=[Progress()])
    if borders is not None:
        with cwd(Path(borders).parent):train()
    else:train()
    seconds=time.perf_counter()-start;history=model.get_evals_result()
    if role=='inner':
        values=history['validation']['AUC'];best=int(model.get_best_iteration())+1
        assert best==int(np.argmax(values)+1) and 1<=best<=rounds
        assert len(values)==rounds or len(values)-best==100
        assert int(model.tree_count_)==best
    else:
        values=[];best=int(rounds);assert int(model.tree_count_)==rounds and 'validation' not in history
    return model,best,history,values,seconds


def xgboost_matrices(train_x,valid_x,train_y,valid_y):
    import xgboost as xgb
    params=configuration()['xgboost']['parameters']
    train=xgb.QuantileDMatrix(train_x,label=train_y,enable_categorical=True,max_bin=params['max_bin'],nthread=2)
    valid=xgb.QuantileDMatrix(valid_x,label=valid_y,ref=train,enable_categorical=True,max_bin=params['max_bin'],nthread=2)
    return train,valid


def fit_xgboost(train,valid,rounds,role,iteration):
    import xgboost as xgb
    params=configuration()['xgboost']['parameters'];history={}
    class Progress(xgb.callback.TrainingCallback):
        def after_iteration(self,model,epoch,evals_log):iteration['value']=int(epoch)+1;return False
    callbacks=[Progress()]
    if role=='inner':callbacks.append(xgb.callback.EarlyStopping(rounds=100,metric_name='auc',data_name='inner_validation',maximize=True,save_best=True,min_delta=0.))
    start=time.perf_counter()
    model=xgb.train(params,train,num_boost_round=int(rounds),evals=[(valid,'inner_validation')] if role=='inner' else [],
        evals_result=history,verbose_eval=False,callbacks=callbacks)
    seconds=time.perf_counter()-start
    if role=='inner':
        values=history['inner_validation']['auc'];best=int(model.best_iteration)+1
        assert best==int(np.argmax(values)+1) and 1<=best<=rounds
        assert len(values)==rounds or len(values)-best==100
        assert int(model.num_boosted_rounds())==best
    else:
        values=[];best=int(rounds);assert int(model.num_boosted_rounds())==rounds and not history
    return model,best,history,values,seconds


def predict(kind,model,valid,rounds):
    if kind=='catboost':return np.asarray(model.predict_proba(valid,ntree_end=int(rounds),thread_count=2))[:,1]
    return np.asarray(model.predict(valid,iteration_range=(0,int(rounds))),dtype=float)


def save_model(kind,model,folder,fit_id):
    folder=Path(folder);folder.mkdir(exist_ok=True,parents=True)
    if kind=='catboost':
        path=folder/(fit_id+'.cbm')
        with cwd(folder):model.save_model(path.name,format='cbm')
        params=model.get_all_params();info={'tree_count':int(model.tree_count_),'feature_names':model.feature_names_,'classes':model.classes_.tolist()}
    else:
        path=folder/(fit_id+'.ubj');path.write_bytes(model.save_raw(raw_format='ubj'))
        params=json.loads(model.save_config());info={'tree_count':int(model.num_boosted_rounds()),'feature_names':model.feature_names,'feature_types':model.feature_types,'feature_count':model.num_features()}
    return path,params,info


def load_model(kind,path):
    path=Path(path)
    if kind=='catboost':
        from catboost import CatBoostClassifier
        model=CatBoostClassifier()
        with cwd(path.parent):model.load_model(path.name,format='cbm')
        return model
    import xgboost as xgb
    return xgb.Booster(model_file=bytearray(path.read_bytes()),params={'nthread':2,'device':'cpu'})


def prediction_matrix(kind,frame,cat_columns):
    if kind=='catboost':
        from catboost import Pool
        return Pool(frame,cat_features=cat_columns,feature_names=list(frame),thread_count=2)
    import xgboost as xgb
    return xgb.DMatrix(frame,enable_categorical=True,nthread=2)
