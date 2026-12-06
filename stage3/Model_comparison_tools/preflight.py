"""Synthetic API, serialization and validation-label isolation checks; no real-data fits."""
from pathlib import Path
import sys,time,copy,gc
from support import ROOT,BATCH,FINAL,FeatureStore,dump,read,digest,ProtocolViolation,check_predictor_schema,choose_rounds
import numpy as np
import pandas as pd
import engine


def main():
    config=engine.configuration();folder=BATCH/'synthetic_preflight';folder.mkdir(exist_ok=True)
    rng=np.random.default_rng(20261117);n=120
    raw=pd.DataFrame({'app__value':rng.normal(size=n),'app__flag':np.arange(n,dtype=np.int64)%3,
        'prev__category':pd.Series(np.where(np.arange(n)%3==0,'a','b'),dtype=pd.StringDtype(storage='python'))})
    raw.loc[2,'app__value']=np.nan;raw.loc[85,'app__value']=np.nan;raw.loc[88,'prev__category']='novel';raw.loc[89,'prev__category']=pd.NA
    train_idx=np.arange(80);valid_idx=np.arange(80,120);y=(raw.app__value.fillna(0).to_numpy()+rng.normal(scale=.5,size=n)>0).astype(int)
    levels=sorted(raw.loc[train_idx,'prev__category'].dropna().unique().tolist());results=[]
    for kind in ['catboost','xgboost']:
        a=raw.iloc[train_idx].copy();b=raw.iloc[valid_idx].copy()
        for frame in [a,b]:
            cat=pd.Categorical(frame['prev__category'],categories=levels)
            if kind=='catboost':frame['prev__category']=np.where(cat.codes<0,'__MISSING_OR_UNSEEN__',np.asarray(['v_'+str(i) for i in cat.codes],dtype=object))
            else:frame['prev__category']=cat
        if kind=='catboost':dtrain,dvalid,borders=engine.catboost_pools(a,b,y[train_idx],y[valid_idx],['prev__category'],folder,'toy')
        else:dtrain,dvalid=engine.xgboost_matrices(a,b,y[train_idx],y[valid_idx])
        it={'value':0}
        fit=engine.fit_catboost if kind=='catboost' else engine.fit_xgboost
        kwargs={'borders':borders} if kind=='catboost' else {}
        model,best,history,values,seconds=fit(dtrain,dvalid,4,'inner',it,**kwargs)
        p=engine.predict(kind,model,dvalid,best);assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        path,native,info=engine.save_model(kind,model,folder,kind+'_toy')
        restored=engine.load_model(kind,path);fresh=engine.prediction_matrix(kind,b,['prev__category'])
        np.testing.assert_allclose(engine.predict(kind,restored,fresh,best),p,rtol=1e-12,atol=1e-12)
        # Fixed-round training must not change predictions when only validation metric labels change.
        if kind=='catboost':t2,v2,flip_borders=engine.catboost_pools(a,b,y[train_idx],1-y[valid_idx],['prev__category'],folder,'toy_flip')
        else:t2,v2=engine.xgboost_matrices(a,b,y[train_idx],1-y[valid_idx])
        # Outer mode deliberately supplies no eval_set at all, so v2 labels cannot be used.
        m1,_,_,_,_=fit(dtrain,dvalid,3,'outer',{'value':0},**kwargs)
        m2,_,_,_,_=fit(t2,v2,3,'outer',{'value':0},**({'borders':flip_borders} if kind=='catboost' else {}))
        np.testing.assert_allclose(engine.predict(kind,m1,dvalid,3),engine.predict(kind,m2,v2,3),rtol=0,atol=0)
        if kind=='catboost':assert engine.configuration()['catboost']['parameters']['counter_calc_method']=='SkipTest'
        results.append({'learner':kind,'synthetic_inner_early_stop_API':True,'raw_vs_quantized_saved_model_prediction_match':True,
            'fixed_round_model_unaffected_by_validation_label_flip':True,'numeric_NaN_and_unseen_category_supported':True,
            'native_serialization_roundtrip':True,'training_seconds_toy':seconds})
        del dtrain,dvalid,model,restored,fresh,t2,v2,m1,m2;gc.collect()
    # Exercise the CTR path (cardinality>one_hot_max_size), absent from the initial smoke test.
    from catboost import CatBoostClassifier,Pool
    from support import cwd
    n=1600;cat=np.arange(n)%16;signal=(cat%3==0).astype(int)
    hi=pd.DataFrame({'app__noise':rng.normal(size=n),'prev__high_card':np.asarray(['v_'+str(i) for i in cat],dtype=object)})
    a=hi.iloc[:1200].copy();b=hi.iloc[1200:].copy()
    tr,va,border=engine.catboost_pools(a,b,signal[:1200],signal[1200:],['prev__high_card'],folder,'ctr_path')
    model,best,_,_,_=engine.fit_catboost(tr,va,20,'inner',{'value':0},borders=border)
    p=model.predict_proba(va,thread_count=2)[:,1]
    path,_,_=engine.save_model('catboost',model,folder,'high_card_ctr');restored=engine.load_model('catboost',path)
    np.testing.assert_array_equal(p,restored.predict_proba(va,thread_count=2)[:,1])
    with cwd(folder):model.save_model('ctr_path.json',format='json')
    structure=read(folder/'ctr_path.json')
    assert any(s['split_type']=='OnlineCtr' for tree in structure['oblivious_trees'] for s in tree.get('splits',[]) or []),'CTR path was not exercised'
    perturb=b.copy();perturb['app__noise']=1e8;perturb['prev__high_card']='__MISSING_OR_UNSEEN__'
    vp=Pool(perturb,label=1-signal[1200:],cat_features=['prev__high_card'],thread_count=2)
    fixed=[]
    for validation in [va,vp]:
        m=CatBoostClassifier(iterations=12,input_borders=border.name,**config['catboost']['parameters'])
        with cwd(folder):m.fit(tr,eval_set=validation,use_best_model=False)
        fixed.append(m.predict_proba(va,thread_count=2)[:,1])
    np.testing.assert_array_equal(fixed[0],fixed[1])
    results.append({'learner':'catboost','high_cardinality_OnlineCtr_path_verified':True,'raw_Pool_prediction_roundtrip_verified':True,
        'fixed_round_predictions_unchanged_when_eval_features_and_labels_perturbed':True,'training_only_input_borders':True})
    rejection=[]
    def no(name,fn):
        try:fn()
        except ProtocolViolation:rejection.append({'case':name,'rejected':True});return
        raise AssertionError('Accepted illegal request: '+name)
    no('TARGET_feature',lambda:check_predictor_schema(['app__TARGET']))
    no('direct_ID_feature',lambda:check_predictor_schema(['app__SK_ID_CURR']))
    no('coverage_feature',lambda:check_predictor_schema(['prev__coverage']))
    no('wrong_median_input_count',lambda:choose_rounds([100,200]))
    no('over_budget_iteration',lambda:choose_rounds([100,200,2001]))
    assert choose_rounds([100,300,200])==200
    dump(BATCH/'preflight_checks.json',{'status':'passed','real_data_models_trained':False,'synthetic_checks':results,'rejection_tests':rejection,
        'config_sha256_used':digest(BATCH/'frozen_model_configuration.json')})
    print({'status':'synthetic_preflight_passed','learners':2,'real_data_models_trained':False},flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
