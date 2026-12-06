"""Frozen-OOF diagnostics and descriptive H3. This module never fits an estimator."""
from pathlib import Path
import sys,json,time,math,gc,traceback,hashlib
from datetime import datetime,timezone,timedelta
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.runtime/diagnostics_cpu'))
sys.path.insert(0,str(ROOT/'stage3/Model_comparison_tools'))
from support import digest,dump,read,verify_files,FeatureStore,RUNS,LIGHTGBM,FINAL
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,brier_score_loss,log_loss,roc_curve,precision_recall_curve
from sklearn.calibration import calibration_curve
from scipy.special import expit

OUT=ROOT/'experiments/Diagnostics_H3_v1'
TABLES=OUT/'tables'
FIGS=OUT/'figures'
DATA=ROOT/'data/raw/application_train.csv'
SOURCES={'b0_lightgbm':ROOT/'experiments/B0_lightgbm_cpu_v1','core_lightgbm':LIGHTGBM,**RUNS}
PREDICTORS=[*SOURCES,'ensemble']
GROUP_MODELS=['b0_lightgbm','core_lightgbm','ensemble']
CAPACITIES=[.01,.05,.10,.20]
SEED=20261117
DISPLAY={'b0_lightgbm':'B0 LightGBM','core_lightgbm':'Core LightGBM','catboost':'CatBoost','xgboost':'XGBoost','ensemble':'Equal ensemble'}


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def csv(name,frame):
    TABLES.mkdir(parents=True,exist_ok=True)
    frame.to_csv(TABLES/name,index=False,encoding='utf-8-sig',na_rep='')
    return frame
def require(condition,message):
    if not condition:raise ValueError(message)
def ratio(a,b):return float(a/b) if b else np.nan
def check_inputs():
    cfg=read(OUT/'diagnostic_protocol.json')
    for path,h in cfg['protected_inputs_sha256'].items():require(digest(ROOT/path)==h,'Protected input modified: '+path)
    return cfg


def load_oof():
    keys=pd.read_csv(FINAL/'row_keys.csv')
    fold=pd.read_csv(ROOT/'stage2/fold_assignments.csv')
    require(len(keys)==307511 and keys.SK_ID_CURR.is_unique,'Invalid root keys')
    np.testing.assert_array_equal(keys.row_index,np.arange(len(keys)))
    np.testing.assert_array_equal(keys.SK_ID_CURR,fold.SK_ID_CURR)
    predictions={}
    for model,folder in [*SOURCES.items(),('ensemble',ROOT/'experiments/Model_comparison_v1')]:
        path=folder/('ensemble_outer_oof_predictions.csv' if model=='ensemble' else 'outer_oof_predictions.csv')
        frame=pd.read_csv(path,float_precision='round_trip')
        validate_oof(frame,keys,fold.outer_validation_fold.to_numpy())
        predictions[model]=frame.probability_target1.to_numpy()
    np.testing.assert_array_equal(predictions['ensemble'],np.mean(np.column_stack([predictions[x] for x in ['core_lightgbm','catboost','xgboost']]),axis=1,dtype=np.float64))
    ytable=pd.read_csv(DATA,usecols=['SK_ID_CURR','TARGET'])
    np.testing.assert_array_equal(ytable.SK_ID_CURR,keys.SK_ID_CURR)
    return keys,fold.outer_validation_fold.to_numpy(),ytable.TARGET.to_numpy(dtype=np.int8),predictions


def validate_oof(frame,keys,folds):
    require(len(frame)==len(keys) and frame.row_index.is_unique and frame.SK_ID_CURR.is_unique,'Invalid OOF cardinality')
    np.testing.assert_array_equal(frame.row_index,keys.row_index)
    np.testing.assert_array_equal(frame.SK_ID_CURR,keys.SK_ID_CURR)
    np.testing.assert_array_equal(frame.outer_fold,folds)
    p=frame.probability_target1.to_numpy()
    require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid OOF probabilities')


def prepare():
    OUT.mkdir(exist_ok=True,parents=True);TABLES.mkdir(exist_ok=True);FIGS.mkdir(exist_ok=True)
    if (OUT/'diagnostic_protocol.json').exists():
        check_inputs();print('Existing diagnostic definitions verified; no definitions changed.');return
    # Group definitions and samples use X / frozen fold membership only, no TARGET.
    app=pd.read_csv(DATA,usecols=['SK_ID_CURR','DAYS_BIRTH','AMT_INCOME_TOTAL','NAME_EDUCATION_TYPE','OCCUPATION_TYPE'])
    coverage=pd.read_csv(ROOT/'stage2/evaluation_coverage.csv')
    assignments=pd.read_csv(ROOT/'stage2/fold_assignments.csv')
    np.testing.assert_array_equal(app.SK_ID_CURR,coverage.SK_ID_CURR)
    np.testing.assert_array_equal(app.SK_ID_CURR,assignments.SK_ID_CURR)
    require(len(app)==307511 and app.SK_ID_CURR.is_unique,'Root population changed')
    groups=coverage.copy()
    age=-app.DAYS_BIRTH/365.25
    groups['age_band']=pd.cut(age,[0,30,40,50,60,120],right=False,labels=['<30','30-39','40-49','50-59','60+']).astype('string').fillna('__MISSING_OR_INVALID__')
    income=app.AMT_INCOME_TOTAL.where(app.AMT_INCOME_TOTAL>0)
    bounds=np.unique(np.quantile(income.dropna(),[.2,.4,.6,.8])).tolist()
    groups['income_band']=pd.cut(income,[-np.inf,*bounds,np.inf],right=True,labels=['Q'+str(i+1) for i in range(len(bounds)+1)]).astype('string').fillna('__MISSING_OR_INVALID__')
    for source,target in [('NAME_EDUCATION_TYPE','education'),('OCCUPATION_TYPE','occupation')]:
        require(not app[source].dropna().eq('__MISSING__').any(),'Reserved missing token collision')
        groups[target]=app[source].astype('string').fillna('__MISSING__')
    groups['outer_fold']=assignments.outer_validation_fold
    csv('frozen_groups.csv',groups)
    samples=[];indices=np.load(ROOT/'stage2/nested_fold_indices.npz',allow_pickle=False)
    for fold in range(1,6):
        valid=indices[f'outer_{fold}_validation_idx'];train=indices[f'outer_{fold}_train_idx']
        selected=np.sort(np.random.default_rng(SEED+fold).choice(valid,size=200,replace=False))
        require(not np.intersect1d(selected,train).size,'SHAP sample touched training rows')
        samples.extend({'outer_fold':fold,'row_index':int(i),'SK_ID_CURR':int(app.SK_ID_CURR.iloc[i]),'seed':SEED+fold} for i in selected)
    csv('shap_sample_1000.csv',pd.DataFrame(samples))
    inputs=[DATA,ROOT/'stage2/freeze_manifest.json',ROOT/'stage2/protocol.json',ROOT/'stage2/evaluation_coverage.csv',ROOT/'stage2/fold_assignments.csv',ROOT/'stage2/nested_fold_indices.npz',FINAL/'freeze_manifest.json',ROOT/'experiments/Model_comparison_v1/delivery_manifest.json',ROOT/'experiments/Model_comparison_v1/frozen_model_configuration.json',ROOT/'experiments/Model_comparison_v1/H2_closure.json',ROOT/'experiments/Model_comparison_v1/H2_closure.md',ROOT/'experiments/H2_core_v1/batch_pre_registration.json',ROOT/'experiments/H2_core_v1/H2_core_report.md',TABLES/'frozen_groups.csv',TABLES/'shap_sample_1000.csv']
    for model,folder in SOURCES.items():
        require(read(folder/'verification.json')['status']=='passed','Prior model unverified')
        verify_files(read(folder/'output_manifest.json'),folder)
        inputs.extend(folder/x for x in ['outer_oof_predictions.csv','results.json','verification.json','run_spec.json','output_manifest.json'])
    comparison=ROOT/'experiments/Model_comparison_v1'
    inputs.extend(comparison/x for x in ['ensemble_outer_oof_predictions.csv','recommendation.json','equal_probability_ensemble_specification.json','verification.json'])
    for fold in range(1,6):inputs.extend(RUNS['catboost']/part/f'outer_{fold}{suffix}' for part,suffix in [('models','.cbm'),('mappings','.json'),('fit_audits','.json')])
    cfg={'created_at':now(),'scope':'OOF diagnostics, descriptive H3 and CatBoost-only explanation','model_training_calls':0,'calibrator_fitted':False,'features_parameters_weights_unchanged':True,'predictors':PREDICTORS,'group_predictors':GROUP_MODELS,'capacities':CAPACITIES,'top_k_rule':'floor(n * capacity); descending risk; ascending original row_index only breaks exact ties','audit_estimands':{'shared_queue':'Select top-k over the whole current scope, then evaluate induced decisions within each group (primary).','within_group':'Select top-k within each group independently (secondary; hypothetical quota, not a deployment recommendation).'},'overall_scope':'pooled original OOF; model scales may differ across folds','fold_pooled_scope':'separate top-k per validation fold, then pool decisions; ceil/floor rounding differs from pooled ranking','group_dimensions':[c for c in groups if c not in ['row_index','SK_ID_CURR','outer_fold']],'main_H3_dimensions':['eval_domain','eval_breadth_band'],'age_definition':'-DAYS_BIRTH/365.25; fixed <30,30-39,40-49,50-59,60+ bands; no calendar inferred','income_definition':{'type':'pooled-X-only descriptive quintiles, equal values stay together','upper_inclusive_internal_bounds':bounds,'units':'anonymous data monetary units; no currency inference','used_for_predictors_or_training':False},'calibration':{'bins':10,'strategy':'quantile, sklearn calibration_curve convention; tied/empty bins may reduce effective count','fitting':False},'low_support_flag':'n<200 or positives<20 or negatives<20; retain all groups, flag rather than drop','undefined_metrics':'AUC unavailable with one class; AP unavailable if no positives; zero-denominator audit rates unavailable','SHAP':{'model':'corresponding saved outer CatBoost only','rows_per_outer_fold':200,'sampling':'uniform without replacement, before looking at outcomes or errors','seed_base':SEED,'seed_per_fold':'base + outer_fold','type':'native ShapValues, Regular, raw formula (log odds), 2 CPU threads','fallback':'saved-model PredictionValuesChange importance only on failure; no claim of local signed SHAP then','labels_supplied_to_explanation':False,'cohort_explanations':'Report CatBoost error labels and ensemble error labels separately; SHAP never explains ensemble directly.'},'H3_limits':['same LightGBM estimator family/config, separately inner-selected rounds; not identical capacity','descriptive subgroup heterogeneity, no interaction-significance or causal claim','H3 is not V3; no coverage-holdout refitting or challenge split created'],'protected_inputs_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):digest(p) for p in inputs}}
    dump(OUT/'diagnostic_protocol.json',cfg)
    print(json.dumps({'status':'definitions_frozen','groups':len(cfg['group_dimensions']),'income_bounds':bounds,'sample_rows':len(samples),'protected_inputs':len(inputs)},ensure_ascii=False))


def scopes(folds):return [('pooled',np.arange(len(folds)))]+[(f'fold_{i}',np.flatnonzero(folds==i)) for i in range(1,6)]
def ranking(p,rows):return np.lexsort((np.asarray(rows),-np.asarray(p)))
def select(p,rows,q):
    mask=np.zeros(len(p),dtype=bool);k=int(math.floor(len(p)*q));mask[ranking(p,rows)[:k]]=True;return mask
def scores(y,p):
    n=len(y);pos=int(np.sum(y));neg=n-pos
    return {'n':n,'positives':pos,'negatives':neg,'prevalence':ratio(pos,n),'roc_auc':float(roc_auc_score(y,p)) if pos and neg else np.nan,'average_precision':float(average_precision_score(y,p)) if pos else np.nan,'brier':float(brier_score_loss(y,p)) if n else np.nan,'log_loss':float(log_loss(y,p,labels=[0,1])) if n else np.nan,'mean_probability':float(np.mean(p)) if n else np.nan,'low_support':bool(n<200 or pos<20 or neg<20)}
def audit(y,review):
    n=len(y);pos=int(y.sum());neg=n-pos;k=int(review.sum());tp=int(y[review].sum());fp=k-tp;fn=pos-tp;tn=neg-fp
    precision=ratio(tp,k);base=ratio(pos,n)
    return {'n':n,'positives':pos,'reviewed':k,'review_rate':ratio(k,n),'TP':tp,'FP':fp,'FN':fn,'TN':tn,'precision':precision,'recall':ratio(tp,pos),'FPR':ratio(fp,neg),'lift':ratio(precision,base) if base else np.nan}
def error_labels(y,review):return np.select([review&(y==1),review&(y==0),~review&(y==1)],['TP','FP','FN'],default='TN')
def quantile_calibration(y,p,n_bins=10):
    edges=np.percentile(p,np.linspace(0,100,n_bins+1));ids=np.searchsorted(edges[1:-1],p)
    result=[]
    for b in range(n_bins):
        s=ids==b
        if not s.any():continue
        result.append({'bin':b+1,'n':int(s.sum()),'positives':int(y[s].sum()),'edge_low':float(edges[b]),'edge_high':float(edges[b+1]),'min_probability':float(p[s].min()),'max_probability':float(p[s].max()),'mean_probability':float(p[s].mean()),'observed_rate':float(y[s].mean()),'observed_minus_predicted':float(y[s].mean()-p[s].mean())})
    expected_y,expected_p=calibration_curve(y,p,n_bins=n_bins,strategy='quantile')
    np.testing.assert_allclose([r['observed_rate'] for r in result],expected_y,rtol=0,atol=1e-14)
    np.testing.assert_allclose([r['mean_probability'] for r in result],expected_p,rtol=0,atol=1e-14)
    return result


def compute_metrics():
    cfg=check_inputs();keys,folds,y,ps=load_oof();group_frame=pd.read_csv(TABLES/'frozen_groups.csv',dtype={c:'string' for c in cfg['group_dimensions']})
    np.testing.assert_array_equal(group_frame.SK_ID_CURR,keys.SK_ID_CURR)
    performance=[];calibration=[];capacity=[];group_metrics=[];group_audit=[];thresholds=[];decisions=keys.copy();decisions['outer_fold']=folds;decisions['TARGET_evaluation_only']=y
    for name,p in ps.items():
        for scope,ix in scopes(folds):
            yy,pp=y[ix],p[ix];performance.append({'predictor':name,'scope':scope,**scores(yy,pp)})
            calibration.extend({'predictor':name,'scope':scope,**r} for r in quantile_calibration(yy,pp))
            chosen={q:select(pp,ix,q) for q in CAPACITIES}
            for q,mask in chosen.items():
                a=audit(yy,mask);threshold=float(pp[mask].min()) if mask.any() else np.nan
                capacity.append({'predictor':name,'scope':scope,'capacity':q,**a})
                thresholds.append({'predictor':name,'scope':scope,'capacity':q,'reviewed':int(mask.sum()),'minimum_reviewed_probability':threshold,'maximum_unreviewed_probability':float(pp[~mask].max()) if (~mask).any() else np.nan,'n_tied_at_cutoff':int((pp==threshold).sum()),'reviewed_tied_at_cutoff':int(((pp==threshold)&mask).sum())})
                if q==.1:
                    if scope=='pooled':decisions[name+'_pooled_review10']=mask
                    else:
                        col=name+'_fold_review10'
                        if col not in decisions:decisions[col]=False
                        decisions.loc[ix,col]=mask
            if name not in GROUP_MODELS:continue
            for dimension in cfg['group_dimensions']:
                values=group_frame[dimension].iloc[ix].astype(str).to_numpy()
                for value in sorted(np.unique(values)):
                    mask=values==value;rows=ix[mask];gy,gp=yy[mask],pp[mask];meta={'predictor':name,'scope':scope,'dimension':dimension,'group':value}
                    group_metrics.append({**meta,**scores(gy,gp)})
                    for q in CAPACITIES:
                        for policy,review in [('shared_queue',chosen[q][mask]),('within_group',select(gp,rows,q))]:group_audit.append({**meta,'capacity':q,'policy':policy,**audit(gy,review)})
        for policy in ['pooled','fold']:
            decisions[name+'_'+policy+'_error10']=error_labels(y,decisions[name+'_'+policy+'_review10'].to_numpy())
        for q in CAPACITIES:
            pooled=np.zeros(len(y),dtype=bool)
            for fold in range(1,6):
                ix=np.flatnonzero(folds==fold);pooled[ix]=select(p[ix],ix,q)
            capacity.append({'predictor':name,'scope':'fold_decisions_pooled','capacity':q,**audit(y,pooled)})
    csv('performance.csv',pd.DataFrame(performance));csv('quantile_calibration.csv',pd.DataFrame(calibration));csv('audit_capacity.csv',pd.DataFrame(capacity));csv('audit_thresholds.csv',pd.DataFrame(thresholds));gm=csv('group_performance.csv',pd.DataFrame(group_metrics));ga=csv('group_audit.csv',pd.DataFrame(group_audit));csv('decisions_10pct.csv',decisions)
    idx=['scope','dimension','group'];left=gm[gm.predictor=='b0_lightgbm'].set_index(idx);right=gm[gm.predictor=='core_lightgbm'].set_index(idx)
    require(left.index.equals(right.index),'H3 paired groups misaligned')
    h3=left[['n','positives','negatives','prevalence','low_support']].copy()
    for metric in ['roc_auc','average_precision','brier']:
        h3['B0_'+metric]=left[metric];h3['Core_'+metric]=right[metric];h3['delta_'+metric]=right[metric]-left[metric]
    csv('H3_paired_group_increment.csv',h3.reset_index())
    summaries=[]
    for (dim,group),part in h3.reset_index().groupby(['dimension','group'],sort=False):
        ff=part[part.scope!='pooled'];r={'dimension':dim,'group':group,'n':int(part[part.scope=='pooled'].n.iloc[0]),'positives':int(part[part.scope=='pooled'].positives.iloc[0])}
        for metric in ['roc_auc','average_precision','brier']:
            vals=ff['delta_'+metric].dropna();r.update({'mean_fold_delta_'+metric:float(vals.mean()) if len(vals) else np.nan,'sd_fold_delta_'+metric:float(vals.std(ddof=1)) if len(vals)>1 else np.nan,'valid_folds_'+metric:len(vals),'positive_folds_'+metric:int((vals>0).sum()),'fold_min_delta_'+metric:float(vals.min()) if len(vals) else np.nan,'fold_max_delta_'+metric:float(vals.max()) if len(vals) else np.nan})
        summaries.append(r)
    csv('H3_group_fold_summary.csv',pd.DataFrame(summaries))
    aa=ga[ga.predictor=='b0_lightgbm'].set_index(idx+['capacity','policy']);bb=ga[ga.predictor=='core_lightgbm'].set_index(idx+['capacity','policy']);require(aa.index.equals(bb.index),'H3 audit pairing failed')
    out=aa[['n','positives']].copy()
    for metric in ['reviewed','precision','recall','FPR','lift']:
        out['B0_'+metric]=aa[metric];out['Core_'+metric]=bb[metric];out['delta_'+metric]=bb[metric]-aa[metric]
    csv('H3_paired_group_audit.csv',out.reset_index())
    error_summary=[];group_errors=[]
    for name in GROUP_MODELS+['catboost']:
        for policy in ['pooled','fold']:
            labels=decisions[name+'_'+policy+'_error10'].to_numpy()
            for label in ['TP','FP','FN','TN']:
                s=labels==label;error_summary.append({'predictor':name,'decision_policy':policy,'error_type':label,'n':int(s.sum()),'mean_probability':float(ps[name][s].mean()) if s.any() else np.nan,'mean_ensemble_probability':float(ps['ensemble'][s].mean()) if s.any() else np.nan,'mean_b0_probability':float(ps['b0_lightgbm'][s].mean()) if s.any() else np.nan})
            if name!='ensemble':continue
            for dim in cfg['group_dimensions']:
                for value,gg in group_frame.groupby(dim,dropna=False):
                    ix=gg.index.to_numpy();r={'decision_policy':policy,'dimension':dim,'group':str(value),'n':len(ix),'positives':int(y[ix].sum())}
                    for label in ['TP','FP','FN','TN']:r[label]=int((labels[ix]==label).sum())
                    r.update({'FPR':ratio(r['FP'],r['FP']+r['TN']),'FNR':ratio(r['FN'],r['TP']+r['FN']),'review_rate':ratio(r['TP']+r['FP'],len(ix))});group_errors.append(r)
    csv('error10_summary.csv',pd.DataFrame(error_summary));csv('error10_groups.csv',pd.DataFrame(group_errors))
    shift=[]
    for policy in ['pooled','fold']:
        before=decisions['b0_lightgbm_'+policy+'_review10'].to_numpy();after=decisions['core_lightgbm_'+policy+'_review10'].to_numpy()
        for name,mask in [('both_reviewed',before&after),('B0_only_reviewed',before&~after),('Core_only_reviewed',~before&after),('neither_reviewed',~before&~after)]:shift.append({'decision_policy':policy,'transition':name,'n':int(mask.sum()),'positives':int(y[mask].sum()),'negatives':int(mask.sum()-y[mask].sum())})
    csv('B0_Core_review10_transitions.csv',pd.DataFrame(shift))
    print(json.dumps({'status':'metrics_complete','performance_rows':len(performance),'group_metrics_rows':len(group_metrics),'group_audit_rows':len(group_audit),'calibration_fitted':False}))
    return pd.DataFrame(performance)


def compute_shap():
    import engine
    from catboost import Pool
    cfg=check_inputs();keys,folds,y,ps=load_oof();store=FeatureStore();sample=pd.read_csv(TABLES/'shap_sample_1000.csv');audit_dir=OUT/'shap';audit_dir.mkdir(exist_ok=True)
    decisions=pd.read_csv(TABLES/'decisions_10pct.csv');catalog=pd.read_csv(FINAL/'feature_catalog.csv');catalog.index=catalog.feature
    fold_checks=[];all_values=[];all_rows=[];local=[];native=[]
    for fold in range(1,6):
        rows=sample.loc[sample.outer_fold==fold,'row_index'].to_numpy(dtype=np.int64);np.testing.assert_array_equal(folds[rows],np.repeat(fold,200))
        name=f'outer_{fold}';folder=RUNS['catboost'];audit_path=audit_dir/f'{name}_audit.json'
        mapping=read(folder/'mappings'/f'{name}.json');fold_indices=np.load(ROOT/'stage2/nested_fold_indices.npz',allow_pickle=False)
        expected=store.fit_vocabulary(fold_indices[name+'_train_idx'],fold_indices[name+'_train_idx'])
        require(mapping['vocabulary']==expected,'Saved training vocabulary changed')
        if audit_path.exists():
            info=read(audit_path)
            require(info['model_sha256']==digest(folder/'models'/f'{name}.cbm'),'SHAP model changed')
            for rel,h in info['artifacts_sha256'].items():require(digest(OUT/rel)==h,'SHAP checkpoint changed')
            print(json.dumps({'fold':fold,'status':'verified_SHAP_checkpoint_reused'}),flush=True)
        else:
            frame=store.frame(rows,mapping['vocabulary'],'catboost');store.release_numeric_pages();pool=Pool(frame,cat_features=store.cats,feature_names=store.names,thread_count=2)
            pool_labels=pool.get_label()
            require(pool_labels is None or len(pool_labels)==0,'Explanation Pool must not carry labels')
            model=engine.load_model('catboost',folder/'models'/f'{name}.cbm')
            probability=np.asarray(model.predict_proba(pool,thread_count=2))[:,1];raw=np.asarray(model.predict(pool,prediction_type='RawFormulaVal',thread_count=2))
            np.testing.assert_allclose(probability,ps['catboost'][rows],rtol=0,atol=2e-12)
            np.testing.assert_allclose(expit(raw),probability,rtol=0,atol=2e-12)
            start=time.perf_counter();print(json.dumps({'fold':fold,'status':'CatBoost_native_SHAP_started','rows':len(rows),'columns':len(store.names),'labels_supplied':False}),flush=True)
            artifacts=[]
            try:
                values=np.asarray(model.get_feature_importance(data=pool,type='ShapValues',shap_calc_type='Regular',thread_count=2),dtype=np.float64)
                require(values.shape==(200,1518) and np.isfinite(values).all(),'Unexpected SHAP shape/value')
                additive_error=float(np.abs(values.sum(axis=1)-raw).max())
                require(additive_error<1e-7,'SHAP raw-logit additivity failed')
                file=audit_dir/f'{name}_ShapValues.npz'
                np.savez_compressed(file,row_index=rows,feature_names=np.asarray(store.names),contributions=values[:,:-1],expected_raw=values[:,-1],raw_formula=raw,catboost_probability=probability)
                artifacts.append(file);info={'status':'SHAP_passed','max_abs_additivity_error':additive_error,'shap_scale':'CatBoost raw margin / log odds','native_SHAP_method':'Regular','fallback':False}
            except Exception as error:
                detail={'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()}
                dump(audit_dir/f'{name}_SHAP_failure.json',detail);artifacts.append(audit_dir/f'{name}_SHAP_failure.json')
                importance=np.asarray(model.get_feature_importance(type='PredictionValuesChange',thread_count=2),dtype=float)
                require(importance.shape==(1517,) and np.isfinite(importance).all(),'Native fallback also failed')
                file=audit_dir/f'{name}_native_importance.csv';pd.DataFrame({'feature':store.names,'importance':importance}).to_csv(file,index=False);artifacts.append(file)
                info={'status':'native_importance_fallback','fallback':True,'failure':detail,'local_explanation_available':False}
            info.update({'outer_fold':fold,'rows':200,'model_sha256':digest(folder/'models'/f'{name}.cbm'),'mapping_sha256':digest(folder/'mappings'/f'{name}.json'),'sample_sha256':digest(TABLES/'shap_sample_1000.csv'),'Pool_has_labels':False,'prediction_matches_saved_CatBoost_OOF':True,'calculation_seconds':time.perf_counter()-start,'device':'CPU','threads':2,'artifacts_sha256':{str(f.relative_to(OUT)).replace('\\','/'):digest(f) for f in artifacts}})
            dump(audit_path,info);del frame,pool,model;gc.collect()
        fold_checks.append(info)
        if info['fallback']:
            nt=pd.read_csv(audit_dir/f'{name}_native_importance.csv');nt['outer_fold']=fold;native.extend(nt.to_dict('records'));continue
        saved=np.load(audit_dir/f'{name}_ShapValues.npz',allow_pickle=False);values=saved['contributions'];all_values.append(values);all_rows.extend(rows.tolist())
        for j,row in enumerate(rows):
            top=np.argsort(-np.abs(values[j]),kind='stable')[:12]
            for rank,feature_index in enumerate(top,1):
                feature=store.names[feature_index]
                if feature in store.cats:value=store.raw_categories[feature].iloc[row]
                else:
                    dtype,column=store.position[feature]
                    arr=np.load(FINAL/store.layout[dtype]['file'],mmap_mode='r',allow_pickle=False);value=arr[row,column].item();arr._mmap.close()
                local.append({'outer_fold':fold,'row_index':int(row),'SK_ID_CURR':int(keys.SK_ID_CURR.iloc[row]),'rank_abs':rank,'feature':feature,'block':catalog.loc[feature,'block'],'feature_value':str(value),'SHAP_raw_log_odds':float(values[j,feature_index]),'expected_raw':float(saved['expected_raw'][j]),'catboost_raw_formula':float(saved['raw_formula'][j]),'catboost_probability':float(ps['catboost'][row]),'ensemble_probability':float(ps['ensemble'][row]),'TARGET_evaluation_only':int(y[row]),'catboost_error_fold10':decisions.catboost_fold_error10.iloc[row],'ensemble_error_fold10':decisions.ensemble_fold_error10.iloc[row]})
        print(json.dumps({'fold':fold,'status':info['status'],'seconds':info['calculation_seconds']}),flush=True)
    csv('SHAP_local_top12.csv',pd.DataFrame(local));csv('native_fallback_importance.csv',pd.DataFrame(native,columns=['feature','importance','outer_fold']))
    sample_result=sample.copy()
    for name in ['catboost','ensemble']:
        sample_result[name+'_probability']=ps[name][sample_result.row_index]
        for policy in ['pooled','fold']:sample_result[name+'_'+policy+'_error10']=decisions[name+'_'+policy+'_error10'].iloc[sample_result.row_index].to_numpy()
    sample_result['TARGET_evaluation_only']=y[sample_result.row_index];csv('SHAP_sample_predictions_errors.csv',sample_result)
    global_rows=[];error_rows=[];block_rows=[]
    if all_values:
        values=np.concatenate(all_values);rows=np.asarray(all_rows);mean_abs=np.abs(values).mean(axis=0)
        for k,feature in enumerate(store.names):global_rows.append({'feature':feature,'block':catalog.loc[feature,'block'],'mean_abs_SHAP':float(mean_abs[k]),'mean_signed_SHAP':float(values[:,k].mean()),'sample_n':len(rows)})
        for labeling in ['catboost_fold_error10','ensemble_fold_error10']:
            labels=decisions[labeling].iloc[rows].to_numpy()
            for label in ['TP','FP','FN','TN']:
                subset=values[labels==label]
                for k,feature in enumerate(store.names):error_rows.append({'error_label_source':labeling,'error_type':label,'n':len(subset),'feature':feature,'block':catalog.loc[feature,'block'],'mean_abs_SHAP':float(np.abs(subset[:,k]).mean()) if len(subset) else np.nan,'mean_signed_SHAP':float(subset[:,k].mean()) if len(subset) else np.nan})
        for block in catalog.block.unique():
            keep=np.flatnonzero(catalog.block.to_numpy()==block);signed=values[:,keep].sum(axis=1)
            block_rows.append({'block':block,'feature_count':len(keep),'sum_feature_mean_abs_SHAP':float(mean_abs[keep].sum()),'mean_abs_of_block_signed_sum':float(np.abs(signed).mean()),'note':'Correlated features can share/reassign attribution; neither total proves source causal value.'})
    csv('SHAP_global.csv',pd.DataFrame(global_rows).sort_values('mean_abs_SHAP',ascending=False) if global_rows else pd.DataFrame(columns=['feature','block','mean_abs_SHAP','mean_signed_SHAP','sample_n']));csv('SHAP_by_error.csv',pd.DataFrame(error_rows));csv('SHAP_by_block.csv',pd.DataFrame(block_rows))
    status={'status':'passed' if all(not r['fallback'] for r in fold_checks) else 'completed_with_declared_fallback','sampling_seed_base':SEED,'sample_n':1000,'successful_SHAP_folds':sum(not r['fallback'] for r in fold_checks),'fallback_folds':sum(r['fallback'] for r in fold_checks),'all_samples_are_corresponding_validation_rows':True,'models_refitted':False,'ensemble_SHAP_claimed':False,'folds':fold_checks}
    dump(OUT/'SHAP_verification.json',status);store.release_numeric_pages();print(json.dumps({k:v for k,v in status.items() if k!='folds'}));return status


def make_figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from textwrap import fill
    def shorten(text,width,placeholder='...'):
        return fill(str(text).replace('_','_ '),width=width,break_long_words=False,break_on_hyphens=False).replace('_ ','_')
    check_inputs();keys,folds,y,ps=load_oof();plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,'savefig.dpi':180,'axes.grid':False})
    colors={'b0_lightgbm':'#8B949E','core_lightgbm':'#2467A6','catboost':'#E09B32','xgboost':'#6D7782','ensemble':'#167D70'}
    def save(fig,name):
        fig.savefig(FIGS/(name+'.png'),bbox_inches='tight',facecolor='white');fig.savefig(FIGS/(name+'.svg'),bbox_inches='tight');plt.close(fig)
    performance=pd.read_csv(TABLES/'performance.csv');cal=pd.read_csv(TABLES/'quantile_calibration.csv');cap=pd.read_csv(TABLES/'audit_capacity.csv')
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.3),layout='constrained')
    for model in PREDICTORS:
        r=performance[(performance.predictor==model)&(performance.scope=='pooled')].iloc[0];fpr,tpr,_=roc_curve(y,ps[model]);precision,recall,_=precision_recall_curve(y,ps[model])
        axes[0].plot(fpr,tpr,color=colors[model],label=f'{DISPLAY[model]} ({r.roc_auc:.4f})');axes[1].plot(recall[::max(1,len(recall)//5000)],precision[::max(1,len(recall)//5000)],color=colors[model],label=f'{DISPLAY[model]} (AP {r.average_precision:.4f})')
    axes[0].plot([0,1],[0,1],ls='--',color='#C0C4C8');axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title='Pooled OOF ROC');axes[1].axhline(y.mean(),ls='--',color='#C0C4C8');axes[1].set(xlabel='Recall',ylabel='Precision',title='Pooled OOF precision / recall',ylim=(0,1));axes[0].legend(fontsize=8);axes[1].legend(fontsize=8);save(fig,'ROC_PR_pooled')
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.5),layout='constrained')
    maximum=0
    for model in PREDICTORS:
        t=cal[(cal.predictor==model)&(cal.scope=='pooled')];maximum=max(maximum,t.mean_probability.max(),t.observed_rate.max());axes[0].plot(t.mean_probability,t.observed_rate,'o-',color=colors[model],label=DISPLAY[model],ms=4)
    axes[0].plot([0,maximum*1.06],[0,maximum*1.06],ls='--',color='#777777',label='Perfect calibration');axes[0].set(xlabel='Mean raw predicted probability',ylabel='Observed event fraction',title='Quantile calibration; no calibrator fitted');axes[0].legend(fontsize=8)
    t=cal[(cal.predictor=='ensemble')&(cal.scope=='pooled')];axes[1].bar(t.bin,t.observed_minus_predicted,color=np.where(t.observed_minus_predicted>=0,'#167D70','#B64B45'));axes[1].axhline(0,color='#555555',lw=.8);axes[1].set(xlabel='OOF risk quantile (1 = lowest)',ylabel='Observed minus predicted probability',title='Equal ensemble: signed calibration gap');save(fig,'calibration_pooled')
    fig,axes=plt.subplots(2,3,figsize=(12,7.2),layout='constrained')
    for fold,ax in zip(range(1,6),axes.flat):
        t=cal[(cal.predictor=='ensemble')&(cal.scope==f'fold_{fold}')];limit=max(t.mean_probability.max(),t.observed_rate.max())*1.1;ax.plot([0,limit],[0,limit],ls='--',color='#777777');ax.plot(t.mean_probability,t.observed_rate,'o-',color=colors['ensemble'],ms=4);ax.set(title=f'Validation fold {fold}',xlabel='Mean predicted probability',ylabel='Observed fraction')
    axes.flat[-1].axis('off');axes.flat[-1].text(.03,.85,'Equal-probability ensemble\n10 score-quantile bins per fold\nNo label-fitted calibration\nAll validation applicants retained',va='top',linespacing=1.6);save(fig,'calibration_ensemble_by_fold')
    fig,axes=plt.subplots(1,4,figsize=(13,3.7),layout='constrained')
    for metric,ax in zip(['precision','recall','FPR','lift'],axes):
        for model in GROUP_MODELS:
            t=cap[(cap.predictor==model)&(cap.scope=='pooled')];ax.plot(t.capacity*100,t[metric],'o-',color=colors[model],label=DISPLAY[model]);ax.set(xlabel='Review capacity (%)',ylabel=metric,title=metric.capitalize());ax.set_xticks([1,5,10,20])
    axes[0].legend(fontsize=8);save(fig,'audit_capacity_pooled')
    hh=pd.read_csv(TABLES/'H3_group_fold_summary.csv');gp=pd.read_csv(TABLES/'group_performance.csv')
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.6),layout='constrained')
    for dimension,ax in zip(['eval_domain','eval_breadth_band'],axes):
        t=hh[hh.dimension==dimension].copy();labels=[str(g)+f'\nn={int(n):,}, y1={int(pos):,}' for g,n,pos in zip(t.group,t.n,t.positives)];x=np.arange(len(t));ax.barh(x,t.mean_fold_delta_roc_auc,color='#2467A6');ax.axvline(0,color='#555555',lw=.8);ax.set_yticks(x,labels);ax.set(xlabel='Mean paired fold AUC change',title=dimension.replace('eval_',''));ax.invert_yaxis()
    fig.suptitle('Descriptive H3: Core vs B0, same LightGBM family');save(fig,'H3_coverage_increment')
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5),layout='constrained')
    for dimension,ax in zip(['age_band','income_band'],axes):
        t=hh[hh.dimension==dimension].copy()
        order=['<30','30-39','40-49','50-59','60+','__MISSING_OR_INVALID__'] if dimension=='age_band' else ['Q1','Q2','Q3','Q4','Q5','__MISSING_OR_INVALID__']
        t['display_order']=t.group.map({x:i for i,x in enumerate(order)});t=t.sort_values('display_order');x=np.arange(len(t));ax.bar(x,t.mean_fold_delta_roc_auc,color='#2467A6');ax.set_xticks(x,t.group);ax.axhline(0,color='#555555',lw=.8);ax.set(xlabel=dimension,ylabel='Mean paired fold AUC change',title='Core minus B0 LightGBM')
    save(fig,'H3_age_income_increment')
    err=pd.read_csv(TABLES/'error10_summary.csv');fig,axes=plt.subplots(1,2,figsize=(11.5,4.1),layout='constrained')
    for policy,color in [('pooled','#167D70'),('fold','#7EAFA6')]:
        t=err[(err.predictor=='ensemble')&(err.decision_policy==policy)].set_index('error_type').loc[['TP','FP','FN','TN']];x=np.arange(4)+(-.18 if policy=='pooled' else .18);bars=axes[0].bar(x,t.n,width=.35,color=color,label=policy)
    axes[0].set_xticks(np.arange(4),['TP','FP','FN','TN']);axes[0].set(ylabel='Applicants',title='Top 10% review: confusion counts');axes[0].legend()
    for cls,color in [(0,'#6D7782'),(1,'#B64B45')]:axes[1].hist(ps['ensemble'][y==cls],bins=np.linspace(0,1,41),histtype='step',density=True,lw=1.5,color=color,label=f'TARGET={cls}')
    threshold=pd.read_csv(TABLES/'audit_thresholds.csv');threshold=threshold[(threshold.predictor=='ensemble')&(threshold.scope=='pooled')&(threshold.capacity==.1)].minimum_reviewed_probability.iloc[0]
    axes[1].axvline(threshold,color='#167D70',ls='--',label=f'Pooled top-10% cutoff {threshold:.3f}');axes[1].set(xlabel='Equal-ensemble OOF probability',ylabel='Class-normalized density',title='Risk overlap remains at fixed review capacity',xlim=(0,1));axes[1].legend(fontsize=8);save(fig,'error10_confusion_score_overlap')
    shap=pd.read_csv(TABLES/'SHAP_global.csv')
    if len(shap):
        t=shap.head(20).iloc[::-1];fig,ax=plt.subplots(figsize=(11,7.8),layout='constrained');ax.barh(np.arange(len(t)),t.mean_abs_SHAP,color='#2467A6');ax.set_yticks(np.arange(len(t)),[shorten(x,width=82,placeholder='...') for x in t.feature]);ax.set(xlabel='Mean absolute CatBoost SHAP (raw log odds)',title='1,000 held-out samples: corresponding CatBoost models only');save(fig,'SHAP_CatBoost_global')
        e=pd.read_csv(TABLES/'SHAP_by_error.csv');fig,axes=plt.subplots(1,2,figsize=(14,8.4),layout='constrained')
        for label,ax in zip(['FP','FN'],axes):
            t=e[(e.error_label_source=='catboost_fold_error10')&(e.error_type==label)].nlargest(10,'mean_abs_SHAP').iloc[::-1];ax.barh(np.arange(len(t)),t.mean_signed_SHAP,color=np.where(t.mean_signed_SHAP>=0,'#B64B45','#2467A6'));ax.axvline(0,color='#777777',lw=.8);ax.set_yticks(np.arange(len(t)),[shorten(x,48,placeholder='...') for x in t.feature],fontsize=8);ax.set(xlabel='Mean signed SHAP (raw log odds)',title=f'CatBoost {label}: sample n={int(t.n.iloc[0])}' if len(t) else f'{label}: no sampled cases')
        fig.suptitle('Exploratory error contributions, CatBoost top-10% decisions');save(fig,'SHAP_CatBoost_FP_FN')
        local=pd.read_csv(TABLES/'SHAP_local_top12.csv');fig,axes=plt.subplots(1,2,figsize=(14,8.4),layout='constrained')
        for label,ax in zip(['FP','FN'],axes):
            rows=local[local.catboost_error_fold10==label]
            if rows.empty:ax.axis('off');continue
            row=int(rows.row_index.min());t=local[local.row_index==row].sort_values('rank_abs').head(8);meta=t.iloc[0];raw=float(meta.catboost_raw_formula);current=float(meta.expected_raw);vals=t.SHAP_raw_log_odds.tolist();names=[shorten(x,42,placeholder='...') for x in t.feature];vals.append(raw-current-sum(vals));names.append('All remaining contributions')
            for j,(value,name) in enumerate(zip(vals,names)):
                ax.barh(j,value,left=current,color='#B64B45' if value>=0 else '#2467A6',height=.65);current+=value
            ax.axvline(float(meta.expected_raw),color='#8B949E',ls=':',label='Expected log odds');ax.axvline(raw,color='#222222',ls='--',label='Final log odds');ax.set_yticks(np.arange(len(names)),names,fontsize=8);ax.invert_yaxis();ax.set(xlabel='CatBoost raw formula / log odds',title=f'{label} example: fold {int(meta.outer_fold)}, row {row}\np={meta.catboost_probability:.3f}, TARGET={int(meta.TARGET_evaluation_only)}');ax.legend(fontsize=8)
        fig.suptitle('Illustrative CatBoost cases: minimum row index in each sampled error group');save(fig,'SHAP_CatBoost_local_examples')
    else:
        native=pd.read_csv(TABLES/'native_fallback_importance.csv')
        if len(native):
            t=native.groupby('feature').importance.mean().nlargest(20).iloc[::-1];fig,ax=plt.subplots(figsize=(10,7),layout='constrained');ax.barh(range(len(t)),t,color='#2467A6');ax.set_yticks(range(len(t)),[shorten(x,75,placeholder='...') for x in t.index]);ax.set(title='CatBoost native importance fallback; not local SHAP',xlabel='PredictionValuesChange importance');save(fig,'CatBoost_native_importance_fallback')
    print(json.dumps({'figures_png':len(list(FIGS.glob('*.png'))),'figures_svg':len(list(FIGS.glob('*.svg')))}));return sorted(FIGS.glob('*.png'))


def verify_analysis():
    cfg=check_inputs();keys,folds,y,ps=load_oof();perf=pd.read_csv(TABLES/'performance.csv');cap=pd.read_csv(TABLES/'audit_capacity.csv');cal=pd.read_csv(TABLES/'quantile_calibration.csv');gm=pd.read_csv(TABLES/'group_performance.csv',dtype={'group':'string'});ga=pd.read_csv(TABLES/'group_audit.csv',dtype={'group':'string'});groups=pd.read_csv(TABLES/'frozen_groups.csv',dtype={d:'string' for d in cfg['group_dimensions']});decisions=pd.read_csv(TABLES/'decisions_10pct.csv');tests=[]
    previous_delivery=read(ROOT/'experiments/Model_comparison_v1/delivery_manifest.json')
    for rel,entry in previous_delivery['artifacts'].items():require(digest(ROOT/rel)==entry['sha256'],'Earlier delivered artifact changed: '+rel)
    tests.append(f'All {len(previous_delivery["artifacts"])} artifacts in the prior model-comparison delivery are unchanged')
    for model,p in ps.items():
        pooled_check=perf[(perf.predictor==model)&(perf.scope=='pooled')].iloc[0]
        if model in SOURCES:
            old=read(SOURCES[model]/'results.json')['pooled_outer_oof']
            for field in ['roc_auc','average_precision','log_loss']:require(abs(float(pooled_check[field])-old[field])<2e-12,'Prior saved pooled metric differs')
            if 'brier_score' in old:require(abs(pooled_check.brier-old['brier_score'])<2e-12,'Prior saved Brier differs')
        else:
            old=pd.read_csv(ROOT/'experiments/Model_comparison_v1/model_summary.csv');old=old[old.predictor=='equal_probability_ensemble'].iloc[0]
            for new,previous in [('roc_auc','pooled_OOF_auc'),('average_precision','pooled_OOF_AP'),('log_loss','pooled_OOF_log_loss')]:require(abs(float(pooled_check[new])-float(old[previous]))<2e-12,'Frozen ensemble summary differs')
        for scope,ix in scopes(folds):
            row=perf[(perf.predictor==model)&(perf.scope==scope)].iloc[0]
            for metric,value in scores(y[ix],p[ix]).items():
                if isinstance(value,(float,np.floating)) and np.isfinite(value):require(abs(float(row[metric])-value)<2e-12,'Score recomputation failed')
            require(abs(row.brier-np.mean((y[ix]-p[ix])**2))<2e-12,'Independent Brier definition failed')
            bins=cal[(cal.predictor==model)&(cal.scope==scope)]
            require(bins.n.sum()==len(ix) and bins.positives.sum()==y[ix].sum(),'Calibration bins lost rows')
            require(abs(np.average(bins.mean_probability,weights=bins.n)-p[ix].mean())<1e-13,'Calibration weighted predictions differ')
            previous=None
            for q in CAPACITIES:
                chosen=select(p[ix],ix,q);r=cap[(cap.predictor==model)&(cap.scope==scope)&(cap.capacity==q)].iloc[0]
                require(int(r.reviewed)==int(math.floor(len(ix)*q)),'Incorrect top-k count')
                expected=audit(y[ix],chosen)
                for field in ['TP','FP','FN','TN','reviewed']:require(int(r[field])==expected[field],'Confusion counts disagree')
                if previous is not None:require((~previous|chosen).all(),'Capacity queues are not nested')
                previous=chosen
                if model in GROUP_MODELS:
                    for dim in cfg['group_dimensions']:
                        t=ga[(ga.predictor==model)&(ga.scope==scope)&(ga.capacity==q)&(ga.policy=='shared_queue')&(ga.dimension==dim)]
                        for field in ['n','positives','TP','FP','FN','TN','reviewed']:require(int(t[field].sum())==int(r[field]),'Subgroups do not reconcile: '+dim+' '+field)
        require(int(decisions[model+'_pooled_review10'].sum())==int(len(y)*.1),'Global error decisions differ')
    tests.append('All five predictors: prior saved pooled metrics reproduced; pooled/fold scores, independent Brier, quantile-bin reconciliation, capacity counts/nesting and subgroup confusion reconciliation passed')
    sample=pd.read_csv(TABLES/'shap_sample_1000.csv');fold_idx=np.load(ROOT/'stage2/nested_fold_indices.npz',allow_pickle=False)
    for fold in range(1,6):
        rows=sample[sample.outer_fold==fold].row_index.to_numpy();expected=np.sort(np.random.default_rng(SEED+fold).choice(fold_idx[f'outer_{fold}_validation_idx'],200,replace=False));np.testing.assert_array_equal(rows,expected);require(not np.intersect1d(rows,fold_idx[f'outer_{fold}_train_idx']).size,'SHAP sample leaks into train')
    tests.append('Exactly 200 label-independent sampled validation rows per fold; seed and fold exclusion independently reproduced')
    # Failure tests exercise likely silent diagnostic errors without modifying data files.
    toy_keys=pd.DataFrame({'row_index':range(5),'SK_ID_CURR':range(10,15)});toy=pd.DataFrame({'row_index':range(5),'SK_ID_CURR':range(10,15),'outer_fold':[1]*5,'probability_target1':[.1,.1,.2,.8,.9]});failures=[]
    for name,mutate in [('duplicate_key',lambda f:f.assign(SK_ID_CURR=[10,10,12,13,14])),('misordered_key',lambda f:f.iloc[::-1]),('wrong_fold',lambda f:f.assign(outer_fold=2)),('invalid_probability',lambda f:f.assign(probability_target1=1.2)),('missing_probability',lambda f:f.assign(probability_target1=np.nan))]:
        try:validate_oof(mutate(toy.copy()),toy_keys,np.ones(5,dtype=int))
        except (ValueError,AssertionError):failures.append(name)
        else:raise AssertionError('Failure test unexpectedly accepted: '+name)
    tied=np.repeat(.5,10);ids=np.arange(10)[::-1];chosen=select(tied,ids,.2);require(np.array_equal(np.sort(ids[chosen]),[0,1]),'Tie breaker is not original index')
    require(select(tied,ids,.01).sum()==0,'Floor quota for tiny group changed');require(np.isnan(scores(np.zeros(4,dtype=int),np.repeat(.1,4))['average_precision']),'No-positive AP should be unavailable');require(np.isnan(audit(np.zeros(4,dtype=int),np.zeros(4,dtype=bool))['precision']),'Zero-review precision should be unavailable')
    quantile_calibration(np.array([0,1,0,1]),np.repeat(.2,4));failures.extend(['exact_ties_deterministic_and_label_independent','tiny_group_zero_capacity','one_class_and_zero_denominator_unavailable','duplicate_quantile_edges_reconcile'])
    h3=pd.read_csv(TABLES/'H3_paired_group_increment.csv')
    for metric in ['roc_auc','average_precision','brier']:np.testing.assert_allclose(h3['Core_'+metric]-h3['B0_'+metric],h3['delta_'+metric],rtol=0,atol=2e-15,equal_nan=True)
    shap=read(OUT/'SHAP_verification.json')
    for fold in shap['folds']:
        for path,h in fold['artifacts_sha256'].items():require(digest(OUT/path)==h,'SHAP artifact changed')
    result={'status':'passed','created_at':now(),'applications':len(y),'positives':int(y.sum()),'new_model_fits':0,'calibrator_fits':0,'predictors_checked':5,'group_dimensions':len(cfg['group_dimensions']),'population_preserved':True,'checks':tests,'failure_and_boundary_tests_passed':failures,'SHAP_status':shap['status'],'SHAP_successful_folds':shap['successful_SHAP_folds'],'SHAP_fallback_folds':shap['fallback_folds'],'features_parameters_weights_and_original_records_unchanged':True,'H3_descriptive_only':True,'V3_new_split_or_training':False}
    dump(OUT/'verification.json',result);print(json.dumps(result,ensure_ascii=False));return result


def markdown_table(frame,columns=None,formats=None):
    frame=frame.copy()
    if columns is not None:frame=frame[columns]
    formats=formats or {};lines=['| '+' | '.join(frame.columns)+' |','|'+'|'.join(['---']*len(frame.columns))+'|']
    for _,row in frame.iterrows():
        values=[]
        for col,value in row.items():
            if pd.isna(value):cell='n.a.'
            elif col in formats:cell=formats[col].format(value)
            elif isinstance(value,(float,np.floating)):cell=f'{value:.6f}'
            else:cell=str(value)
            values.append(cell.replace('|','/').replace('\n',' '))
        lines.append('| '+' | '.join(values)+' |')
    return '\n'.join(lines)


def write_report():
    cfg=check_inputs();verification=read(OUT/'verification.json');perf=pd.read_csv(TABLES/'performance.csv');cap=pd.read_csv(TABLES/'audit_capacity.csv');cal=pd.read_csv(TABLES/'quantile_calibration.csv');h3=pd.read_csv(TABLES/'H3_group_fold_summary.csv',dtype={'group':'string'});paired=pd.read_csv(TABLES/'H3_paired_group_increment.csv',dtype={'group':'string'});gp=pd.read_csv(TABLES/'group_performance.csv',dtype={'group':'string'});ga=pd.read_csv(TABLES/'group_audit.csv',dtype={'group':'string'});shap=read(OUT/'SHAP_verification.json')
    main=perf[perf.predictor=='ensemble'];top=cap[(cap.predictor=='ensemble')&(cap.scope=='pooled')];top10=top[top.capacity==.1].iloc[0];fold10=cap[(cap.predictor=='ensemble')&(cap.scope=='fold_decisions_pooled')&(cap.capacity==.1)].iloc[0]
    pooled=main[main.scope=='pooled'].iloc[0];fold=main[main.scope!='pooled'];bins=cal[(cal.predictor=='ensemble')&(cal.scope=='pooled')];ece=float(np.average(np.abs(bins.observed_minus_predicted),weights=bins.n));gap=bins.iloc[np.abs(bins.observed_minus_predicted).argmax()]
    lines=['# 固定候选的 OOF 诊断、H3 描述性分析与单模型解释','',f'生成时间：{now()}。候选仍为三个模型各1/3的概率平均；本轮没有更改特征、参数、权重或拟合校准器，新增模型训练为0。全部307,511个申请均保留。','',
        '## 1. 计算事实：区分汇总OOF与逐折结果','',
        f'最终集成汇总 OOF ROC-AUC **{pooled.roc_auc:.6f}**，AP **{pooled.average_precision:.6f}**，Brier **{pooled.brier:.6f}**。五折 AUC 的算术平均为 **{fold.roc_auc.mean():.6f}**，折间样本SD **{fold.roc_auc.std(ddof=1):.6f}**；折平均与拼接OOF是不同统计量。', '',markdown_table(main,['scope','n','positives','roc_auc','average_precision','brier','log_loss']), '',
        'AP直接调用 `sklearn.metrics.average_precision_score`，没有用梯形PR-AUC替代。Brier调用二分类 `brier_score_loss`，并独立按 `mean((TARGET-p)**2)` 复算。完整表同时包含B0 LightGBM、Core LightGBM、CatBoost、XGBoost和固定集成。', '',
        '![ROC和PR](figures/ROC_PR_pooled.png)','',
        '## 2. 计算事实：分位数校准，原始概率不变','',
        f'每个模型、每个评价范围均按概率分为10个分位数箱，未见/空箱按sklearn约定处理；没有拟合概率变换。集成OOF平均预测概率 **{pooled.mean_probability:.6f}**，实际正例率 **{pooled.prevalence:.6f}**。十箱加权绝对校准偏差为 **{ece:.6f}**（仅为当前分箱下的描述量），最大绝对偏差出现在第{int(gap.bin)}箱：观测率减平均预测值 **{gap.observed_minus_predicted:+.6f}**。', '',markdown_table(bins,['bin','n','positives','mean_probability','observed_rate','observed_minus_predicted']), '',
        '![整体校准](figures/calibration_pooled.png)','', '![逐折校准](figures/calibration_ensemble_by_fold.png)','',
        '校准曲线使用外层标签描述已冻结概率与结局的关系，不改变概率。分箱曲线不能证明每个个体概率准确，折模型的概率尺度差异也可能影响拼接OOF排序。', '',
        '## 3. 计算事实：固定审核容量','',
        '`reviewed = floor(n × capacity)`，按风险概率从高到低排序；概率完全相同时，仅用原始row_index升序破同分，ID不进入模型。没有根据标签选择阈值。1%、5%、10%、20%是情境容量，不是经验证标签优化的超参数。', '',
        'Precision=TP/审核人数；Recall=TP/全部正例；FPR=FP/全部负例；Lift=Precision/当前评价范围正例率。审核指进入人工复核队列，不等同于自动拒贷。', '',markdown_table(top,['capacity','reviewed','TP','FP','FN','precision','recall','FPR','lift'],{'capacity':'{:.0%}','reviewed':'{:,.0f}','TP':'{:,.0f}','FP':'{:,.0f}','FN':'{:,.0f}'}),'',
        '整体统一排序和每折单独排序均已保存。每折容量先向下取整后合并，审核总人数可能与整体一次取整相差几人；这不是样本删失。', '',markdown_table(cap[(cap.predictor=='ensemble')&(cap.scope!='pooled')],['scope','capacity','n','reviewed','precision','recall','FPR','lift'],{'capacity':'{:.0%}','n':'{:,.0f}','reviewed':'{:,.0f}'}),'', '![审核容量](figures/audit_capacity_pooled.png)','',
        '## 4. H3：同一LightGBM下历史覆盖与分组增量','',
        '主比较为 B0 LightGBM 对 CoreAll+Recent LightGBM，保持V2样本和折索引一致；两者各自以原先内层中位轮数重训，因此控制的是算法家族与既有训练协议，并非完全相同模型容量。集成切片另列，不把更换算法的收益混入H3。', '',
        '覆盖标签直接读取stage2冻结文件，未重新推导或加入预测列。包括域覆盖、来源广度、值覆盖域、各来源information/value/month-0标记和marker-only标签，共27个分组维度（含4个人口属性维度）。覆盖广度不是历史年限。', '',
        '年龄=-DAYS_BIRTH/365.25，使用固定十岁区间；收入按全体X的分位数固定分界，内部上界为 '+str(cfg['income_definition']['upper_inclusive_internal_bounds'])+'（数据原始金额单位，未推定币种），相同收入不强制拆箱。教育、职业保留原类别，缺失单独列出。人口属性分组边界只供本轮描述，不进入训练或编码。', '',
        '### 主要覆盖切片：五折配对AUC/AP增量','',
        markdown_table(h3[h3.dimension.isin(cfg['main_H3_dimensions'])],['dimension','group','n','positives','mean_fold_delta_roc_auc','valid_folds_roc_auc','positive_folds_roc_auc','fold_min_delta_roc_auc','fold_max_delta_roc_auc','mean_fold_delta_average_precision'],{'n':'{:,.0f}','positives':'{:,.0f}'}),'',
        '![覆盖增量](figures/H3_coverage_increment.png)','',
        '### 年龄、收入、教育、职业：同模型增量','',
        markdown_table(h3[h3.dimension.isin(['age_band','income_band','education','occupation'])],['dimension','group','n','positives','mean_fold_delta_roc_auc','valid_folds_roc_auc','positive_folds_roc_auc','mean_fold_delta_average_precision'],{'n':'{:,.0f}','positives':'{:,.0f}'}),'',
        '### 最终集成的分组表现与整体10%队列下的审核表现','']
    display_dims=['age_band','income_band','education','occupation','eval_domain','eval_breadth_band']
    base=gp[(gp.predictor=='ensemble')&(gp.scope=='pooled')&(gp.dimension.isin(display_dims))]
    audits=ga[(ga.predictor=='ensemble')&(ga.scope=='pooled')&(ga.capacity==.1)&(ga.policy=='shared_queue')]
    merged=base.merge(audits[['dimension','group','reviewed','review_rate','precision','recall','FPR','lift']],on=['dimension','group'],validate='one_to_one')
    lines += [markdown_table(merged,['dimension','group','n','positives','roc_auc','average_precision','reviewed','review_rate','precision','recall','FPR','lift','low_support'],{'n':'{:,.0f}','positives':'{:,.0f}','reviewed':'{:,.0f}'}),'',
        '主审核口径为shared_queue：在当前全体/外层范围内选满固定容量后，考察组内实际分配。within_group副表在组内独立取相同比例，用来分开描述组内区分度和全局名额分配；不是部署组别阈值的建议。完整文件含全部容量、全部逐折与全部stage2覆盖维度。', '',
        'n<200、正例<20或负例<20标记low_support但不删除；AUC单类别时不可计算，无正例时AP不可解释并留空，分母为0的审核指标留空。AP和Lift依赖组内正例率，不能直接把不同群体的数值差当作模型对某群体更公平。', '',
        '### H3解释边界','',
        '事实是表中同折、同组增量及其方向。若不同覆盖组增量大小不同，它只与“覆盖相关的预测增量异质性”一致；本轮没有独立检验组别×历史特征交互的显著性，也没有识别覆盖本身的因果作用。没有历史的群体也可能因其他群体参与训练而改变决策边界并获得增量，不能由此推断其拥有未观测历史。',
        '收入和年龄分组、职业缺失、来源覆盖都可能与基线风险、样本量、匿名外部评分和历史行为混杂。未缺失职业不等于有工作，缺失职业不等于失业。本轮没有重训V3覆盖挑战，也不代表未来时间外推或公平性合规结论。','',
        '## 5. 固定10%容量下的误报与漏报','',
        f'整体一次排序：审核 **{int(top10.reviewed):,}** 人，TP **{int(top10.TP):,}**、FP **{int(top10.FP):,}**、FN **{int(top10.FN):,}**、TN **{int(top10.TN):,}**。Precision **{top10.precision:.2%}**，Recall **{top10.recall:.2%}**，FPR **{top10.FPR:.2%}**，Lift **{top10.lift:.3f}**。',
        f'逐折分别取10%后合并：审核 **{int(fold10.reviewed):,}** 人，TP **{int(fold10.TP):,}**、FP **{int(fold10.FP):,}**、FN **{int(fold10.FN):,}**、TN **{int(fold10.TN):,}**。SHAP样本的错误标签主用这个折内队列，以保持与对应验证折模型配对。整体口径错误标签也已另存。', '',
        'FP表示进入复核队列但TARGET=0，FN表示未进入该容量的队列但TARGET=1；这由固定队列容量决定，不是使用0.5分类阈值。这里的FP/FN并不直接给出经济损失或人工审核收益，数据未提供这些效用参数。', '',
        '![误报漏报与分数重叠](figures/error10_confusion_score_overlap.png)','',
        '错误分组表保存年龄、收入、教育、职业和覆盖切片的FP/FN数量、FPR/FNR与review_rate；B0至Core的10%审核队列变更表记录进入/退出者及正负例数量。行为机制解释必须区分下面的模型归因和推测。', '',
        '## 6. 仅解释CatBoost的SHAP','',
        f'固定种子基数{SEED}，每个外层验证折使用seed=基数+折号，均匀无放回抽200条，共1,000条；抽样未按标签、得分或错误类别筛选。对每个样本使用对应已保存外层CatBoost和该outer_train的原词表，解释Pool未携带标签。成功SHAP折数 **{shap["successful_SHAP_folds"]}/5**；声明的原生重要性回退折数 **{shap["fallback_folds"]}**。','',
        '原生Regular ShapValues的输出单位为CatBoost raw formula/log odds；每条记录均检查“基准值+所有特征贡献=原生raw预测”，并检查sigmoid(raw)及保存OOF概率。图中的平均绝对贡献是五个同协议CatBoost单模型对各自验证样本的描述，绝不称作三模型集成SHAP。各折模型与基准值可能不同。','']
    sg=pd.read_csv(TABLES/'SHAP_global.csv')
    if len(sg):
        lines += [markdown_table(sg.head(20),['feature','block','mean_abs_SHAP','mean_signed_SHAP','sample_n']),'', '![CatBoost贡献](figures/SHAP_CatBoost_global.png)','', '![CatBoost误报漏报贡献](figures/SHAP_CatBoost_FP_FN.png)','', '![CatBoost样本解释](figures/SHAP_CatBoost_local_examples.png)','']
    if shap['fallback_folds']:lines += ['存在SHAP失败折。失败原文及堆栈保存在shap目录；这些折只用原生PredictionValuesChange重要性，不作局部带符号解释，也不把它冒充SHAP。','']
    sample=pd.read_csv(TABLES/'SHAP_sample_predictions_errors.csv');count=[]
    for source in ['catboost_fold_error10','ensemble_fold_error10']:
        for label in ['TP','FP','FN','TN']:count.append({'error_label_source':source,'error_type':label,'sample_n':int((sample[source]==label).sum())})
    lines += [markdown_table(pd.DataFrame(count)),'',
        '**计算事实：**局部表同时保留CatBoost与集成的错误标签。按CatBoost错误组汇总SHAP可解释该单模型的贡献模式；按集成错误组汇总时，只能说“这些被集成误判的申请中，CatBoost这一个分量如何打分”，不能解释集成另外两分量。示例固定取抽样错误组中最小row_index，仅用于说明，不代表错误总体。', '',
        '**可能的解释，尚未验证：**原始分数分布有重叠，且固定审核容量会遗漏部分正例；外部评分和历史行为可能对风险排序提供互补信息。相关特征会共享或转移归因，近期与全历史汇总也可能互相替代。SHAP只描述模型相对其基准值的预测分解，不能证明某特征导致违约或造成某类错误；本轮未用新消融、干预、重新加权或调参检验这些机制。', '',
        '## 7. H2 数值门槛的解释范围','',
        '训练前批次登记固定了数据规格、窗口和拟合流程，但没有登记平均配对 ΔAUC 的数值通过门槛。`H2_closure.json` 中的 ΔAUC≥0.001 且至少4/5折为正，因此仅作为结果产生后的回顾性解释规则，不是事前确认性检验。五折重抽样区间是描述性折敏感性范围，不是总体95%置信区间。详情见 [训练前登记](../H2_core_v1/batch_pre_registration.json) 与 [H2收尾记录](../Model_comparison_v1/H2_closure.json)。', '',
        '## 8. 可复现性、保留记录与限制','',
        f'自动复核状态：**{verification["status"]}**。核验输入哈希、OOF键/折/概率方向、等权公式、AP实现、Brier定义、分位数分箱、审核人数与并列处理、分组分母、SHAP抽样与原生预测加和；失败/边界测试{len(verification["failure_and_boundary_tests_passed"])}项均通过。',
        '本轮只有诊断计算，原有模型、配置、特征、权重、stage2标签与H2记录不改动。模型和特征已经依据前序同一批外层结果被选择，当前诊断是对固定候选的描述，不是新的独立测试估计；分组很多，极端切片可能来自小样本或多重比较。分位数阈值/收入箱是评价描述量，不代表部署期可直接照用。',
        '执行版notebook在独立Jupyter内核中实际执行，保存输出与执行序号；它从已冻结输入重新计算诊断，SHAP若已有本轮已验证检查点则复用。新诊断依赖安装在项目.runtime/diagnostics_cpu，原模型依赖版本保持不变。所有表、图与执行代码均纳入交付哈希。', '',
        '## 文件入口','',
        '- [执行版notebook](diagnostics_executed.ipynb)','- [诊断协议与输入哈希](diagnostic_protocol.json)','- [全部整体/逐折指标](tables/performance.csv)','- [全部分位数校准点](tables/quantile_calibration.csv)','- [全部容量审核指标](tables/audit_capacity.csv)','- [审核阈值及并列计数](tables/audit_thresholds.csv)','- [全部分组指标](tables/group_performance.csv)','- [全部分组审核指标](tables/group_audit.csv)','- [H3逐折配对增量](tables/H3_paired_group_increment.csv)','- [H3分组五折汇总](tables/H3_group_fold_summary.csv)','- [H3配对审核增量](tables/H3_paired_group_audit.csv)','- [10%错误明细](tables/decisions_10pct.csv)','- [10%错误分组](tables/error10_groups.csv)','- [固定SHAP抽样](tables/shap_sample_1000.csv)','- [SHAP全局汇总](tables/SHAP_global.csv)','- [SHAP局部前12项](tables/SHAP_local_top12.csv)','- [SHAP复核](SHAP_verification.json)','- [自动复核](verification.json)','- [执行与交付复核](delivery_verification.json)','',
        '## 方法参考','',
        '- scikit-learn 1.7: [average_precision_score](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.average_precision_score.html)、[brier_score_loss](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.brier_score_loss.html)、[calibration_curve](https://scikit-learn.org/1.7/modules/generated/sklearn.calibration.calibration_curve.html)。',
        '- CatBoost官方文档：[ShapValues](https://catboost.ai/docs/en/concepts/shap-values)、[get_feature_importance](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier_get_feature_importance)。']
    (OUT/'diagnostic_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps({'report':str(OUT/'diagnostic_report.md'),'ensemble_pooled_auc':pooled.roc_auc,'ensemble_AP':pooled.average_precision,'ensemble_Brier':pooled.brier,'top10_TP':int(top10.TP),'top10_FP':int(top10.FP),'top10_FN':int(top10.FN)},ensure_ascii=False));return OUT/'diagnostic_report.md'


if __name__=='__main__':
    import argparse
    sys.stdout.reconfigure(encoding='utf-8');parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','metrics','shap','figures','verify','report']);args=parser.parse_args();{'prepare':prepare,'metrics':compute_metrics,'shap':compute_shap,'figures':make_figures,'verify':verify_analysis,'report':write_report}[args.stage]()
