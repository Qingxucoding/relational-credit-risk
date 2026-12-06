"""Fold-local native categorical handling and fixed LightGBM parameters."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'.runtime/logistic_cpu'))
sys.path.insert(0,str(ROOT/'.runtime/lightgbm_cpu'))
sys.path.insert(0,str(ROOT/'stage2'))
sys.path.insert(0,str(ROOT/'stage3/B0_v1'))
import hashlib,json,ctypes,os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,log_loss,average_precision_score,brier_score_loss
from protocol_guards import check_training_scope,check_predictor_schema,authorize_labels,ProtocolViolation


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def row_digest(rows):return hashlib.sha256(np.asarray(rows,dtype='<i8').tobytes()).hexdigest()


def state_digest(state):return hashlib.sha256(json.dumps(state,ensure_ascii=False,sort_keys=True,allow_nan=False).encode()).hexdigest()


def dump(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def fit_categories(train_x,cat_columns,train_rows,allowed_rows,y=None):
    if y is not None:raise ProtocolViolation('Categorical vocabulary must not receive labels')
    check_training_scope(train_rows,allowed_rows);check_predictor_schema(list(train_x))
    return {c:sorted(train_x[c].dropna().unique().tolist()) for c in cat_columns}


def align_categories(x,vocab,feature_order):
    if list(x)!=list(feature_order):raise ProtocolViolation('B0 feature schema changed')
    check_predictor_schema(list(x))
    result=x.copy(deep=False)  # pandas 3 copy-on-write; values and dtypes unchanged
    for name,levels in vocab.items():result[name]=pd.Categorical(x[name],categories=levels,ordered=False)
    return result


def choose_rounds(values):
    if len(values)!=3 or any(not isinstance(v,(int,np.integer)) or v<1 or v>2000 for v in values):
        raise ProtocolViolation('Exactly three valid inner best_iteration values in 1..2000 are required')
    return int(sorted(values)[1])


def parameters(rounds):
    if not 1<=rounds<=2000:raise ProtocolViolation('Invalid boosting round count')
    return {'objective':'binary','metric':'auc','boosting_type':'gbdt','learning_rate':0.05,
        'num_leaves':31,'min_child_samples':50,'n_estimators':int(rounds),
        'class_weight':None,'reg_alpha':0.0,'reg_lambda':0.0,'max_depth':-1,
        'subsample':1.0,'subsample_freq':0,'colsample_bytree':1.0,
        'device_type':'cpu','n_jobs':2,'deterministic':True,'force_col_wise':True,
        'random_state':20261114,'verbosity':-1}


def metrics(y,p):
    return {'roc_auc':float(roc_auc_score(y,p)),'log_loss':float(log_loss(y,p,labels=[0,1])),
        'average_precision':float(average_precision_score(y,p)),'brier_score':float(brier_score_loss(y,p))}


def predict_bundle(bundle,x):
    frame=align_categories(x,bundle['vocabulary'],bundle['feature_order'])
    return bundle['model'].predict_proba(frame,num_iteration=bundle['prediction_rounds'])[:,1]


def memory_mib():
    if os.name!='nt':return {}
    class C(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ['peak','working','a','b','c','d','e','f']]
    c=C();c.cb=ctypes.sizeof(c);kernel=ctypes.windll.kernel32;kernel.GetCurrentProcess.restype=ctypes.c_void_p
    success=ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(kernel.GetCurrentProcess()),ctypes.byref(c),c.cb)
    return {'working_set_MiB':c.working/1024**2,'peak_working_set_MiB':c.peak/1024**2} if success else {}


def preflight():
    rejected=[]
    def no(name,fn):
        try:fn()
        except ProtocolViolation:rejected.append({'case':name,'rejected':True});return
        raise AssertionError(name)
    tiny=pd.DataFrame({'app__cat':pd.Series(['A','B',pd.NA],dtype='string'),'app__numeric':[1.0,np.nan,3.0]})
    vocabulary=fit_categories(tiny,['app__cat'],[0,1,2],[0,1,2])
    initial=state_digest(vocabulary)
    held=tiny.copy();held['app__cat']=['UNSEEN','A',pd.NA]
    transformed=align_categories(held,vocabulary,list(tiny))
    assert transformed['app__cat'].cat.codes.tolist()==[-1,0,-1]
    assert pd.isna(transformed['app__numeric'].iloc[1]) and state_digest(vocabulary)==initial
    assert choose_rounds([501,201,401])==401
    no('validation_rows_in_vocabulary_fit',lambda:fit_categories(tiny,['app__cat'],[0,1,2],[0,1]))
    no('labels_in_vocabulary_fit',lambda:fit_categories(tiny,['app__cat'],[0,1,2],[0,1,2],y=[0,1,0]))
    no('TARGET_feature',lambda:check_predictor_schema(['app__TARGET']))
    no('coverage_feature',lambda:check_predictor_schema(['eval_domain']))
    no('ID_feature',lambda:check_predictor_schema(['app__SK_ID_CURR']))
    no('outer_labels_for_early_stop',lambda:authorize_labels([3],'early_stopping',[0,1],[2],[3]))
    no('outer_labels_in_estimator_fit',lambda:authorize_labels([3],'estimator_fit',[0,1],[2],[3]))
    no('invalid_inner_rounds',lambda:choose_rounds([0,100,200]))
    no('over_cap_inner_rounds',lambda:choose_rounds([2001,100,200]))
    no('missing_inner_fold',lambda:choose_rounds([100,200]))
    return {'status':'passed','rejection_tests':rejected,'unknown_and_missing_categories_map_to_minus_one':True,
        'validation_transform_did_not_change_vocabulary':True,'native_numeric_missing_preserved':True,
        'median_rule_checked':True,'no_real_data_model_trained_in_preflight':True}
