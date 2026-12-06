"""Shared audit utilities and training-side-only access to frozen predictors."""
from pathlib import Path
from contextlib import contextmanager
import sys,json,hashlib,os,gc,time,ctypes
ROOT=Path(__file__).resolve().parents[2]
for rel in ['.runtime/logistic_cpu','.runtime/lightgbm_cpu','.runtime/model_compare_cpu','stage2']:
    sys.path.insert(0,str(ROOT/rel))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,log_loss,average_precision_score
from protocol_guards import ProtocolViolation,check_predictor_schema,check_training_scope,authorize_labels

FINAL=ROOT/'stage3/FinalFeatures_CoreAllRecent_v1'
BATCH=ROOT/'experiments/Model_comparison_v1'
LIGHTGBM=ROOT/'experiments/CoreAll_plus_Recent_lightgbm_cpu_v1'
RUNS={'catboost':ROOT/'experiments/CoreAllRecent_catboost_cpu_v1','xgboost':ROOT/'experiments/CoreAllRecent_xgboost_cpu_v1'}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def dump(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def row_digest(rows):return hashlib.sha256(np.asarray(rows,dtype='<i8').tobytes()).hexdigest()
def state_digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def metrics(y,p):return {'roc_auc':float(roc_auc_score(y,p)),'log_loss':float(log_loss(y,p,labels=[0,1])),'average_precision':float(average_precision_score(y,p))}


@contextmanager
def cwd(path):
    old=Path.cwd();os.chdir(path)
    try:yield
    finally:os.chdir(old)


@contextmanager
def quantization_cpu_budget():
    """Public CatBoost Pool.quantize lacks thread_count: cap this process to two CPUs during it."""
    if os.name!='nt':
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=2):yield
        return
    k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=ctypes.c_void_p
    process=k.GetCurrentProcess();old=ctypes.c_size_t();system=ctypes.c_size_t()
    if not k.GetProcessAffinityMask(ctypes.c_void_p(process),ctypes.byref(old),ctypes.byref(system)):raise RuntimeError('Cannot inspect own process CPU budget')
    bits=[1<<i for i in range(ctypes.sizeof(ctypes.c_size_t)*8) if old.value&(1<<i)]
    chosen=sum(bits[:2])
    if not k.SetProcessAffinityMask(ctypes.c_void_p(process),ctypes.c_size_t(chosen)):raise RuntimeError('Cannot enforce quantization CPU budget')
    try:yield
    finally:
        if not k.SetProcessAffinityMask(ctypes.c_void_p(process),ctypes.c_size_t(old.value)):raise RuntimeError('Cannot restore own process affinity')


def memory_mib():
    if os.name!='nt':return {}
    class Counters(ctypes.Structure):
        _fields_=[('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ['peak','working','a','b','c','d','e','f']]
    x=Counters();x.cb=ctypes.sizeof(x);k=ctypes.windll.kernel32;k.GetCurrentProcess.restype=ctypes.c_void_p
    ok=ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(k.GetCurrentProcess()),ctypes.byref(x),x.cb)
    return {'working_set_MiB':x.working/1024**2,'peak_working_set_MiB':x.peak/1024**2} if ok else {}


def verify_files(manifest,folder):
    for rel,e in manifest['artifacts'].items():
        if digest(Path(folder)/rel)!=e['sha256']:raise ProtocolViolation('Frozen artifact changed: '+str(rel))


def choose_rounds(values):
    if len(values)!=3 or any(not isinstance(v,(int,np.integer)) or not 1<=v<=2000 for v in values):raise ProtocolViolation('Need three best iterations in 1..2000')
    return int(sorted(values)[1])


class FeatureStore:
    """Memory-mapped exact original numeric dtypes; no fitted population state."""
    def __init__(self,verify=True):
        self.manifest=read(FINAL/'freeze_manifest.json');self.schema=read(FINAL/'feature_schema.json')
        if self.manifest['verification_status']!='passed':raise ProtocolViolation('Unverified final feature store')
        if verify:verify_files(self.manifest,FINAL)
        self.names=self.schema['feature_order'];self.cats=self.schema['categorical_columns'];self.types=self.schema['dtypes']
        check_predictor_schema(self.names)
        if len(self.names)!=1517 or len(self.cats)!=92:raise ProtocolViolation('Wrong frozen feature projection')
        self.layout=read(FINAL/'numeric_layout.json');self.groups={}
        self.position={}
        for dtype,entry in self.layout.items():
            self.groups[dtype]=np.load(FINAL/entry['file'],mmap_mode='r',allow_pickle=False)
            if list(self.groups[dtype].shape)!=entry['shape']:raise ProtocolViolation('Numeric storage shape mismatch')
            for index,col in enumerate(entry['columns']):self.position[col]=(dtype,index)
        self.raw_categories=pd.read_pickle(FINAL/'raw_categories.pkl')
        if list(self.raw_categories)!=self.cats or len(self.raw_categories)!=307511:raise ProtocolViolation('Raw categorical cache mismatch')
        self.keys=pd.read_csv(FINAL/'row_keys.csv')
        if len(self.keys)!=307511 or not self.keys.SK_ID_CURR.is_unique:raise ProtocolViolation('Root keys changed')

    def fit_vocabulary(self,rows,allowed_rows,y=None):
        if y is not None:raise ProtocolViolation('Category mapping must receive X only')
        check_training_scope(rows,allowed_rows)
        return {col:sorted(self.raw_categories[col].iloc[rows].dropna().unique().tolist()) for col in self.cats}

    def frame(self,rows,vocabulary,kind):
        if kind not in ['catboost','xgboost','lightgbm']:raise ProtocolViolation('Unknown category representation')
        if list(vocabulary)!=self.cats:raise ProtocolViolation('Vocabulary columns changed')
        rows=np.asarray(rows,dtype=np.int64)
        if len(np.unique(rows))!=len(rows) or (rows<0).any() or (rows>=307511).any():raise ProtocolViolation('Invalid prediction rows')
        if not self.groups:
            self.groups={dtype:np.load(FINAL/entry['file'],mmap_mode='r',allow_pickle=False) for dtype,entry in self.layout.items()}
        data={}
        for col in self.names:
            if col in self.position:
                dtype,index=self.position[col]
                data[col]=self.groups[dtype][:,index][rows]
            else:
                raw=self.raw_categories[col].iloc[rows]
                mapped=pd.Categorical(raw,categories=vocabulary[col],ordered=False)
                if kind=='catboost':
                    codes=mapped.codes
                    tokens=np.empty(len(codes),dtype=object);tokens[codes<0]='__MISSING_OR_UNSEEN__'
                    valid=codes>=0
                    if valid.any():
                        levels=np.asarray(['v_'+str(i) for i in range(len(vocabulary[col]))],dtype=object)
                        tokens[valid]=levels[codes[valid]]
                    data[col]=tokens
                else:data[col]=mapped
        result=pd.DataFrame(data,columns=self.names,copy=False)
        if list(result)!=self.names:raise ProtocolViolation('Prediction columns/order changed')
        for col in self.position:
            if str(result[col].dtype)!=self.types[col]:raise ProtocolViolation('Numeric dtype changed: '+col)
        return result

    def unknown_counts(self,rows,vocabulary):
        return {col:int((self.raw_categories[col].iloc[rows].notna()&~self.raw_categories[col].iloc[rows].isin(vocabulary[col])).sum()) for col in self.cats}

    def release_numeric_pages(self):
        # frame() uses integer-array row indexing, which makes independent copies.
        # Releasing read-only mmap handles changes neither those arrays nor values.
        for array in self.groups.values():array._mmap.close()
        self.groups.clear();gc.collect()


def labels(store):
    path=ROOT/'data/raw/application_train.csv'
    a=pd.read_csv(path,usecols=['SK_ID_CURR','TARGET']);np.testing.assert_array_equal(a.SK_ID_CURR,store.keys.SK_ID_CURR)
    return a.TARGET.to_numpy(dtype=np.int8)


def validate_batch():
    plan=read(BATCH/'batch_pre_registration.json')
    for path,h in plan['frozen_inputs_sha256'].items():
        if digest(path)!=h:raise ProtocolViolation('Batch input changed: '+path)
    for path,h in plan['code_sha256'].items():
        if digest(path)!=h:raise ProtocolViolation('Batch code changed: '+path)
    for kind,entry in plan['new_runs'].items():
        if digest(RUNS[kind]/'run_spec.json')!=entry['run_spec_sha256']:raise ProtocolViolation('Run configuration changed')
    return plan
