"""Frozen Core feature union and overlapping point-in-time windows."""
from pathlib import Path
import sys,json,hashlib,gc
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'stage2'))
import numpy as np
import pandas as pd
from protocol_guards import ProtocolViolation,check_predictor_schema,check_ablation_dependencies

SOURCES=['bureau','previous_application','installments_payments']
BASE_BLOCKS=['B0']+SOURCES
WINDOWS={'bureau':[180,365,730],'previous_application':[180,365,730],'installments_payments':[90,180,365]}
DATE_COLUMN={'bureau':'DAYS_CREDIT','previous_application':'DAYS_DECISION','installments_payments':'DAYS_INSTALMENT'}
PREFIX={'B0':'app__','bureau':'bureau__','previous_application':'prev__','installments_payments':'inst__'}
WINDOW_PREFIX={'bureau':'bureau__R','previous_application':'prev__R','installments_payments':'inst__R'}
WIDTH={'B0':121,'bureau':103,'previous_application':184,'installments_payments':62}
VARIANTS=['CoreAll','CoreRecent','CoreAll_plus_Recent']


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def dump(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def block_name(source,window=None):
    return source+'_all' if window is None else f'{source}_R{window}D'


def columns_for_block(block):
    if block=='B0':return [x['feature'] for x in read(ROOT/'stage3/B0_v1/feature_lineage.json')['features']]
    folder,source,window=block_info(block)
    if source=='bureau':schema=read(folder/'feature_schema.json');names=schema['block_order']
    else:schema=read(folder/'feature_schema.json');names=schema['source_feature_order']
    if window is None:return names
    p=WINDOW_PREFIX[source]+str(window)+'D__'
    original=PREFIX[source]
    return [p+x[len(original):] for x in names]


def block_info(block):
    if block=='B0':return ROOT/'stage3/B0_v1','B0',None
    source=block.removesuffix('_all')
    if source in SOURCES:return ROOT/f'stage3/B0_plus_{source}_v1',source,None
    for candidate in SOURCES:
        prefix=candidate+'_R'
        if block.startswith(prefix) and block.endswith('D'):
            win=int(block[len(prefix):-1]);
            if win in WINDOWS[candidate]:return ROOT/f'stage3/B0_plus_{candidate}_v1',candidate,win
    raise ProtocolViolation('Unregistered Core block: '+block)


def spec_blocks(name):
    if name not in VARIANTS:raise ProtocolViolation('Unknown Core specification')
    if name=='CoreAll':return ['B0']+[block_name(s) for s in SOURCES]
    recent=['B0']+[block_name(s,w) for s in SOURCES for w in WINDOWS[s]]
    if name=='CoreRecent':return recent
    return ['B0']+[block_name(s) for s in SOURCES]+recent[1:]


def verify_parent(block):
    folder,source,window=block_info(block)
    manifest=read(folder/'freeze_manifest.json')
    for rel,entry in manifest['artifacts'].items():
        if digest(folder/rel)!=entry['sha256']:raise ProtocolViolation('Parent artifact changed: '+str(folder/rel))
    for path,h in manifest.get('sources',manifest.get('source',{})).items():
        if digest(path)!=h:raise ProtocolViolation('Parent raw/source fingerprint changed: '+path)
    for path,h in manifest.get('shared_code',{}).items():
        if digest(path)!=h:raise ProtocolViolation('Parent feature code fingerprint changed: '+path)
    if source=='B0':
        lineage=read(folder/'feature_lineage.json')['features'];schema=read(folder/'feature_schema.json');data='B0_features.csv.gz';keys='B0_row_keys.csv';names=schema['feature_order'];types=schema['output_dtypes']
    elif source=='bureau':
        lineage=read(folder/'feature_lineage.json')['bureau_features'];schema=read(folder/'feature_schema.json');data='bureau_features.csv.gz';keys='row_keys.csv';names=schema['block_order'];types=schema['block_dtypes']
    else:
        lineage=read(folder/'feature_lineage.json')['source_features'];schema=read(folder/'feature_schema.json');data='source_features.csv.gz';keys='row_keys.csv';names=schema['source_feature_order'];types=schema['source_dtypes']
    if len(names)!=WIDTH[source] or [x['feature'] for x in lineage]!=names:raise ProtocolViolation('Parent feature lineage/schema mismatch')
    verify={'folder':str(folder),'freeze_manifest_sha256':digest(folder/'freeze_manifest.json'),
        'verification_sha256':digest(folder/'verification.json'),'data_file':data,'data_sha256':digest(folder/data),
        'keys_file':keys,'keys_sha256':digest(folder/keys),'source':source,'features':len(names),
        'parent_verification_status':read(folder/'verification.json')['status']}
    if verify['parent_verification_status']!='passed':raise ProtocolViolation('Parent source not verified')
    return verify,names,types,lineage


def check_keys(actual,reference):
    required=['row_index','SK_ID_CURR']
    if list(actual)!=required or len(actual)!=307511:raise ProtocolViolation('Application key sidecar schema/shape mismatch')
    if not actual.row_index.is_unique or not actual.SK_ID_CURR.is_unique:raise ProtocolViolation('Duplicate application key')
    if not np.array_equal(actual.to_numpy(),reference[required].to_numpy()):raise ProtocolViolation('Application row/key alignment changed')


def load_parent(block,expected_keys):
    folder,source,window=block_info(block)
    verify,names,types,lineage=verify_parent(block)
    keyfile='B0_row_keys.csv' if source=='B0' else 'row_keys.csv'
    keys=pd.read_csv(folder/keyfile)
    if not np.array_equal(keys[['row_index','SK_ID_CURR']].to_numpy(),expected_keys[['row_index','SK_ID_CURR']].to_numpy()):
        raise ProtocolViolation('Frozen parent application key/order mismatch: '+block)
    dtype={k:pd.StringDtype(storage='python') if v=='string' else v for k,v in types.items()}
    df=pd.read_csv(folder/verify['data_file'],dtype=dtype,keep_default_na=False,na_values=[''],float_precision='round_trip')
    if list(df)!=names or len(df)!=307511:raise ProtocolViolation('Frozen parent block shape changed: '+block)
    return df,verify,lineage


def recent_window_mask(source,frame,days):
    if source not in SOURCES or days not in WINDOWS[source]:raise ProtocolViolation('Unregistered source/window')
    col=DATE_COLUMN[source]
    if col not in frame:raise ProtocolViolation('Window date column missing')
    time=frame[col].to_numpy(dtype=float);finite=np.isfinite(time)
    return finite&(time>=-float(days))&(time<=0)&(time!=365243)


def build_spec(entries,name):
    blocks=spec_blocks(name);selected=[e for e in entries if e['block'] in blocks]
    validate_registry(entries)
    feature_order=[e['feature'] for e in selected]
    if len(feature_order)!=len(set(feature_order)):raise ProtocolViolation('Feature collision across Core blocks')
    for e in selected:
        if e['block']=='B0':check_ablation_dependencies(e['history_source_dependencies'],[])
        else:
            _,block_source,_=block_info(e['block'])
            source=e['history_source_dependencies']
            if len(source)!=1 or source[0] not in SOURCES:raise ProtocolViolation('Core feature has absent/cross-source dependency')
            if source[0]!=block_source:raise ProtocolViolation('Feature block namespace does not match its business-source dependency')
            check_ablation_dependencies(source,SOURCES)
    check_predictor_schema(feature_order)
    return {'name':name,'included_blocks':blocks,'active_history_sources':SOURCES,'rows':307511,
        'feature_order':feature_order,'dtypes':{e['feature']:e['output_dtype'] for e in selected},
        'categorical_columns':[e['feature'] for e in selected if e['output_dtype']=='string'],
        'feature_count':len(feature_order),'removed_or_replaced_full_history_sources':SOURCES if name=='CoreRecent' else [],
        'window_definitions':{s:{'days':WINDOWS[s],'reference_column':DATE_COLUMN[s],'predicate':f'-window_days <= {DATE_COLUMN[s]} <= 0 and finite and !=365243'} for s in SOURCES},
        'windows_overlap':True,'window_endpoints_inclusive':True,
        'CoreAll':'B0 + three existing all-history feature blocks',
        'CoreRecent':'B0 + nine source-window blocks; replaces each all-history source block',
        'CoreAll_plus_Recent':'CoreAll plus the same nine source-window blocks',
        'TARGET_ID_and_evaluation_labels_in_predictors':False,'no_cross_source_business_features':True}


def validate_registry(entries):
    names=[e['feature'] for e in entries]
    if len(names)!=len(set(names)):raise ProtocolViolation('Duplicate Core feature name')
    check_predictor_schema(names)
    for e in entries:
        if e['block']=='B0':
            if e['history_source_dependencies']!=[]:raise ProtocolViolation('B0 block has a history dependency')
        else:
            _,source,_=block_info(e['block'])
            deps=e['history_source_dependencies']
            if deps!=[source]:raise ProtocolViolation('Cross-source or mismatched block business dependency')
        if e.get('uses_TARGET',False) or e.get('uses_evaluation_coverage',False) or e.get('uses_coverage_labels',False):
            raise ProtocolViolation('Forbidden label/evaluation lineage')
        if e.get('learned_state') is not None:raise ProtocolViolation('Unexpected fitted state in row-local features')


def check_spec(entries,spec):
    validate_registry(entries)
    if spec!=build_spec(entries,spec['name']):raise ProtocolViolation('Core specification or source projection changed')


def load_variant(folder,name):
    folder=Path(folder);manifest=read(folder/'freeze_manifest.json')
    if manifest['verification_status']!='passed':raise ProtocolViolation('Core feature table is not verified')
    registry=read(folder/'feature_registry.json');entries=registry['features'];spec=read(folder/'specifications'/f'{name}.json');check_spec(entries,spec)
    blocks=[]
    for block in spec['included_blocks']:
        rel='blocks/'+block+'.pkl'
        if digest(folder/rel)!=manifest['artifacts'][rel]['sha256']:raise ProtocolViolation('Frozen Core block changed: '+block)
        frame=pd.read_pickle(folder/rel);expected=[e['feature'] for e in entries if e['block']==block]
        if list(frame)!=expected or len(frame)!=307511:raise ProtocolViolation('Core block cache shape/order mismatch: '+block)
        blocks.append(frame)
    x=pd.concat(blocks,axis=1);del blocks;gc.collect()
    if list(x)!=spec['feature_order']:raise ProtocolViolation('Core feature projection/order mismatch')
    check_predictor_schema(list(x));return x
