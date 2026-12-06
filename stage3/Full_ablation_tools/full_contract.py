"""Immutable union/projection of frozen blocks; no raw features or learned state."""
from pathlib import Path
import sys,json,hashlib,gc
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'stage2'))
import numpy as np
import pandas as pd
from protocol_guards import ProtocolViolation,check_predictor_schema,check_ablation_dependencies

SOURCES=['bureau','bureau_balance','previous_application','POS_CASH_balance','credit_card_balance','installments_payments']
BLOCKS=['B0']+SOURCES
PREFIX={'B0':'app__','bureau':'bureau__','bureau_balance':'bb__','previous_application':'prev__','POS_CASH_balance':'pos__','credit_card_balance':'cc__','installments_payments':'inst__'}
WIDTH={'B0':121,'bureau':103,'bureau_balance':30,'previous_application':184,'POS_CASH_balance':39,'credit_card_balance':129,'installments_payments':62}
VARIANTS=['Full']+['Full_minus_'+s for s in SOURCES]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def dump(path,data):Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def parent_info(block):
    folder=ROOT/'stage3'/('B0_v1' if block=='B0' else 'B0_plus_'+block+'_v1')
    schema=read(folder/'feature_schema.json');lineage=read(folder/'feature_lineage.json')
    if block=='B0':names=schema['feature_order'];types=schema['output_dtypes'];entries=lineage['features'];data='B0_features.csv.gz';keys='B0_row_keys.csv'
    elif block=='bureau':names=schema['block_order'];types=schema['block_dtypes'];entries=lineage['bureau_features'];data='bureau_features.csv.gz';keys='row_keys.csv'
    else:names=schema['source_feature_order'];types=schema['source_dtypes'];entries=lineage['source_features'];data='source_features.csv.gz';keys='row_keys.csv'
    return {'block':block,'folder':folder,'names':names,'types':types,'entries':entries,'data':data,'keys':keys}


def verify_parent(info):
    folder=info['folder'];manifest=read(folder/'freeze_manifest.json')
    for name,e in manifest['artifacts'].items():
        if digest(folder/name)!=e['sha256']:raise ProtocolViolation('Parent artifact changed: '+str(folder/name))
    for path,h in manifest.get('shared_code',{}).items():
        if digest(path)!=h:raise ProtocolViolation('Parent code changed: '+path)
    for path,h in manifest.get('sources',manifest.get('source',{})).items():
        if digest(path)!=h:raise ProtocolViolation('Parent source changed: '+path)
    verification=read(folder/'verification.json')
    if verification['status']!='passed':raise ProtocolViolation('Parent verification failed')
    return {'folder':str(folder),'freeze_sha256':digest(folder/'freeze_manifest.json'),
        'verification_sha256':digest(folder/'verification.json'),'data_file':info['data'],
        'data_sha256':digest(folder/info['data']),'key_file':info['keys'],'key_sha256':digest(folder/info['keys']),
        'features':len(info['names']),'categorical_columns':[k for k,t in info['types'].items() if t=='string']}


def read_original(info):
    types={k:pd.StringDtype(storage='python') if t=='string' else t for k,t in info['types'].items()}
    x=pd.read_csv(info['folder']/info['data'],dtype=types,keep_default_na=False,na_values=[''],float_precision='round_trip')
    if list(x)!=info['names'] or len(x)!=307511:raise ProtocolViolation('Original block shape/order changed')
    return x


def check_keys(actual,reference):
    if list(actual)!=['row_index','SK_ID_CURR'] or len(actual)!=307511:raise ProtocolViolation('Unexpected application keys')
    if not actual.SK_ID_CURR.is_unique or not actual.row_index.is_unique:raise ProtocolViolation('Duplicate application key')
    if not np.array_equal(actual.to_numpy(),reference.to_numpy()):raise ProtocolViolation('Application alignment/order mismatch')


def check_registry(entries):
    names=[e['feature'] for e in entries]
    if len(names)!=len(set(names)):raise ProtocolViolation('Duplicate feature name')
    check_predictor_schema(names)
    for e in entries:
        block=e['block'];deps=e['history_source_dependencies']
        if block not in BLOCKS or not e['feature'].startswith(PREFIX[block]):raise ProtocolViolation('Invalid source namespace')
        if deps!=([] if block=='B0' else [block]):raise ProtocolViolation('Cross-source or absent business dependency')
        if e.get('uses_TARGET',False) or e.get('uses_evaluation_coverage',False) or e.get('uses_coverage_labels',False):raise ProtocolViolation('Forbidden label dependency')
        if e.get('learned_state') is not None:raise ProtocolViolation('Feature union must not fit state')


def specification(entries,name):
    if name not in VARIANTS:raise ProtocolViolation('Unknown ablation specification')
    check_registry(entries)
    removed=None if name=='Full' else name.removeprefix('Full_minus_')
    active=[s for s in SOURCES if s!=removed]
    kept=[e for e in entries if removed not in e['history_source_dependencies']] if removed else list(entries)
    dropped=[e['feature'] for e in entries if removed and removed in e['history_source_dependencies']]
    for e in kept:check_ablation_dependencies(e['history_source_dependencies'],active,e.get('join_dependencies',[]))
    return {'name':name,'removed_source':removed,'active_history_sources':active,
        'feature_order':[e['feature'] for e in kept],'dtypes':{e['feature']:e['output_dtype'] for e in kept},
        'categorical_columns':[e['feature'] for e in kept if e['output_dtype']=='string'],
        'removed_features':dropped,'removed_feature_count':len(dropped),
        'included_blocks':['B0']+active,'rows':307511,
        'source_presence_marker_policy':'every field in the removed source block is removed, including HAS_RECORD/HAS_MONTH0_RECORD/currency-definition flags',
        'join_only_policy':'bureau ID-only bridge is provenance, not bureau business dependency; bureau_balance survives minus bureau'}


def check_projection(entries,spec):
    expected=specification(entries,spec['name'])
    if spec!=expected:raise ProtocolViolation('Ablation projection/order/descendant mismatch')
    if not all(e['feature'] in spec['feature_order'] for e in entries if e['block']=='B0'):raise ProtocolViolation('B0 lost')
    return expected


def load_variant(folder,name):
    folder=Path(folder);manifest=read(folder/'freeze_manifest.json')
    if manifest['verification_status']!='passed':raise ProtocolViolation('FeatureFull not verified')
    spec_path='specifications/'+name+'.json'
    for rel in ['feature_registry.json',spec_path,'row_keys.csv']:
        if digest(folder/rel)!=manifest['artifacts'][rel]['sha256']:raise ProtocolViolation('Frozen union/spec changed')
    entries=read(folder/'feature_registry.json')['features'];spec=read(folder/spec_path);check_projection(entries,spec)
    parts=[]
    for block in spec['included_blocks']:
        rel='blocks/'+block+'.pkl'
        if digest(folder/rel)!=manifest['artifacts'][rel]['sha256']:raise ProtocolViolation('Frozen block cache changed')
        frame=pd.read_pickle(folder/rel)
        want=[e['feature'] for e in entries if e['block']==block]
        if list(frame)!=want or len(frame)!=307511:raise ProtocolViolation('Cached block layout mismatch')
        parts.append(frame)
    x=pd.concat(parts,axis=1);del parts;gc.collect()
    if list(x)!=spec['feature_order']:raise ProtocolViolation('Unexpected feature projection')
    check_predictor_schema(list(x));return x
