"""Freeze the user-selected 1,517 columns and exact mmap values without selection."""
from pathlib import Path
import sys,json,gc,itertools
from datetime import datetime
from zoneinfo import ZoneInfo
from support import ROOT,FINAL,BATCH,digest,dump,read,verify_files
import numpy as np
import pandas as pd


def h2_close():
    h2=ROOT/'experiments/H2_core_v1';source=pd.read_csv(h2/'H2_paired_fold_differences.csv')
    indices=np.asarray(list(itertools.product(range(5),repeat=5)),dtype=int);intervals=[]
    for contrast,frame in source.groupby('contrast',sort=False):
        frame=frame.sort_values('outer_fold');assert frame.outer_fold.tolist()==[1,2,3,4,5]
        d=frame.paired_auc_difference.to_numpy();means=d[indices].mean(axis=1)
        q=np.quantile(means,[.025,.975])
        intervals.append({'contrast':contrast,'mean_paired_delta_auc':float(d.mean()),'paired_fold_sd':float(d.std(ddof=1)),
            'positive_folds':int((d>0).sum()),'fold_min':float(d.min()),'fold_max':float(d.max()),
            'descriptive_bootstrap_mean_low_2_5':float(q[0]),'descriptive_bootstrap_mean_high_97_5':float(q[1]),
            'retrospective_gate_passed':bool(d.mean()>=.001 and (d>0).sum()>=4)})
    gate={'recorded_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'registration_timing':'retrospective; after H2 scores were already observed',
        'not_a_preregistered_H2_significance_test':True,'H2_practical_gain_gate':{'minimum_mean_paired_auc_gain':.001,'minimum_positive_outer_folds':4,'comparison':'CoreAll+Recent minus CoreAll'},
        'interval_method':'All 5^5=3125 ordered resamples of five paired fold differences; percentile 2.5/97.5 of resampled means, linear quantiles.',
        'interval_interpretation':'Descriptive fold-sensitivity interval only; overlapping training sets and prior adaptive choices invalidate a population-level confidence interpretation.',
        'trend_separately_tested':False,'feature_capacity_separately_controlled':False,'capacity_note':'470 versus 1168 versus 1517 columns and independently chosen rounds; no matched-capacity control.',
        'user_selected_final_columns':'CoreAll_plus_Recent','feature_selection_performed':False,'paired_descriptions':intervals,
        'legacy_metadata_correction':'Old H2_H3_V3_executed=false fields were inherited template metadata. H2 was executed; the old frozen records are preserved, with this closure recording H2_executed=true and H3/V3_executed=false.',
        'H2_executed':True,'H3_V3_executed':False}
    dump(BATCH/'H2_closure.json',gate);pd.DataFrame(intervals).to_csv(BATCH/'H2_descriptive_intervals.csv',index=False,encoding='utf-8-sig')
    lines=['# H2 收尾与最终列冻结','',
        '用户在模型比较之前选择 CoreAll+Recent 全部1517列，本轮省略特征选择。保留92个原字符串类别列，所有307511个申请保留。','',
        'H2数值门槛在本次看到既有H2结果之后补录：平均配对ΔAUC≥0.001且至少4/5折为正。它是回顾性解释规则，不是H2事前登记的显著性检验。','',
        '描述性区间穷举五折差值的3125次有放回重抽样均值，取2.5%和97.5%分位数。由于外层训练集重叠、来源与规格已经历前序比较，该区间仅描述折敏感性，不能称为总体95%置信区间。','',
        '| H2比较 | 平均ΔAUC | 正向折数 | 五折范围 | 描述性均值重抽样区间 |','|---|---:|---:|---|---|']
    for r in intervals:lines.append(f"| {r['contrast']} | {r['mean_paired_delta_auc']:+.6f} | {r['positive_folds']}/5 | [{r['fold_min']:+.6f}, {r['fold_max']:+.6f}] | [{r['descriptive_bootstrap_mean_low_2_5']:+.6f}, {r['descriptive_bootstrap_mean_high_97_5']:+.6f}] |")
    lines+=['','未单独检验趋势斜率、状态转移或其他趋势特征；不能把窗口结果表述为趋势假设已获验证。未控制特征容量影响：列数470/1168/1517不同、树数也由各自内层选择，增益不能完全归因于近期性。','',
        '最终列由用户明确选择，不依据本轮CatBoost/XGBoost或集成成绩再改列、改窗口、删标记或筛选来源。','']
    (BATCH/'H2_closure.md').write_text('\n'.join(lines),encoding='utf-8')


def main():
    if FINAL.exists():raise RuntimeError('Final feature folder already exists; inspect first')
    FINAL.mkdir();(FINAL/'values').mkdir();BATCH.mkdir(exist_ok=True)
    source=ROOT/'stage3/FeatureCore_v1';old=read(source/'freeze_manifest.json');verify_files(old,source)
    assert old['verification_status']==read(source/'verification.json')['status']=='passed'
    for path,h in old['shared_code'].items():assert digest(path)==h,path
    spec=read(source/'specifications/CoreAll_plus_Recent.json');entries=read(source/'feature_registry.json')['features']
    assert [e['feature'] for e in entries]==spec['feature_order'] and spec['feature_count']==1517
    names=spec['feature_order'];types=spec['dtypes'];cats=spec['categorical_columns'];assert len(cats)==92
    layout={};arrays={};position={};raw_cats={};n=307511
    for dtype in sorted(set(types.values())-{'string'}):
        cols=[k for k in names if types[k]==dtype];rel='values/'+dtype+'.npy'
        array=np.lib.format.open_memmap(FINAL/rel,mode='w+',dtype=dtype,shape=(n,len(cols)),fortran_order=True)
        arrays[dtype]=array;layout[dtype]={'file':rel,'columns':cols,'shape':[n,len(cols)],'dtype':dtype,'order':'F'}
        for j,col in enumerate(cols):position[col]=(dtype,j)
    checked=[]
    for block in spec['included_blocks']:
        file=source/'blocks'/f'{block}.pkl';assert digest(file)==old['artifacts']['blocks/'+block+'.pkl']['sha256']
        frame=pd.read_pickle(file);expected=[e['feature'] for e in entries if e['block']==block]
        assert list(frame)==expected and len(frame)==n
        for col in frame:
            if types[col]=='string':raw_cats[col]=frame[col].copy(deep=True)
            else:
                dtype,j=position[col];values=frame[col].to_numpy(copy=False);assert str(values.dtype)==dtype
                if np.issubdtype(values.dtype,np.floating):assert not np.isinf(values).any()
                arrays[dtype][:,j]=values
                np.testing.assert_array_equal(arrays[dtype][:,j],values,strict=True)
        for arr in arrays.values():arr.flush()
        checked.append({'block':block,'rows':n,'features':len(frame.columns),'exact_original_numeric_values_and_dtypes_verified':True,'source_sha256':digest(file)})
        print(json.dumps({'block_exactly_copied':block,'features':len(frame.columns)}),flush=True)
        del frame;gc.collect()
    category_frame=pd.DataFrame({c:raw_cats[c] for c in cats},copy=False)
    assert list(category_frame)==cats and len(category_frame)==n;category_frame.to_pickle(FINAL/'raw_categories.pkl')
    del category_frame,raw_cats,arrays;gc.collect()
    schema={'version':'FinalFeatures_CoreAllRecent_v1','rows':n,'feature_order':names,'dtypes':types,'categorical_columns':cats,
        'source_projection':'FeatureCore_v1::CoreAll_plus_Recent','feature_selection_performed':False,'user_selected_before_model_comparison':True}
    dump(FINAL/'feature_schema.json',schema);dump(FINAL/'numeric_layout.json',layout)
    dump(FINAL/'feature_lineage.json',{'features':entries,'new_business_features_created':False,'original_projection_sha256':digest(source/'specifications/CoreAll_plus_Recent.json')})
    pd.DataFrame([{'position':i,'feature':name,'dtype':types[name],'categorical':name in cats,'block':entries[i]['block'],
        'history_source_dependencies':json.dumps(entries[i]['history_source_dependencies'],ensure_ascii=False),'window_days':entries[i].get('window_days')} for i,name in enumerate(names)]).to_csv(FINAL/'feature_catalog.csv',index=False,encoding='utf-8-sig')
    (FINAL/'feature_names.txt').write_text('\n'.join(names)+'\n',encoding='utf-8')
    (FINAL/'source_projection.json').write_bytes((source/'specifications/CoreAll_plus_Recent.json').read_bytes())
    (FINAL/'row_keys.csv').write_bytes((source/'row_keys.csv').read_bytes())
    verification={'status':'passed','rows':n,'columns':1517,'categorical_columns':92,'source_blocks':checked,'numeric_cache_exact_original_values_and_dtypes':True,
        'no_feature_selection':True,'no_TARGET_ID_or_coverage_fields':True,'all_applications_retained':True,'H2_trend_and_capacity_not_separately_tested':True,'new_models_trained':False}
    dump(FINAL/'verification.json',verification)
    files=[p for p in FINAL.rglob('*') if p.is_file()]
    dump(FINAL/'freeze_manifest.json',{'version':schema['version'],'frozen_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'parent_inputs_sha256':{str(source/'freeze_manifest.json'):digest(source/'freeze_manifest.json'),str(source/'specifications/CoreAll_plus_Recent.json'):digest(source/'specifications/CoreAll_plus_Recent.json')},
        'original_block_sha256':{str(source/'blocks'/f'{b}.pkl'):digest(source/'blocks'/f'{b}.pkl') for b in spec['included_blocks']},
        'artifacts':{str(p.relative_to(FINAL)).replace('\\','/'):{'sha256':digest(p),'bytes':p.stat().st_size} for p in files},
        'verification_status':'passed','feature_selection_performed':False})
    h2_close()
    print(json.dumps({'status':'final_features_frozen','columns':1517,'categorical_columns':92,'freeze_sha256':digest(FINAL/'freeze_manifest.json')},ensure_ascii=False),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
