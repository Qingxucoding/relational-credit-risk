"""Only one blend: equal three-model probabilities, evaluated against the global best single."""
from pathlib import Path
import sys,time,json,itertools,re,gc
from support import *


def ensemble_gate(mean_gain,positive_folds,rule):
    return bool(mean_gain>=rule['minimum_mean_auc_gain'] and positive_folds>=rule['minimum_strictly_positive_paired_outer_folds'])


def main():
    plan=validate_batch();config=read(BATCH/'frozen_model_configuration.json');store=FeatureStore();y=labels(store);store.release_numeric_pages()
    reference=read(BATCH/'lightgbm_reuse_verification.json');assert reference['status']=='passed'
    for path,h in reference['references_sha256'].items():assert digest(path)==h,path
    folders={'lightgbm':LIGHTGBM,**RUNS};probabilities={};fit_tables={};results={};base_fold=[];summaries=[];round_rows=[];time_rows=[];provenance={}
    baseline_oof=None;outer_folds=np.load(ROOT/'stage2/nested_fold_indices.npz',allow_pickle=False)
    for kind,folder in folders.items():
        result=read(folder/'results.json');verified=read(folder/'verification.json');assert result['status']=='completed' and verified['status']=='passed' and verified['verified_real_data_fits' if kind!='lightgbm' else 'verified_real_data_fits']==20
        verify_files(read(folder/'output_manifest.json'),folder)
        frame=pd.read_csv(folder/'outer_oof_predictions.csv',float_precision='round_trip')
        assert len(frame)==307511 and frame.row_index.is_unique and frame.SK_ID_CURR.is_unique
        np.testing.assert_array_equal(frame.SK_ID_CURR,store.keys.SK_ID_CURR)
        if baseline_oof is None:baseline_oof=frame[['row_index','SK_ID_CURR','outer_fold']].copy()
        else:pd.testing.assert_frame_equal(frame[['row_index','SK_ID_CURR','outer_fold']],baseline_oof,check_exact=True)
        p=frame.probability_target1.to_numpy();assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all();probabilities[kind]=p
        fits=pd.read_csv(folder/'fit_metrics.csv');assert len(fits)==20 and fits.fit_id.is_unique;fit_tables[kind]=fits;results[kind]=result
        fold_scores=[]
        for outer in range(1,6):
            indices=outer_folds[f'outer_{outer}_validation_idx'];score=metrics(y[indices],p[indices]);fold_scores.append(score)
            row=fits.set_index('fit_id').loc[f'outer_{outer}'];inner=fits[fits.fit_id.isin([f'outer_{outer}_inner_{i}' for i in range(1,4)])]
            selected=result['selected_rounds'][str(outer)];assert selected['outer_refit_rounds']==choose_rounds(selected['inner_best_iterations'])
            for key,value in score.items():assert abs(value-float(row[key]))<2e-11,(kind,outer,key)
            pipeline=float(inner.elapsed_seconds.sum()+row.elapsed_seconds)
            base_fold.append({'predictor':kind,'outer_fold':outer,**score,'outer_refit_rounds':selected['outer_refit_rounds'],
                'inner_best_iterations':json.dumps(selected['inner_best_iterations']),'inner_fit_pipeline_seconds':float(inner.elapsed_seconds.sum()),
                'outer_fit_pipeline_seconds':float(row.elapsed_seconds),'nested_fit_pipeline_seconds':pipeline,
                'native_outer_fit_seconds':None if kind=='lightgbm' else float(row.native_fit_seconds),
                'device':'CPU','threads':2,'training_reused':kind=='lightgbm'})
            for i,best in enumerate(selected['inner_best_iterations'],1):round_rows.append({'learner':kind,'outer_fold':outer,'role':'inner','inner_fold':i,'best_or_refit_rounds':best})
            round_rows.append({'learner':kind,'outer_fold':outer,'role':'outer_refit','inner_fold':None,'best_or_refit_rounds':selected['outer_refit_rounds']})
        pooled=metrics(y,p)
        for key,value in pooled.items():assert abs(value-result['pooled_outer_oof'][key])<2e-11
        fold_table=pd.DataFrame(fold_scores)
        summaries.append({'predictor':kind,'mean_outer_auc':float(fold_table.roc_auc.mean()),'sample_sd_outer_auc':float(fold_table.roc_auc.std(ddof=1)),
            'mean_outer_log_loss':float(fold_table.log_loss.mean()),'mean_outer_AP':float(fold_table.average_precision.mean()),
            'pooled_OOF_auc':pooled['roc_auc'],'pooled_OOF_log_loss':pooled['log_loss'],'pooled_OOF_AP':pooled['average_precision'],
            'sum_nested_fit_pipeline_seconds':float(fits.elapsed_seconds.sum()),'sum_native_fit_seconds':None if kind=='lightgbm' else float(fits.native_fit_seconds.sum()),
            'new_committed_training_fits_this_round':0 if kind=='lightgbm' else 20,'device':'CPU','threads_per_fit':2,'reused_historical_timing':kind=='lightgbm'})
        for _,row in fits.iterrows():time_rows.append({'learner':kind,'fit_id':row.fit_id,'role':row.role,'device':'CPU','threads':2,
            'pipeline_seconds':float(row.elapsed_seconds),'native_fit_seconds':None if kind=='lightgbm' else float(row.native_fit_seconds),
            'preprocessing_seconds':None if kind=='lightgbm' else float(row.preprocessing_seconds),
            'native_quantization_seconds':None if kind=='lightgbm' else float(row.native_quantization_seconds),
            'prediction_seconds':None if kind=='lightgbm' else float(row.prediction_seconds),'reused_historical_timing':kind=='lightgbm'})
        provenance[kind]={'experiment':str(folder),'results_sha256':digest(folder/'results.json'),'OOF_sha256':digest(folder/'outer_oof_predictions.csv'),'verification_sha256':digest(folder/'verification.json')}
    priority=config['only_ensemble']['reference_tie_priority'];single_means={r['predictor']:r['mean_outer_auc'] for r in summaries}
    best=max(priority,key=lambda name:single_means[name])
    start=time.perf_counter();ensemble=np.mean(np.column_stack([probabilities[k] for k in priority]),axis=1,dtype=np.float64);blend_seconds=time.perf_counter()-start
    assert len(ensemble)==307511 and np.isfinite(ensemble).all()
    ensemble_fold=[];paired=[]
    for outer in range(1,6):
        indices=outer_folds[f'outer_{outer}_validation_idx'];score=metrics(y[indices],ensemble[indices]);best_score=metrics(y[indices],probabilities[best][indices])
        delta=score['roc_auc']-best_score['roc_auc'];paired.append({'outer_fold':outer,'best_global_single_model':best,
            'best_single_auc':best_score['roc_auc'],'equal_probability_ensemble_auc':score['roc_auc'],'paired_auc_gain':delta})
        ensemble_fold.append(score)
        base_fold.append({'predictor':'equal_probability_ensemble','outer_fold':outer,**score,'outer_refit_rounds':None,
            'inner_best_iterations':None,'inner_fit_pipeline_seconds':None,'outer_fit_pipeline_seconds':None,
            'nested_fit_pipeline_seconds':sum(r['nested_fit_pipeline_seconds'] for r in base_fold if r['outer_fold']==outer and r['predictor'] in priority),
            'native_outer_fit_seconds':None,'device':'CPU; probability arithmetic','threads':None,'training_reused':False,
            **{k+'_outer_rounds':results[k]['selected_rounds'][str(outer)]['outer_refit_rounds'] for k in priority}})
    ensemble_table=pd.DataFrame(ensemble_fold);pooled=metrics(y,ensemble);mean_auc=float(ensemble_table.roc_auc.mean())
    summaries.append({'predictor':'equal_probability_ensemble','mean_outer_auc':mean_auc,'sample_sd_outer_auc':float(ensemble_table.roc_auc.std(ddof=1)),
        'mean_outer_log_loss':float(ensemble_table.log_loss.mean()),'mean_outer_AP':float(ensemble_table.average_precision.mean()),
        'pooled_OOF_auc':pooled['roc_auc'],'pooled_OOF_log_loss':pooled['log_loss'],'pooled_OOF_AP':pooled['average_precision'],
        'sum_nested_fit_pipeline_seconds':sum(r['sum_nested_fit_pipeline_seconds'] for r in summaries),
        'sum_native_fit_seconds':None,'new_committed_training_fits_this_round':0,'device':'CPU; probability arithmetic','threads_per_fit':None,
        'reused_historical_timing':True,'incremental_OOF_probability_averaging_seconds':blend_seconds})
    d=np.array([r['paired_auc_gain'] for r in paired]);mean_gain=float(d.mean());positives=int((d>0).sum());rule=config['only_ensemble']
    assert abs(mean_gain-(mean_auc-single_means[best]))<1e-12
    recommend_ensemble=ensemble_gate(mean_gain,positives,rule)
    decision={'recommended_predictor':'equal_probability_ensemble' if recommend_ensemble else best,'best_single_model_by_mean_outer_AUC':best,
        'best_single_mean_outer_AUC':single_means[best],'equal_probability_ensemble_mean_outer_AUC':mean_auc,
        'mean_auc_gain_vs_best_global_single':mean_gain,'positive_paired_outer_folds':positives,'fold_auc_gains':d.tolist(),
        'mean_gain_threshold':rule['minimum_mean_auc_gain'],'required_positive_folds':rule['minimum_strictly_positive_paired_outer_folds'],
        'passes_mean_gain_condition':bool(mean_gain>=rule['minimum_mean_auc_gain']),'passes_fold_direction_condition':bool(positives>=rule['minimum_strictly_positive_paired_outer_folds']),
        'ensemble_recommended':recommend_ensemble,'comparison_uses_one_global_best_single_not_per_fold_oracle':True,
        'only_ensemble_tested':'(p_LightGBM + p_CatBoost + p_XGBoost) / 3','other_ensembles_or_weight_search_tested':0,
        'no_untouched_test_or_causal_claim':True,'frozen_configuration_sha256':digest(BATCH/'frozen_model_configuration.json')}
    dump(BATCH/'recommendation.json',decision)
    output=baseline_oof.copy();output['probability_target1']=ensemble;output.to_csv(BATCH/'ensemble_outer_oof_predictions.csv',index=False)
    np.savez_compressed(BATCH/'ensemble_outer_oof_predictions.npz',row_index=store.keys.row_index.to_numpy(),probability_target1=ensemble)
    saved=pd.read_csv(BATCH/'ensemble_outer_oof_predictions.csv',float_precision='round_trip');np.testing.assert_array_equal(saved.probability_target1,ensemble)
    pd.DataFrame(summaries).to_csv(BATCH/'model_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(base_fold).to_csv(BATCH/'outer_fold_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(round_rows).to_csv(BATCH/'all_iteration_counts.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(time_rows).to_csv(BATCH/'all_fit_timings_devices.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(paired).to_csv(BATCH/'ensemble_paired_gain_vs_best_single.csv',index=False,encoding='utf-8-sig')
    dump(BATCH/'OOF_provenance.json',provenance)
    recipe={'feature_freeze_sha256':digest(FINAL/'freeze_manifest.json'),'feature_count':1517,'weights':{k:1/3 for k in priority},'outer_fold_models':{}}
    for outer in range(1,6):
        models={}
        for kind in priority:
            folder=folders[kind];suffix={'lightgbm':'.joblib','catboost':'.cbm','xgboost':'.ubj'}[kind];path=folder/'models'/f'outer_{outer}{suffix}'
            models[kind]={'path':str(path),'sha256':digest(path),'rounds':results[kind]['selected_rounds'][str(outer)]['outer_refit_rounds']}
            if kind!='lightgbm':models[kind]['mapping']={'path':str(folder/'mappings'/f'outer_{outer}.json'),'sha256':digest(folder/'mappings'/f'outer_{outer}.json')}
        recipe['outer_fold_models'][str(outer)]=models
    dump(BATCH/'equal_probability_ensemble_specification.json',recipe)
    # Boundary tests verify the user's conjunction and strict-positive count.
    assert ensemble_gate(.0005,4,rule) and not ensemble_gate(.000499999,5,rule) and not ensemble_gate(.001,3,rule)
    dump(BATCH/'ensemble_rule_checks.json',{'status':'passed','threshold_boundary_inclusive':True,'strict_positive_fold_condition':True,
        'both_user_conditions_required':True,'no_rounding_before_recommendation':True,'best_single_selected_globally':True})
    recovery=read(BATCH/'memory_lifecycle_recovery.json') if (BATCH/'memory_lifecycle_recovery.json').exists() else None
    api_recovery=read(BATCH/'native_pool_api_recovery.json') if (BATCH/'native_pool_api_recovery.json').exists() else None
    dump(BATCH/'verification.json',{'status':'passed','features':1517,'categorical_columns':92,'applications_scored_per_predictor':307511,
        'new_committed_real_data_fits_verified':40,'reused_LightGBM_fits_verified':20,'lightgbm_five_outer_OOF_replayed':True,
        'frozen_configuration_and_all_inputs_unchanged':True,'OOF_keys_folds_and_target_direction_verified':True,
        'only_one_equal_probability_average_tested':True,'user_recommendation_rule_verified':True,'feature_selection_performed':False,
        'uncommitted_resource_recovery':recovery,'uncommitted_native_API_recovery':api_recovery,
        'H2_gate_is_retrospective':True,'trend_separately_tested':False,'capacity_control_experimented':False})
    lines=['# H2 收尾、模型比较与等权集成','',
        '最终特征固定为 CoreAll+Recent 全部1517列，92个类别列；本轮省略特征选择，保留全部307511个申请。LightGBM复用既有已验证模型，CatBoost与XGBoost在参数、预算和集成规则冻结后各完成20次新拟合。','',
        '## 模型结果','',
        '| 预测器 | 五折平均AUC | 折间样本SD | 五折平均LogLoss | 五折平均AP | 汇总OOF AUC | 汇总OOF LogLoss | 汇总OOF AP |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in summaries:lines.append(f"| {r['predictor']} | {r['mean_outer_auc']:.6f} | {r['sample_sd_outer_auc']:.6f} | {r['mean_outer_log_loss']:.6f} | {r['mean_outer_AP']:.6f} | {r['pooled_OOF_auc']:.6f} | {r['pooled_OOF_log_loss']:.6f} | {r['pooled_OOF_AP']:.6f} |")
    lines+=['','## 唯一集成与用户门槛','',
        f"全局最佳单模型为 **{best}**。只测试三模型概率的算术平均，权重各1/3；没有测试子集集成、排名平均、校准、堆叠或调权。",'',
        f"集成相对该单模型的平均配对ΔAUC为 **{mean_gain:+.6f}**，**{positives}/5**折为正。推荐集成需同时满足平均提升≥0.0005与至少4/5折为正；最终建议：**{decision['recommended_predictor']}**。比较使用未四舍五入数值。",'',
        '| 折 | 最佳单模型AUC | 等权集成AUC | 配对ΔAUC |','|---|---:|---:|---:|']
    for r in paired:lines.append(f"| {r['outer_fold']} | {r['best_single_auc']:.6f} | {r['equal_probability_ensemble_auc']:.6f} | {r['paired_auc_gain']:+.6f} |")
    lines+=['','## 逐折指标、轮数与耗时','',
        '| 预测器 | 外层折 | AUC | LogLoss | AP | 外层重训轮数 | 该折嵌套拟合流程秒数 | 设备 |','|---|---:|---:|---:|---:|---|---:|---|']
    for r in base_fold:
        trees=str(r['outer_refit_rounds']) if r['outer_refit_rounds'] is not None else ', '.join(k+':'+str(r[k+'_outer_rounds']) for k in priority)
        lines.append(f"| {r['predictor']} | {r['outer_fold']} | {r['roc_auc']:.6f} | {r['log_loss']:.6f} | {r['average_precision']:.6f} | {trees} | {r['nested_fit_pipeline_seconds']:.2f} | {r['device']} |")
    lines+=['','耗时为观测墙钟时间。LightGBM为历史记录，本轮训练次数为0；其旧记录未单独记录原生拟合秒数，因此该项留空。CatBoost/XGBoost另存映射、量化、原生拟合、预测与保存耗时。集成时间表中的基础模型成本为三者之和，概率平均的增量耗时另行记录，不能解释为集成免费。不同日期的机器负载与缓存状态未控制，不将这些时间称为严格速度基准。','',
        '## 固定验证与类别处理','',
        '三模型使用相同1517个原始预测列、相同V2外层5折和内层3折。新模型每个outer_train内用3折AUC早停，上限2000轮、patience100；取最佳迭代数中位数在完整outer_train重训。外层仅评分，不提供给模型早停。没有class/sample权重或超参数搜索。','',
        'CatBoost与XGBoost的固定深度均为6、学习率0.05，各原生参数详见冻结配置。不同算法的树结构、正则化、量化和类别处理不同，本比较是固定流程比较，未匹配模型容量。','',
        '类别词表仅由每个当前训练折X建立。CatBoost缺失/未见类别使用保留字符串，其原生有监督类别统计只使用训练标签，Counter计算设SkipTest；数值边界先在训练Pool生成，再用于验证Pool。XGBoost用训练词表生成pandas类别，未知类别为缺失；验证QuantileDMatrix显式引用训练矩阵的切分点。','',
        'LightGBM既有20套训练侧词表已重新核对，5个外层原生和joblib模型的OOF已复现。两种新模型全部40个原生模型、映射、早停历史、中位轮数与OOF均已重新加载复算。','',
        '## H2收尾与解释边界','',
        'H2门槛在既有结果出现后补录为回顾性解释规则：平均配对ΔAUC≥0.001且至少4/5折为正，并非事前登记的显著性检验。描述性区间穷举五折差值的3125个有放回重抽样均值，报告2.5%/97.5%分位数；外层训练集重叠，不能把它当作总体95%置信区间。','',
        '未单独检验趋势斜率、转移等趋势特征，未控制470/1168/1517列的容量影响；不能把全部H2提升唯一归因于近期性。本轮列由用户预先选定，不随新模型或集成成绩改变。','',
        '推荐依照用户规则使用同一批外层分数选择最佳单模型并评价集成，且特征来源已经历前序外层比较；因此它是当前实验下的推荐，不是最终被选择模型的无偏独立测试估计。随机申请级CV也不能证明未来时间或真实客户外推。未开展H3/V3或全量部署重训。','']
    if recovery:lines+=['内存恢复：首个CatBoost尝试在无已提交拟合时停止；释放只读数值映射页的实现经过精度和已有LightGBM预测等价性验证后重新登记。特征、参数与预算未变，原登记、代码、映射、边界和进程心跳均保留在pre_memory_recovery目录。新模型表中耗时为40个已提交拟合，不包含被中止尝试的未完整计时。','']
    if api_recovery:lines+=['原生API恢复：另一次未提交CatBoost尝试在独立量化类别池的外部预测阶段触发原生错误，未产生OOF；补充高基数OnlineCtr测试后，改为在原始训练/验证池上应用训练侧input_borders并使用原始类别池预测。固定轮数模型在验证特征和标签扰动后预测不变。参数、特征与预算未改，全部原记录保留在pre_native_pool_recovery；后续原生权重在外部预测前先保存。累计两次未提交的基础设施尝试不作为额外调参候选，也不计入40个已提交拟合的耗时表。','']
    lines+=['## 文件入口','',
        '- [最终1517列清单](../../stage3/FinalFeatures_CoreAllRecent_v1/feature_catalog.csv)',
        '- [最终逐列血缘](../../stage3/FinalFeatures_CoreAllRecent_v1/feature_lineage.json)',
        '- [最终特征哈希冻结](../../stage3/FinalFeatures_CoreAllRecent_v1/freeze_manifest.json)',
        '- [H2补录说明](H2_closure.md)','- [H2描述性区间](H2_descriptive_intervals.csv)',
        '- [训练前模型参数与预算](frozen_model_configuration.json)','- [联合运行登记](batch_pre_registration.json)',
        '- [逐折指标](outer_fold_metrics.csv)','- [汇总指标](model_summary.csv)','- [全部轮数](all_iteration_counts.csv)',
        '- [全部耗时与设备](all_fit_timings_devices.csv)','- [集成配对差值](ensemble_paired_gain_vs_best_single.csv)',
        '- [推荐判定](recommendation.json)','- [等权集成模型与映射配方](equal_probability_ensemble_specification.json)',
        '- [集成OOF](ensemble_outer_oof_predictions.csv)','- [LightGBM复用复核](lightgbm_reuse_verification.json)',
        '- [CatBoost原生模型复核](../CoreAllRecent_catboost_cpu_v1/verification.json)',
        '- [XGBoost原生模型复核](../CoreAllRecent_xgboost_cpu_v1/verification.json)']
    report=BATCH/'model_comparison_report.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    links=re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8'))
    for link in links:assert (BATCH/link).resolve().is_file(),link
    protected=[]
    for folder in [BATCH,FINAL,ROOT/'stage3/Model_comparison_tools',*RUNS.values()]:
        protected.extend(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='delivery_manifest.json')
    dump(BATCH/'delivery_manifest.json',{'artifacts':{str(p.relative_to(ROOT)):{'sha256':digest(p),'bytes':p.stat().st_size} for p in protected},'reused_LightGBM_reference_files':reference['references_sha256']})
    delivery=read(BATCH/'delivery_manifest.json')
    for rel,e in delivery['artifacts'].items():assert (ROOT/rel).stat().st_size==e['bytes'] and digest(ROOT/rel)==e['sha256'],rel
    again=read(BATCH/'recommendation.json');assert again['ensemble_recommended']==ensemble_gate(again['mean_auc_gain_vs_best_global_single'],again['positive_paired_outer_folds'],rule)
    assert read(BATCH/'verification.json')['status']=='passed'
    print(json.dumps({'status':'passed','summary':summaries,'recommendation':decision,'links_verified':len(links),'delivery_hashes_reverified':len(delivery['artifacts'])},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
