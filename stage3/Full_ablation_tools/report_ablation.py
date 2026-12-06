"""Read all seven verified fits and quantify paired Full-minus-source effects."""
from pathlib import Path
import sys,json,re
import full_contract as c
from full_contract import ROOT,SOURCES,VARIANTS,BLOCKS,digest,dump,read
sys.path.insert(0,str(ROOT/'experiments/Full_lightgbm_cpu_v1'))
import lgbm_support
import numpy as np
import pandas as pd

OUT=ROOT/'experiments/Full_ablation_v1';FEATURES=ROOT/'stage3/FeatureFull_v1'


def main():
    plan=read(OUT/'batch_pre_registration.json');freeze=read(FEATURES/'freeze_manifest.json');fv=read(FEATURES/'verification.json')
    for name,e in freeze['artifacts'].items():assert digest(FEATURES/name)==e['sha256'],name
    for path,h in freeze['shared_code'].items():assert digest(path)==h,path
    for path,h in plan['shared_protocol_sha256'].items():assert digest(path)==h,path
    inventory=read(FEATURES/'source_inventory.json')
    for block in BLOCKS:assert c.verify_parent(c.parent_info(block))==inventory[block]
    reference=ROOT/'experiments/B0_lightgbm_cpu_v1';base=read(reference/'results.json');base_spec=read(reference/'run_spec.json')
    base_oof=pd.read_csv(reference/'outer_oof_predictions.csv',float_precision='round_trip')
    metrics={};results={};rows=[];outer_rows=[];rounds=[];checks={}
    baseline={'specification':'B0 (existing)','features':121,'outer_mean_roc_auc':base['outer_mean_roc_auc'],
        'outer_sample_sd_roc_auc':base['outer_sample_sd_roc_auc'],'delta_auc_vs_B0':0.,
        'outer_mean_log_loss':base['outer_mean_log_loss'],'outer_mean_average_precision':base['outer_mean_average_precision'],'outer_mean_brier_score':base['outer_mean_brier_score']}
    rows.append(baseline)
    for variant in VARIANTS:
        folder=ROOT/f'experiments/{variant}_lightgbm_cpu_v1';result=read(folder/'results.json');spec=read(folder/'run_spec.json');v=read(folder/'verification.json')
        projection=read(FEATURES/'specifications'/f'{variant}.json');c.check_projection(read(FEATURES/'feature_registry.json')['features'],projection)
        assert result['status']=='completed' and v['status']=='passed' and v['verified_real_data_fits']==20 and result['total_committed_fits']==20
        assert result['batch_pre_registration_sha256']==digest(OUT/'batch_pre_registration.json')
        entry=plan['runs'][folder.name]
        assert entry['run_spec_sha256']==digest(folder/'run_spec.json') and entry['feature_freeze_sha256']==digest(FEATURES/'freeze_manifest.json')
        assert entry['projection_sha256']==digest(FEATURES/'specifications'/f'{variant}.json')
        assert spec['inner_parameters']==base_spec['inner_parameters'] and spec['early_stopping']==base_spec['early_stopping']
        assert spec['active_history_sources']==projection['active_history_sources'] and spec['removed_source']==projection['removed_source']
        for path,h in spec['input_sha256'].items():assert digest(path)==h,path
        for name,h in spec['code_sha256'].items():assert digest(folder/name)==h,name
        for name,e in read(folder/'output_manifest.json')['artifacts'].items():assert digest(folder/name)==e['sha256'],name
        oof=pd.read_csv(folder/'outer_oof_predictions.csv',float_precision='round_trip')
        for col in ['row_index','SK_ID_CURR','outer_fold']:np.testing.assert_array_equal(oof[col],base_oof[col])
        assert len(oof)==307511 and oof.row_index.is_unique and oof.SK_ID_CURR.is_unique and oof.probability_target1.notna().all()
        table=pd.read_csv(folder/'outer_fold_metrics.csv').set_index('fit_id')
        assert len(table)==5 and table.index.is_unique and set(table.index)=={f'outer_{i}' for i in range(1,6)}
        metrics[variant]=table;results[variant]=result
        row={'specification':variant,'features':len(projection['feature_order']),'outer_mean_roc_auc':result['outer_mean_roc_auc'],
            'outer_sample_sd_roc_auc':result['outer_sample_sd_roc_auc'],'delta_auc_vs_B0':result['outer_mean_roc_auc']-base['outer_mean_roc_auc'],
            'outer_mean_log_loss':result['outer_mean_log_loss'],'outer_mean_average_precision':result['outer_mean_average_precision'],'outer_mean_brier_score':result['outer_mean_brier_score']}
        rows.append(row)
        for i in range(1,6):
            fold=table.loc[f'outer_{i}'];outer_rows.append({'specification':variant,'outer_fold':i,**{k:float(fold[k]) for k in ['roc_auc','log_loss','average_precision','brier_score']}})
            selected=result['selected_rounds'][str(i)];assert selected['outer_refit_rounds']==int(np.median(selected['inner_best_iterations']))
            rounds.append({'specification':variant,'outer_fold':i,**{f'inner_{j}_best_iteration':n for j,n in enumerate(selected['inner_best_iterations'],1)},'outer_refit_rounds':selected['outer_refit_rounds']})
        checks[variant]={'status':'passed','features':len(projection['feature_order']),'verified_real_data_fits':20,
            'same_V2_indices_and_OOF_application_alignment':True,'all_train_only_vocabularies_verified':True,
            'all_3_inner_early_stops_and_median_refits_per_outer_verified':True,'outer_eval_set_absent':True,
            'native_and_joblib_predictions_and_scores_reproduced':True,'all_learning_parameters_match_B0':True,
            'frozen_input_projection_and_model_hashes_unchanged':True,'removed_descendants_and_presence_markers_absent':True,
            'inner_fits_hitting_2000_cap':result['inner_fits_hitting_2000_cap']}
    full=metrics['Full'];effects=[];paired=[];context=[];context_hashes={}
    for source in SOURCES:
        name='Full_minus_'+source;abl=metrics[name].reindex(full.index)
        auc=full.roc_auc-abl.roc_auc;loss=abl.log_loss-full.log_loss
        old=ROOT/f'experiments/B0_plus_{source}_lightgbm_cpu_v1';single=read(old/'results.json');old_spec=read(old/'run_spec.json')
        assert read(old/'verification.json')['status']=='passed' and old_spec['inner_parameters']==base_spec['inner_parameters']
        assert old_spec['input_sha256'][str(ROOT/'stage2/nested_fold_indices.npz')]==digest(ROOT/'stage2/nested_fold_indices.npz')
        for filename in ['results.json','run_spec.json','verification.json']:context_hashes[str(old/filename)]=digest(old/filename)
        single_gain=single['outer_mean_roc_auc']-base['outer_mean_roc_auc']
        effect={'removed_source':source,'full_mean_auc':results['Full']['outer_mean_roc_auc'],'ablated_mean_auc':results[name]['outer_mean_roc_auc'],
            'conditional_delta_auc_full_minus_ablated':float(auc.mean()),'sample_sd_paired_delta_auc':float(auc.std(ddof=1)),
            'min_paired_delta_auc':float(auc.min()),'max_paired_delta_auc':float(auc.max()),'folds_where_removal_hurts_auc':int(auc.gt(0).sum()),
            'delta_log_loss_ablated_minus_full':float(loss.mean()),'delta_AP_full_minus_ablated':float((full.average_precision-abl.average_precision).mean()),
            'delta_Brier_ablated_minus_full':float((abl.brier_score-full.brier_score).mean()),'existing_single_source_delta_auc_vs_B0':single_gain}
        assert abs(effect['conditional_delta_auc_full_minus_ablated']-(effect['full_mean_auc']-effect['ablated_mean_auc']))<1e-12
        effects.append(effect);context.append({'source':source,'single_source_mean_auc':single['outer_mean_roc_auc'],'single_source_delta_auc_vs_B0':single_gain,
            'conditional_delta_auc_full_minus_ablated':float(auc.mean())})
        for i in range(1,6):
            key=f'outer_{i}';paired.append({'removed_source':source,'outer_fold':i,'Full_auc':float(full.loc[key,'roc_auc']),
                'ablated_auc':float(abl.loc[key,'roc_auc']),'conditional_delta_auc_full_minus_ablated':float(auc.loc[key]),
                'delta_log_loss_ablated_minus_full':float(loss.loc[key])})
    for filename,data in [('model_comparison.csv',rows),('conditional_source_effects.csv',effects),('paired_conditional_effects.csv',paired),
            ('outer_fold_metrics_all.csv',outer_rows),('selected_rounds_all.csv',rounds),('single_source_context.csv',context)]:
        pd.DataFrame(data).to_csv(OUT/filename,index=False,encoding='utf-8-sig')
    dump(OUT/'comparison.json',{'reference':'Full','effect_direction':'AUC(Full)-AUC(Full-minus-source); positive = removal hurts',
        'Full':results['Full'],'conditional_source_effects':effects,'existing_single_source_context_sha256':context_hashes,
        'no_significance_or_causal_claim':True,'final_variant_selected':False,'H2_H3_V3_executed':False})
    lines=['# Full 条件消融实验','','原始冻结 B0 与六个来源特征块直接组成 FeatureFull；没有新派生、重算或跨来源业务特征。七个规格、血缘、失败测试和训练配置在首次 Full 拟合前全部冻结。','',
        '## 七个规格的外层评价','','AUC 为外层5折均值，标准差为样本标准差。LogLoss/Brier 越低越好，AP 越高越好。B0 为既有结果，本轮未重训。','',
        '| 规格 | 特征列 | AUC 均值 | 样本标准差 | ΔAUC vs B0 | LogLoss | AP | Brier |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['specification']} | {r['features']} | {r['outer_mean_roc_auc']:.6f} | {r['outer_sample_sd_roc_auc']:.6f} | {r['delta_auc_vs_B0']:+.6f} | {r['outer_mean_log_loss']:.6f} | {r['outer_mean_average_precision']:.6f} | {r['outer_mean_brier_score']:.6f} |")
    lines+=['','## 条件来源贡献','','主效应定义为 **AUC(Full) − AUC(Full−来源)**。正值表示移除来源后变差；负值表示移除后更好。标准差基于同一外层折上的五个配对差值，未进行显著性检验。','',
        '| 移除来源 | 条件 ΔAUC | 配对差值样本标准差 | 移除后变差折数 | 最小差值 | 最大差值 | 既有单来源 ΔAUC |','|---|---:|---:|---:|---:|---:|---:|']
    for e in effects:lines.append(f"| {e['removed_source']} | {e['conditional_delta_auc_full_minus_ablated']:+.6f} | {e['sample_sd_paired_delta_auc']:.6f} | {e['folds_where_removal_hurts_auc']}/5 | {e['min_paired_delta_auc']:+.6f} | {e['max_paired_delta_auc']:+.6f} | {e['existing_single_source_delta_auc_vs_B0']:+.6f} |")
    lines+=['','单来源增益与条件贡献回答不同问题。特征信息重叠、树的交互与有限拟合容量会使它们不同；不能相加，也不能解释为因果效应。本轮保留全部七个预声明结果，不自动挑选最终方案。','',
        '## 配对逐折差值','','| 移除来源 | 折 | Full AUC | 删来源 AUC | Full−删来源 |','|---|---:|---:|---:|---:|']
    for e in paired:lines.append(f"| {e['removed_source']} | {e['outer_fold']} | {e['Full_auc']:.6f} | {e['ablated_auc']:.6f} | {e['conditional_delta_auc_full_minus_ablated']:+.6f} |")
    lines+=['','## 冻结的特征与血缘','','FeatureFull 为 307,511 行 × 668 列，其中38个字符串类别列。B0为121列；六来源分别为 bureau103、bureau_balance30、previous_application184、POS39、信用卡129、installments62列。全部申请及原顺序保留，没有目标、直接ID、折号或评价覆盖标签进入预测列。','',
        '各块的原冻结清单、原数据、代码和申请键均已校验；新的有类型块缓存与 FeatureFull.pkl 逐列、逐值、逐类型匹配原CSV特征块。七个规格是同一 FeatureFull 的不可变列投影，不复制七套宽表。', '',
        '删来源由业务依赖血缘决定，并校验与整个来源块精确相等：计数、众数、缺失统计、HAS_RECORD、HAS_MONTH0_RECORD、币种定义标记等全部移除。保留列的值不变，B0始终完整保留。没有跨来源业务派生字段。','',
        '**Full−bureau 保留 bureau_balance。** bureau_balance 的业务依赖是自身；bureau 的两个纯ID字段仅为已批准的关联血缘，不构成 bureau 预测业务依赖。本轮直接重用月表冻结特征，不重新读取父表业务值。','',
        '原时间与特殊值规则全部继承：bureau晚更新业务记录排除、月0只保留来源存在标记、计划日期不作为实际事件、无历史申请保留、DAYS_EMPLOYED异常规则不变。','',
        '## 训练与复核','','七个规格都使用相同 stage2/V2 外层5折和内层3折；参数逐项对照既有B0/bureau实验。learning_rate=0.05、num_leaves=31、min_child_samples=50、内层上限2000轮、patience=100，仍为CPU、每次2线程、串行拟合。未使用class_weight/sample_weight，也未调参。','',
        '每个规格、每个外层分别执行3次内层早停，再用该规格自己的中位 best_iteration 在完整 outer_train 重训；外层只评分，无eval_set或早停。因此条件差异评价的是同一选择协议下分别重训的完整流程，并非强制相同树数的模型。','',
        '类别词表只从当前训练折X建立；不读取验证折词表或标签，未知类别转为原生缺失。内层标签仅用于早停/评分，外层标签仅用于最终评分。所有列与规格在外层结果出现前冻结，不依赖外层结果筛选。','',
        '为宽表减少无谓DataFrame复制，使用pandas3的copy-on-write及一次性行切片；数值、类型、类别规则和参数不变。七套实现均与原实现逐值比较，并在既有B0模型的1000个验证样本上得到完全相同预测；未为等价性检查训练新模型。','',
        f"FeatureFull通过{len(fv['failure_tests'])}项非法输入/消融失败测试，包括残留各来源存在标记、跨来源依赖、错误删除ID桥接子来源、目标/ID/评价标签注入、B0丢失、类型变更、键重复/乱序及哈希篡改。另有每规格10项训练边界拒绝测试。",'',
        '本轮共140次真实拟合：105次内层、35次外层重训。全部模型均重新加载joblib和原生文本版本复算预测、指标、类别词表、早停轮数、中位重训轮数和OOF申请对齐。','',
        '| 规格 | 已复核拟合 | 内层触及2000上限 |','|---|---:|---:|']
    for variant in VARIANTS:lines.append(f"| {variant} | 20 | {results[variant]['inner_fits_hitting_2000_cap']} |")
    lines+=['','## 解释边界','','本结果是当前冻结特征表达、固定学习器与V2验证下的条件预测贡献。五折训练集相互重叠，配对方向与标准差不等于独立重复实验的显著性证据；单次小差值不宜断言来源必要或无用。','',
        '公开历史快照缺少生产级逐字段可用时间，既有的point-in-time限制仍在；随机申请级划分不能保证跨时间或真实客户外推。原始bureau月表无法归属申请的记录仍按既有冻结规则隔离。后续若反复据同一外层成绩选择或修改方案，会增加选择乐观偏差。','',
        '本轮未开展H2、H3、V3、来源重设计或全量部署模型训练；未自动晋升任何最终变体。','',
        '## 文件入口','','- [FeatureFull规格清单](../../stage3/FeatureFull_v1/specification_summary.csv)',
        '- [668列特征清单](../../stage3/FeatureFull_v1/feature_catalog.csv)','- [逐列血缘](../../stage3/FeatureFull_v1/feature_lineage.json)',
        '- [原冻结块哈希与关联键清单](../../stage3/FeatureFull_v1/source_inventory.json)','- [特征及七规格冻结清单](../../stage3/FeatureFull_v1/freeze_manifest.json)',
        '- [特征/删来源失败测试](../../stage3/FeatureFull_v1/verification.json)','- [训练前联合登记](batch_pre_registration.json)',
        '- [预处理等价性检查](preprocessing_equivalence.json)','- [七规格指标](model_comparison.csv)',
        '- [条件贡献汇总](conditional_source_effects.csv)','- [条件贡献逐折差值](paired_conditional_effects.csv)',
        '- [全部35个外层折指标](outer_fold_metrics_all.csv)','- [全部重训轮数](selected_rounds_all.csv)',
        '- [单来源与条件贡献对照](single_source_context.csv)']
    for variant in VARIANTS:lines.append(f'- [{variant} 模型复核](../{variant}_lightgbm_cpu_v1/verification.json)')
    report=OUT/'Full_ablation_report.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    links=re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8'))
    for link in links:assert (OUT/link).resolve().is_file(),link
    dump(OUT/'verification.json',{'status':'passed','experiments':checks,'total_real_data_fits_verified':140,
        'all_seven_specs_frozen_before_training':True,'all_source_values_dtypes_and_rows_preserved':True,
        'source_descendants_and_presence_markers_removed':True,'bureau_balance_retained_in_minus_bureau':True,
        'paired_outer_folds_verified':True,'applications_per_variant':307511,'local_markdown_links_checked':len(links),
        'final_variant_selected':False,'H2_H3_V3_executed':False})
    protected=[]
    for folder in [OUT,FEATURES,ROOT/'stage3/Full_ablation_tools']+[ROOT/f'experiments/{v}_lightgbm_cpu_v1' for v in VARIANTS]:
        protected.extend(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='delivery_manifest.json')
    dump(OUT/'delivery_manifest.json',{'artifacts':{str(p.relative_to(ROOT)):{'sha256':digest(p),'bytes':p.stat().st_size} for p in protected}})
    delivered=read(OUT/'delivery_manifest.json')
    for rel,e in delivered['artifacts'].items():assert (ROOT/rel).stat().st_size==e['bytes'] and digest(ROOT/rel)==e['sha256'],rel
    assert read(OUT/'verification.json')['status']=='passed'
    again=read(OUT/'comparison.json');assert len(again['conditional_source_effects'])==6 and not again['final_variant_selected']
    print(json.dumps({'status':'passed','models':rows,'conditional_source_effects':effects,
        'local_links_verified':len(links),'delivery_hashes_read_back_and_verified':len(delivered['artifacts'])},ensure_ascii=False,indent=2))


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
