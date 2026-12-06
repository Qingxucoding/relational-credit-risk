"""Read verified monthly experiments and report paired comparisons without selection."""
from pathlib import Path
import sys,json,re
from source_contract import ROOT,SOURCES,digest,dump
sys.path.insert(0,str(ROOT/'experiments/B0_plus_bureau_lightgbm_cpu_v1'))
import lgbm_support
import numpy as np
import pandas as pd

OUT=ROOT/'experiments/H1_batch3_v1'
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    plan=read(OUT/'batch_pre_registration.json');base_dir=ROOT/'experiments/B0_lightgbm_cpu_v1'
    base=read(base_dir/'results.json');base_spec=read(base_dir/'run_spec.json')
    protocol=read(ROOT/'experiments/B0_plus_bureau_lightgbm_cpu_v1/run_spec.json')
    base_fold=pd.read_csv(base_dir/'outer_fold_metrics.csv').set_index('fit_id')
    base_oof=pd.read_csv(base_dir/'outer_oof_predictions.csv',float_precision='round_trip')
    for path,h in plan['shared_protocol_sha256'].items():assert digest(path)==h,path
    rows=[];folds=[];rounds=[];checks={};details={}
    def metric_row(name,result):
        return {'experiment':name,'outer_mean_roc_auc':result['outer_mean_roc_auc'],
            'outer_sample_sd_roc_auc':result['outer_sample_sd_roc_auc'],'delta_mean_auc_vs_B0':result['outer_mean_roc_auc']-base['outer_mean_roc_auc'],
            'outer_mean_log_loss':result['outer_mean_log_loss'],'outer_mean_average_precision':result['outer_mean_average_precision'],
            'outer_mean_brier_score':result['outer_mean_brier_score'],'pooled_oof_auc_secondary':result['pooled_outer_oof']['roc_auc']}
    rows.append(metric_row('B0',base))
    for source in SOURCES:
        folder=ROOT/f'experiments/B0_plus_{source}_lightgbm_cpu_v1';features=ROOT/f'stage3/B0_plus_{source}_v1'
        spec=read(folder/'run_spec.json');result=read(folder/'results.json');v=read(folder/'verification.json')
        freeze=read(features/'freeze_manifest.json');fv=read(features/'verification.json');summary=read(features/'build_summary.json')
        assert result['status']=='completed' and v['status']=='passed' and fv['status']=='passed'
        assert v['verified_real_data_fits']==20 and result['total_committed_fits']==20
        assert result['batch_pre_registration_sha256']==digest(OUT/'batch_pre_registration.json')
        entry=plan['runs'][folder.name]
        assert digest(folder/'run_spec.json')==entry['run_spec_sha256']
        assert digest(features/'freeze_manifest.json')==entry['feature_freeze_sha256']
        assert spec['inner_parameters']==base_spec['inner_parameters']==protocol['inner_parameters']
        assert spec['early_stopping']==base_spec['early_stopping']==protocol['early_stopping']
        assert spec['active_history_sources']==[source]
        for path,h in spec['input_sha256'].items():assert digest(path)==h,path
        for name,h in spec['code_sha256'].items():assert digest(folder/name)==h,name
        for name,e in freeze['artifacts'].items():assert digest(features/name)==e['sha256'],name
        for path,h in freeze['sources'].items():assert digest(path)==h,path
        for path,h in freeze['shared_code'].items():assert digest(path)==h,path
        for name,e in read(folder/'output_manifest.json')['artifacts'].items():assert digest(folder/name)==e['sha256'],name
        oof=pd.read_csv(folder/'outer_oof_predictions.csv',float_precision='round_trip')
        for col in ['row_index','SK_ID_CURR','outer_fold']:np.testing.assert_array_equal(oof[col],base_oof[col])
        assert len(oof)==307511 and oof.row_index.is_unique and oof.SK_ID_CURR.is_unique and oof.probability_target1.notna().all()
        table=pd.read_csv(folder/'outer_fold_metrics.csv').set_index('fit_id')
        assert len(table)==5 and table.index.is_unique and set(table.index)==set(base_fold.index)
        delta=[]
        for outer in range(1,6):
            a=table.loc[f'outer_{outer}'];b=base_fold.loc[f'outer_{outer}']
            record={'source':source,'outer_fold':outer,'B0_auc':float(b.roc_auc),'source_auc':float(a.roc_auc),
                'delta_auc':float(a.roc_auc-b.roc_auc),'B0_log_loss':float(b.log_loss),'source_log_loss':float(a.log_loss),'delta_log_loss':float(a.log_loss-b.log_loss)}
            folds.append(record);delta.append(record['delta_auc']);selected=result['selected_rounds'][str(outer)]
            assert selected['outer_refit_rounds']==int(np.median(selected['inner_best_iterations']))
            rounds.append({'source':source,'outer_fold':outer,**{f'inner_{i}_best_iteration':n for i,n in enumerate(selected['inner_best_iterations'],1)},'outer_refit_rounds':selected['outer_refit_rounds']})
        row=metric_row('B0 + '+source,result);rows.append(row)
        details[source]={**row,'positive_delta_folds':sum(d>0 for d in delta),'paired_delta_auc_by_fold':delta,
            'delta_auc_min':min(delta),'delta_auc_max':max(delta),'build':summary,'feature_failure_tests':len(fv['failure_tests']),
            'training_rejection_tests':len(read(folder/'preflight_checks.json')['rejection_tests']),
            'inner_fits_hitting_2000_cap':result['inner_fits_hitting_2000_cap']}
        checks[source]={'status':'passed','feature_and_model_hashes_unchanged':True,'source_features':fv['source_features'],
            'root_applications_retained':307511,'independent_single_business_source':True,
            'feature_failure_tests_rejected':len(fv['failure_tests']),'training_preflight_rejections':details[source]['training_rejection_tests'],
            'verified_real_data_fits':20,'OOF_keys_and_folds_identical_to_B0':True,'all_train_only_vocabularies_verified':True,
            'all_median_round_refits_verified':True,'native_and_joblib_predictions_and_metrics_reproduced':True,
            'parameters_unchanged_from_B0_and_bureau_protocol':True}
    pd.DataFrame(rows).to_csv(OUT/'model_comparison.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(folds).to_csv(OUT/'paired_outer_fold_comparison.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(rounds).to_csv(OUT/'selected_rounds_comparison.csv',index=False,encoding='utf-8-sig')
    dump(OUT/'comparison.json',{'primary_reference':'B0_lightgbm_cpu_v1','sources':details,
        'source_variant_promoted':False,'H2_H3_V3_executed':False,
        'limits':['Paired fold changes are descriptive, not significance tests.','Single-source gain cannot be summed or interpreted as Full-minus-source contribution.','No cross-time or true-customer generalization claim.']})
    lines=['# H1 第三批：三个独立月表来源实验','','每个方案均从原始 B0_v1 出发，仅加入指定的一个业务来源。三套特征表、逐列血缘、失败测试与配置在本批首次真实数据拟合前共同冻结并登记。','',
        '## 外层结果','','主指标为五折 ROC-AUC 均值和样本标准差；LogLoss、Brier 越低越好，AP 越高越好。','',
        '| 方案 | AUC 均值 | 样本标准差 | ΔAUC vs B0 | LogLoss | AP | Brier |','|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['experiment']} | {r['outer_mean_roc_auc']:.6f} | {r['outer_sample_sd_roc_auc']:.6f} | {r['delta_mean_auc_vs_B0']:+.6f} | {r['outer_mean_log_loss']:.6f} | {r['outer_mean_average_precision']:.6f} | {r['outer_mean_brier_score']:.6f} |")
    lines+=['','## 配对逐折结果','','| 来源 | 折 | B0 AUC | 来源方案 AUC | ΔAUC |','|---|---:|---:|---:|---:|']
    for r in folds:lines.append(f"| {r['source']} | {r['outer_fold']} | {r['B0_auc']:.6f} | {r['source_auc']:.6f} | {r['delta_auc']:+.6f} |")
    lines+=['','## 申请覆盖与特征','','全部 307,511 个申请均保留，键和顺序与 B0 完全一致。预测列不含 TARGET、直接 ID、折号或 stage2 评价覆盖标签；来源计数来自申请自身记录，不读取评价分层文件。','',
        '| 来源 | 申请对应记录 | 负月业务记录 | 有信息申请（含仅月0） | 无该来源申请（保留） | 新增列 | 合计列 |','|---|---:|---:|---:|---:|---:|---:|']
    for source,d in details.items():
        b=d['build'];lines.append(f"| {source} | {b['retained_root_records']:,} | {b['negative_month_root_records']:,} | {b['source_applications']:,} | {b['source_missing_applications']:,} | {b['source_features']} | {b['combined_features']} |")
    lines+=['',
        '**bureau_balance：** 30 个来源特征，包括负月记录数、合同数、观测月份数、状态众数/分布及已知数值状态中的逾期记录占比。0..5、C、X 保留原义；C/X 不编码为正常状态0。仅通过 bureau 的 SK_ID_BUREAU、SK_ID_CURR 关联，父表其他业务值与更新时间均不读取；晚更新父记录的 ID 桥仍可使用。','',
        '14,701,612 条申请对应记录中，14,355,942 条负月记录可贡献业务值，345,670 条月0记录只生成存在标记。92,046 个申请有负月业务历史，87,829 个有月0标记，其中185个仅有月0；后者计数为0、统计为缺失，唯一信息是月0标记。','',
        '原始 bureau_balance 另有3,120,184条记录无法经已发布的 bureau ID 对归属申请，已显式隔离计数，不猜测所有者。初次构建曾因这一严格检查停止，仅生成协议文件；随后在任何模型拟合前加入显式隔离记账，重建并独立核对所有申请内覆盖数与 stage2 一致。此前部分协议保留在 failed_unmatched_guard 目录，未用作特征。','',
        '**POS_CASH_balance：** 39 个来源特征。4个数值字段取已知数、最小、最大、均值、样本标准差；另含逾期正值记录占比、合同状态众数/分布等。CNT_INSTALMENT 与 CNT_INSTALMENT_FUTURE 以 PLANNED 命名，只表示当期计划状态，不能解释成已发生还款。直接使用本表 SK_ID_CURR，不因 previous_application 缺父记录而丢弃月记录。','',
        '**credit_card_balance：** 129 个来源特征。19个数值字段的记录分布、逾期/状态汇总，以及同快照余额/额度、提款/额度、付款额/最低计划额比值。仅有限分子与有限正分母形成比值；保留负余额/应收等原报送值，不擅自置零。付款比值不表示整期结清、合规还款或最终违约。直接使用本表申请键，不依赖 previous_application 业务字段。','',
        '三套新增特征均保留1个字符串状态众数，合并 B0 后均有17个类别列。所有业务统计严格基于 MONTHS_BALANCE<0；月0只有 HAS_MONTH0_RECORD 一个布尔值。POS 和信用卡当前文件无月0记录，预声明标记保留为常量0，不做数据驱动筛选。原始负月记录中未发现重复合同-月份键，重复检查列仍按预先定义保留。','',
        '金额只取原报送值分布与同快照比值，不跨月或跨合同求总金额，不假设汇率。统计按记录加权，因此长历史合同权重较大。无历史申请：计数0、无法定义的数值统计与类别众数缺失。未构造伪日历、窗口、趋势、转移或最近K条特征。','',
        '## 固定训练协议与自动检查','','复用 stage2 外层5折、内层3折。每个 outer_train 内进行3次早停，固定 learning_rate=0.05、num_leaves=31、min_child_samples=50、上限2000轮、patience=100；取三个 best_iteration 中位数，在完整 outer_train 重训。外层不传 eval_set、不早停，只评分。其余参数逐项匹配既有 B0/bureau 协议，未调参或使用 class_weight/sample_weight。','',
        '类别词表仅拟合当前训练折 X，不接触标签或验证折词表；验证折未知类别映射为缺失。特征构建是申请内无监督汇总，不学习跨申请统计，TARGET、评价分层及其他业务来源注入均被拒绝。','',
        '每套20次拟合（15次内层、5次外层重训），共60次。保存模型后逐一用 joblib 和原生文本模型重现预测与指标，检查词表、早停、重训轮数和 OOF 每申请恰好一次。','',
        '| 来源 | 特征失败测试全部拒绝 | 训练前失败测试全部拒绝 | 已复核真实拟合 | 内层触及2000上限 |','|---|---:|---:|---:|---:|']
    for source,d in details.items():lines.append(f"| {source} | {d['feature_failure_tests']} | {d['training_rejection_tests']} | 20 | {d['inner_fits_hitting_2000_cap']} |")
    lines+=['','特征测试同时覆盖：全体行/键与B0值保留、全部申请上的独立逐列重算、月0业务突变与重复不变性、ID数值和行顺序不变性、按申请分批不变性、未知状态/分母边界、桥接字段白名单与所有权冲突。未来月、未知月、非整数月、标签、覆盖标签、其他业务字段和直接ID预测列等均触发失败。','',
        '## 重训轮数','','| 来源 | 外层折 | 内层1 | 内层2 | 内层3 | 中位数重训 |','|---|---:|---:|---:|---:|---:|']
    for r in rounds:lines.append(f"| {r['source']} | {r['outer_fold']} | {r['inner_1_best_iteration']} | {r['inner_2_best_iteration']} | {r['inner_3_best_iteration']} | {r['outer_refit_rounds']} |")
    lines+=['','## 证据范围','']
    for source,d in details.items():lines.append(f"- {source}：平均 ΔAUC {d['delta_mean_auc_vs_B0']:+.6f}，{d['positive_delta_folds']}/5 折为正，单折范围 [{d['delta_auc_min']:+.6f}, {d['delta_auc_max']:+.6f}]。")
    lines+=['','逐折差值为描述性证据，不是正式显著性检验。当前结果评价的是这套冻结特征与固定学习器；单来源增益不能相加，也不等于完整模型减来源的条件贡献。来源覆盖率不代表来源本身优劣，当前未做覆盖分层模型评价。','',
        '剩余风险：公开快照缺少生产级逐字段可用时间，不能证明严格 point-in-time 重建；随机申请级划分不保证跨时间或真实客户独立外推；无法关联的原始 bureau 月记录留下信息缺口；后续若反复依据同一外层分数修改配置，会产生选择乐观偏差。','',
        '本批保持原主基线，不自动晋升来源方案，不合并来源，不开展 H2/H3/V3 或全量部署模型训练。','',
        '## 文件入口','','- [训练前联合登记](batch_pre_registration.json)','- [汇总指标](model_comparison.csv)','- [逐折配对](paired_outer_fold_comparison.csv)','- [轮数表](selected_rounds_comparison.csv)']
    for source in SOURCES:
        for label,name in [('特征清单','feature_catalog.csv'),('逐列血缘','feature_lineage.json'),('类型缺失基数摘要','feature_summary.csv'),('特征冻结','freeze_manifest.json'),('特征失败测试','verification.json')]:
            lines.append(f'- [{source} {label}](../../stage3/B0_plus_{source}_v1/{name})')
        lines.append(f'- [{source} 模型复核](../B0_plus_{source}_lightgbm_cpu_v1/verification.json)')
    report=OUT/'H1_batch3_report.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    links=re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8'))
    for link in links:assert (OUT/link).resolve().is_file(),link
    dump(OUT/'verification.json',{'status':'passed','experiments':checks,'total_new_real_data_fits_verified':60,
        'all_three_features_lineages_tests_frozen_before_training':True,'applications_per_variant':307511,
        'local_markdown_links_checked':len(links),'source_variant_promoted':False,'H2_H3_V3_executed':False})
    protected=[]
    for folder in [OUT,ROOT/'stage3/H1_batch3_tools']+[ROOT/f'{stage}/B0_plus_{s}{suffix}' for s in SOURCES for stage,suffix in [('stage3','_v1'),('experiments','_lightgbm_cpu_v1')]]:
        protected.extend(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='delivery_manifest.json')
    dump(OUT/'delivery_manifest.json',{'artifacts':{str(p.relative_to(ROOT)):{'sha256':digest(p),'bytes':p.stat().st_size} for p in protected}})
    delivery=read(OUT/'delivery_manifest.json')
    for relative,e in delivery['artifacts'].items():assert (ROOT/relative).stat().st_size==e['bytes'] and digest(ROOT/relative)==e['sha256'],relative
    reread=read(OUT/'comparison.json');assert set(reread['sources'])==set(SOURCES) and not reread['source_variant_promoted']
    for source,d in reread['sources'].items():assert d['positive_delta_folds']==sum(v>0 for v in d['paired_delta_auc_by_fold'])
    assert read(OUT/'verification.json')['status']=='passed'
    print(json.dumps({'status':'passed','comparison':rows,'positive_delta_folds':{s:d['positive_delta_folds'] for s,d in details.items()},
        'local_links_verified':len(links),'delivery_hashes_read_back_and_verified':len(delivery['artifacts'])},ensure_ascii=False,indent=2))


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
