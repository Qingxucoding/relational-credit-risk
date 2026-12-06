"""Compare completed, independently verified single-source runs without selection."""
from pathlib import Path
import hashlib
import json
import re
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/B0_plus_bureau_lightgbm_cpu_v1'))
from lgbm_support import digest,dump
import numpy as np
import pandas as pd

OUT=ROOT/'experiments/H1_batch2_v1'
SOURCES=['previous_application','installments_payments']


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    plan=read(OUT/'batch_pre_registration.json')
    reference=ROOT/'experiments/B0_lightgbm_cpu_v1'
    reference_spec=read(reference/'run_spec.json')
    base=pd.read_csv(reference/'outer_fold_metrics.csv').set_index('fit_id')
    base_oof=pd.read_csv(reference/'outer_oof_predictions.csv',float_precision='round_trip')
    baseline=read(reference/'results.json')
    rows=[];fold_rows=[];round_rows=[];checks={};comparison={}
    for label,folder in [('B0',reference),('B0 + bureau (prior experiment)',ROOT/'experiments/B0_plus_bureau_lightgbm_cpu_v1')]+[(f'B0 + {s}',ROOT/f'experiments/B0_plus_{s}_lightgbm_cpu_v1') for s in SOURCES]:
        result=read(folder/'results.json')
        row={'experiment':label,'outer_mean_roc_auc':result['outer_mean_roc_auc'],
             'outer_sample_sd_roc_auc':result['outer_sample_sd_roc_auc'],
             'delta_mean_auc_vs_B0':result['outer_mean_roc_auc']-baseline['outer_mean_roc_auc'],
             'outer_mean_log_loss':result['outer_mean_log_loss'],
             'outer_mean_average_precision':result['outer_mean_average_precision'],
             'outer_mean_brier_score':result['outer_mean_brier_score'],
             'pooled_oof_auc_secondary':result['pooled_outer_oof']['roc_auc']}
        rows.append(row)
        if not any(label==f'B0 + {s}' for s in SOURCES):continue
        source=label.removeprefix('B0 + ')
        features=ROOT/f'stage3/B0_plus_{source}_v1'
        spec=read(folder/'run_spec.json');verification=read(folder/'verification.json')
        assert result['status']=='completed' and verification['status']=='passed'
        assert verification['verified_real_data_fits']==20
        assert digest(folder/'run_spec.json')==plan['runs'][folder.name]['run_spec_sha256']
        assert digest(features/'freeze_manifest.json')==plan['runs'][folder.name]['feature_freeze_sha256']
        assert digest(OUT/'batch_pre_registration.json')==result['batch_pre_registration_sha256']
        assert spec['inner_parameters']==reference_spec['inner_parameters']
        assert spec['early_stopping']==reference_spec['early_stopping']
        assert spec['active_history_sources']==[source]
        assert spec['input_sha256'][str(ROOT/'stage2/nested_fold_indices.npz')]==digest(ROOT/'stage2/nested_fold_indices.npz')
        for path,h in spec['input_sha256'].items():assert digest(path)==h
        freeze=read(features/'freeze_manifest.json')
        for name,entry in freeze['artifacts'].items():assert digest(features/name)==entry['sha256']
        for path,h in freeze['sources'].items():assert digest(path)==h
        for path,h in freeze['shared_code'].items():assert digest(path)==h
        for name,entry in read(folder/'output_manifest.json')['artifacts'].items():assert digest(folder/name)==entry['sha256']
        oof=pd.read_csv(folder/'outer_oof_predictions.csv',float_precision='round_trip')
        for col in ['row_index','SK_ID_CURR','outer_fold']:np.testing.assert_array_equal(oof[col],base_oof[col])
        assert len(oof)==307511 and oof.row_index.is_unique and oof.SK_ID_CURR.is_unique
        assert oof.probability_target1.notna().all()
        frame=pd.read_csv(folder/'outer_fold_metrics.csv').set_index('fit_id')
        assert len(frame)==5 and frame.index.is_unique and set(frame.index)==set(base.index)
        deltas=[]
        for outer in range(1,6):
            key=f'outer_{outer}';a=frame.loc[key];b=base.loc[key]
            item={'source':source,'outer_fold':outer,'B0_auc':float(b.roc_auc),'source_auc':float(a.roc_auc),
                  'delta_auc':float(a.roc_auc-b.roc_auc),'B0_log_loss':float(b.log_loss),
                  'source_log_loss':float(a.log_loss),'delta_log_loss':float(a.log_loss-b.log_loss)}
            fold_rows.append(item);deltas.append(item['delta_auc'])
            selection=result['selected_rounds'][str(outer)]
            assert selection['outer_refit_rounds']==int(np.median(selection['inner_best_iterations']))
            round_rows.append({'source':source,'outer_fold':outer,
                **{f'inner_{i}_best_iteration':v for i,v in enumerate(selection['inner_best_iterations'],1)},
                'outer_refit_rounds':selection['outer_refit_rounds']})
        comparison[source]={**row,'positive_delta_folds':sum(d>0 for d in deltas),
            'paired_delta_auc_by_fold':deltas,'delta_auc_min':min(deltas),'delta_auc_max':max(deltas),
            'inner_fits_hitting_2000_cap':result['inner_fits_hitting_2000_cap'],
            'build':read(features/'build_summary.json'),
            'feature_failure_tests':len(read(features/'verification.json')['failure_tests']),
            'training_preflight_rejection_tests':len(read(folder/'preflight_checks.json')['rejection_tests'])}
        checks[source]={'feature_hashes_unchanged':True,'fold_indices_identical_to_B0':True,
            'OOF_keys_and_folds_exactly_aligned_to_B0':True,'training_verification':'passed',
            'verified_fits':20,'predictions_reproduced_from_native_and_joblib_models':True,
            'parameters_identical_to_B0_and_bureau_protocol':True,'independent_single_source':True}
    pd.DataFrame(rows).to_csv(OUT/'model_comparison.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(fold_rows).to_csv(OUT/'paired_outer_fold_comparison.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(round_rows).to_csv(OUT/'selected_rounds_comparison.csv',index=False,encoding='utf-8-sig')
    dump(OUT/'comparison.json',{'primary_reference':'B0_lightgbm_cpu_v1','sources':comparison,
        'source_variant_promoted':False,'H2_H3_V3_executed':False,
        'inference_limits':['Fold differences are descriptive, not a formal significance test.',
            'A source added alone does not estimate its unique contribution conditional on all other sources.',
            'These features and this fixed learner are evaluated, not every possible use of the source.']})
    lines=['# H1 第二批独立单来源实验', '',
        '两套来源特征及训练配置在本批首次拟合前共同冻结。每个方案均从原始 B0_v1 出发，单独加入一种历史来源。', '',
        '## 实验结果', '',
        '主指标为外层五折 ROC-AUC 的均值和样本标准差；LogLoss、Brier 越低越好，AP 越高越好。bureau 为既有实验，仅列作背景。', '',
        '| 特征方案 | AUC 均值 | 样本标准差 | 相对 B0 的 ΔAUC | LogLoss | AP | Brier |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['experiment']} | {r['outer_mean_roc_auc']:.6f} | {r['outer_sample_sd_roc_auc']:.6f} | {r['delta_mean_auc_vs_B0']:+.6f} | {r['outer_mean_log_loss']:.6f} | {r['outer_mean_average_precision']:.6f} | {r['outer_mean_brier_score']:.6f} |")
    lines += ['', '## 配对外层折结果', '', '| 来源 | 折 | B0 AUC | 加入来源后 AUC | ΔAUC |', '|---|---:|---:|---:|---:|']
    for r in fold_rows:lines.append(f"| {r['source']} | {r['outer_fold']} | {r['B0_auc']:.6f} | {r['source_auc']:.6f} | {r['delta_auc']:+.6f} |")
    lines += ['', '## 特征表和数据粒度', '',
        '| 来源 | 来源记录（全文件） | 主申请对应记录 | 有历史申请 | 无历史申请（保留） | 新增列 | 合计列 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for source in SOURCES:
        b=comparison[source]['build']
        lines.append(f"| {source} | {b['raw_rows']:,} | {b['retained_root_records']:,} | {b['source_applications']:,} | {b['source_missing_applications']:,} | {b['source_features']} | {b['combined_features']} |")
    lines += ['',
        '所有表均为 307,511 行，以原申请顺序对齐；键另存，预测列不含 TARGET、ID、折号或 stage2 评价覆盖标签。无历史申请的计数为 0，无法定义的连续统计保持缺失。来源内记录数等属于当前申请的来源统计，不读取冻结的评价分层文件。', '',
        '**previous_application：** 历史申请粒度。对数值做已知数、最小、最大、均值、样本标准差统计；类别做申请内众数、基数、缺失数、众数占比，另含固定状态计数/占比和同记录金额比值。16 个来源类别众数保留字符串，合并 B0 后共 32 个类别列。拒绝/取消申请不视为实际债务。365243 日期转缺失；计划日期始终以计划字段命名和解释。没有跨申请学习的类别映射或标签统计。', '',
        '**installments_payments：** 付款记录粒度，仅独立使用该表，不关联 previous_application 的业务值。主申请群体有 564,965 条额外记录重复版本化计划键；保留这些记录并统计重复程度，避免直接累加计划金额。实际付款未知记录 2,583 条保持未知。包含已观测付款日期与计划到期日之差、早付/迟付记录占比及同记录金额比值；这些量不代表整期结清、未偿余额或最终违约。新增 62 列均为数值，合并后沿用 B0 的 16 个类别列。', '',
        '两来源金额只取原报送值的记录分布和同记录比值，不做绝对金额总和或汇率换算。全部统计为申请内、全可用历史，不构建时间窗口、趋势或衰减。', '',
        '## 训练协议与复核', '',
        '沿用同一 stage2 外层 5 折、内层 3 折；15 次内层拟合只用 inner validation AUC 早停，patience=100，上限 2000。每个外层取三个 best_iteration 的中位数，在完整 outer_train 重训，再对 outer validation 评分。每套 20 次拟合，共 40 次。', '',
        'learning_rate=0.05、num_leaves=31、min_child_samples=50；其余参数逐项对照 B0 和既有 bureau 协议，未调参，class_weight/sample_weight 均不使用。类别词表仅从当前训练折 X 建立；验证折未知值映射为缺失。外层不提供 eval_set。', '',
        '来源构建检查包括全体申请保留、B0 值不变、逐列血缘、独立重算、手算样例、ID 数值不变性及非法输入拒绝。训练复核重新读取全部 40 组模型、词表、预测和早停日志，以 joblib 与原生文本模型分别重现预测和分数，检查中位轮数及 OOF 每申请恰好一次。', '',
        '| 来源 | 特征失败测试（均拒绝） | 训练前失败测试（均拒绝） | 已复核拟合 | 内层触及 2000 上限 |',
        '|---|---:|---:|---:|---:|']
    for source,c in comparison.items():lines.append(f"| {source} | {c['feature_failure_tests']} | {c['training_preflight_rejection_tests']} | 20 | {c['inner_fits_hitting_2000_cap']} |")
    lines += ['', '## 轮数选择', '', '| 来源 | 外层折 | 内层 1 | 内层 2 | 内层 3 | 中位数重训轮数 |', '|---|---:|---:|---:|---:|---:|']
    for r in round_rows:lines.append(f"| {r['source']} | {r['outer_fold']} | {r['inner_1_best_iteration']} | {r['inner_2_best_iteration']} | {r['inner_3_best_iteration']} | {r['outer_refit_rounds']} |")
    lines += ['', '## 结论边界', '']
    for source,c in comparison.items():
        lines.append(f"- {source} 相对 B0 的五折平均 ΔAUC 为 {c['delta_mean_auc_vs_B0']:+.6f}，{c['positive_delta_folds']}/5 折为正，单折范围 [{c['delta_auc_min']:+.6f}, {c['delta_auc_max']:+.6f}]。")
    lines += ['',
        '这些结果用于评价固定特征定义与固定学习器下的 H1 单来源增益。五折差值是描述性证据，不作为正式显著性检验。单独加入来源的增益不等同于完整模型减去该来源的条件贡献；本批未执行完整模型减来源实验。', '',
        '仍存在公开历史快照缺少真正生产时间戳、随机申请级划分无法证明跨时间或真实客户外推、以及后续反复参照同一外层分数选择方案所带来的乐观偏差。计划日期与实际事件已区分，但不能凭本数据证明所有业务字段均为严格 point-in-time 重建。', '',
        '本批不自动更换主基线，不合并来源，不执行 H2、H3、V3，也不训练全量部署模型。', '',
        '## 文件入口', '',
        '- [批次训练前登记](batch_pre_registration.json)',
        '- [汇总指标 CSV](model_comparison.csv)',
        '- [逐折配对 CSV](paired_outer_fold_comparison.csv)',
        '- [previous_application 特征清单](../../stage3/B0_plus_previous_application_v1/feature_catalog.csv)',
        '- [previous_application 逐列血缘](../../stage3/B0_plus_previous_application_v1/feature_lineage.json)',
        '- [previous_application 特征摘要](../../stage3/B0_plus_previous_application_v1/feature_summary.csv)',
        '- [previous_application 特征复核](../../stage3/B0_plus_previous_application_v1/verification.json)',
        '- [previous_application 训练复核](../B0_plus_previous_application_lightgbm_cpu_v1/verification.json)',
        '- [installments_payments 特征清单](../../stage3/B0_plus_installments_payments_v1/feature_catalog.csv)',
        '- [installments_payments 逐列血缘](../../stage3/B0_plus_installments_payments_v1/feature_lineage.json)',
        '- [installments_payments 特征摘要](../../stage3/B0_plus_installments_payments_v1/feature_summary.csv)',
        '- [installments_payments 特征复核](../../stage3/B0_plus_installments_payments_v1/verification.json)',
        '- [installments_payments 训练复核](../B0_plus_installments_payments_lightgbm_cpu_v1/verification.json)', '']
    report=OUT/'H1_batch2_report.md';report.write_text('\n'.join(lines),encoding='utf-8')
    links=re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8'))
    for link in links:assert (OUT/link).resolve().is_file(),link
    dump(OUT/'verification.json',{'status':'passed','experiments':checks,
        'total_new_real_data_fits_verified':40,'applications_per_variant':307511,
        'batch_registered_before_first_fit':True,'local_markdown_links_checked':len(links),
        'source_variant_promoted':False,'H2_H3_V3_executed':False})
    protected=[]
    for folder in [OUT]+[ROOT/f'experiments/B0_plus_{s}_lightgbm_cpu_v1' for s in SOURCES]+[ROOT/f'stage3/B0_plus_{s}_v1' for s in SOURCES]+[ROOT/'stage3/H1_batch2_tools']:
        protected.extend(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='delivery_manifest.json')
    dump(OUT/'delivery_manifest.json',{'artifacts':{str(p.relative_to(ROOT)):{'sha256':digest(p),'bytes':p.stat().st_size} for p in protected}})
    delivery=read(OUT/'delivery_manifest.json')
    for relative,entry in delivery['artifacts'].items():
        path=ROOT/relative
        assert path.stat().st_size==entry['bytes'] and digest(path)==entry['sha256'],relative
    assert read(OUT/'verification.json')['status']=='passed'
    assert read(OUT/'comparison.json')['source_variant_promoted'] is False
    assert read(OUT/'comparison.json')['sources']['previous_application']['positive_delta_folds']==5
    assert read(OUT/'comparison.json')['sources']['installments_payments']['positive_delta_folds']==5
    print(json.dumps({'status':'passed','comparison':rows,'local_links_verified':len(links),
        'delivery_hashes_read_back_and_verified':len(delivery['artifacts'])},ensure_ascii=False,indent=2))


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
