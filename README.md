# 关系型信贷风险建模

以 Home Credit Default Risk 为研究对象，在贷款申请提交时预测还款困难风险。对比当前申请快照、关系历史聚合和近期窗口对分层验证结果的增量。

## 实现

- 从外部征信、历史借贷申请、信用卡月快照和还款记录等来源构造申请级特征。对可观察时间、月份边界、异常日期和无历史申请分别建模。
- 使用统一外层五折和内层早停做单来源增加、删表、时间窗口与模型对照。最终方案组合 LightGBM、CatBoost、XGBoost 的等权预测概率。
- 按历史来源覆盖情况检查误差，并保留折外指标复算及归因分析入口。

## 查看方式

| 文件 | 内容 |
| --- | --- |
| [历史字段时间规则](stage2/feature_time_rules.json) · [协议构建](stage2/build_stage2.py) | 可观察时间、验证划分和输入约束 |
| [近期窗口和特征构建](stage3/H2_final_tools/build_core.py) | 聚合三类核心来源的长期和近期特征 |
| [模型比较训练](stage3/Model_comparison_tools/train_models.py) | 嵌套训练、参数与预测审计 |
| [分析 Notebook](credit_risk_experiment_review.ipynb) · [复算入口](scripts/reproduce.py) | 已有实验指标、分组诊断和结果对照 |

训练参数可在 [逻辑回归](configs/experiments/B0_logistic_l2_cpu_v1.json)、[CatBoost](configs/experiments/CoreAllRecent_catboost_cpu_v1.json) 和 [XGBoost](configs/experiments/CoreAllRecent_xgboost_cpu_v1.json) 配置快照中核对。

查看 [依赖清单](requirements.txt) 和 [原始文件指纹](data/expected_raw_files.json)。有输入访问权限时，将对应 CSV 放入 `data/raw/`。历史 Notebook、复算和训练入口依赖原始归档中的折划分、特征清单、评估产物及权重。本包适合审阅实现和协议；原版环境的历史证据保存在内部归档。
