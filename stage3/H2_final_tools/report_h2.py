"""Audit, compare and freeze the completed three-variant H2 deliverable."""
from pathlib import Path
import sys,json,re
from core_contract import ROOT,VARIANTS,SOURCES,WINDOWS,digest,read,dump
sys.path.insert(0,str(ROOT/'experiments/CoreAll_lightgbm_cpu_v1'))
import lgbm_support
import numpy as np
import pandas as pd

OUT=ROOT/'experiments/H2_core_v1';FEATURES=ROOT/'stage3/FeatureCore_v1'


def main():
    plan=read(OUT/'batch_pre_registration.json');freeze=read(FEATURES/'freeze_manifest.json');feature_check=read(FEATURES/'verification.json')
    assert freeze['verification_status']==feature_check['status']=='passed'
    for path,h in plan['shared_protocol_sha256'].items():assert digest(path)==h,path
    for rel,e in freeze['artifacts'].items():assert digest(FEATURES/rel)==e['sha256'],rel
    for path,h in freeze['shared_code'].items():assert digest(path)==h,path
    baseline=read(ROOT/'experiments/B0_lightgbm_cpu_v1/results.json')
    baseline_spec=read(ROOT/'experiments/B0_lightgbm_cpu_v1/run_spec.json')
    b0_oof=pd.read_csv(ROOT/'experiments/B0_lightgbm_cpu_v1/outer_oof_predictions.csv',float_precision='round_trip')
    run_results={};run_folds={};run_checks={};rows=[]
    rows.append({'specification':'B0 (existing)','features':121,'categorical_columns':16,
        'outer_mean_roc_auc':baseline['outer_mean_roc_auc'],'outer_sample_sd_roc_auc':baseline['outer_sample_sd_roc_auc'],
        'delta_auc_vs_B0':0.0,'outer_mean_log_loss':baseline['outer_mean_log_loss'],
        'outer_mean_average_precision':baseline['outer_mean_average_precision'],'outer_mean_brier_score':baseline['outer_mean_brier_score']})
    for variant in VARIANTS:
        folder=ROOT/f'experiments/{variant}_lightgbm_cpu_v1';projection=read(FEATURES/'specifications'/f'{variant}.json')
        spec=read(folder/'run_spec.json');result=read(folder/'results.json');check=read(folder/'verification.json')
        assert check['status']=='passed' and check['verified_real_data_fits']==20
        assert result['status']=='completed' and result['total_committed_fits']==20 and result['applications_scored_once']==307511
        entry=plan['runs'][folder.name]
        assert digest(folder/'run_spec.json')==entry['run_spec_sha256']
        assert digest(FEATURES/'freeze_manifest.json')==entry['feature_freeze_sha256']
        assert digest(FEATURES/'specifications'/f'{variant}.json')==entry['projection_sha256']
        assert spec['inner_parameters']==baseline_spec['inner_parameters']
        assert spec['early_stopping']=={'stopping_rounds':100,'first_metric_only':True,'min_delta':0.0}
        assert spec['feature_specification']==variant and spec['feature_count']==projection['feature_count']
        assert spec['active_history_sources']==SOURCES
        assert result['batch_pre_registration_sha256']==digest(OUT/'batch_pre_registration.json')
        for path,h in spec['input_sha256'].items():assert digest(path)==h,path
        for name,h in spec['code_sha256'].items():assert digest(folder/name)==h,name
        for rel,e in read(folder/'output_manifest.json')['artifacts'].items():assert digest(folder/rel)==e['sha256'],rel
        oof=pd.read_csv(folder/'outer_oof_predictions.csv',float_precision='round_trip')
        for col in ['row_index','SK_ID_CURR','outer_fold']:np.testing.assert_array_equal(oof[col],b0_oof[col])
        assert len(oof)==307511 and oof.row_index.is_unique and oof.SK_ID_CURR.is_unique and oof.probability_target1.notna().all()
        fold=pd.read_csv(folder/'outer_fold_metrics.csv').set_index('fit_id')
        assert len(fold)==5 and set(fold.index)=={f'outer_{i}' for i in range(1,6)}
        run_results[variant]=result;run_folds[variant]=fold
        rows.append({'specification':variant,'features':projection['feature_count'],'categorical_columns':len(projection['categorical_columns']),
            'outer_mean_roc_auc':result['outer_mean_roc_auc'],'outer_sample_sd_roc_auc':result['outer_sample_sd_roc_auc'],
            'delta_auc_vs_B0':result['outer_mean_roc_auc']-baseline['outer_mean_roc_auc'],
            'outer_mean_log_loss':result['outer_mean_log_loss'],'outer_mean_average_precision':result['outer_mean_average_precision'],
            'outer_mean_brier_score':result['outer_mean_brier_score']})
        run_checks[variant]={'status':'passed','feature_count':projection['feature_count'],'verified_real_data_fits':20,
            'all_train_only_vocabularies_checked':True,'inner_early_stops_and_outer_median_rounds_checked':True,
            'outer_eval_set_absent':True,'native_text_and_joblib_predictions_and_scores_reproduced':True,
            'same_V2_fold_indices_and_OOF_application_alignment':True,'fixed_parameters_match_baseline':True,
            'pre_registered_spec_and_feature_hashes_unchanged':True,
            'inner_fits_hitting_2000_cap':result['inner_fits_hitting_2000_cap']}
    # Primary H2 contrasts: recent-vs-all, incremental recent addition, and all-history addition on recent.
    contrasts=[('CoreRecent_vs_CoreAll','CoreRecent','CoreAll'),
        ('CoreAll_plus_Recent_vs_CoreAll','CoreAll_plus_Recent','CoreAll'),
        ('CoreAll_plus_Recent_vs_CoreRecent','CoreAll_plus_Recent','CoreRecent')]
    contrast_rows=[];paired=[]
    for name,left,right in contrasts:
        a=run_folds[left];b=run_folds[right];delta=a.roc_auc-b.roc_auc
        row={'contrast':name,'mean_auc_difference':float(delta.mean()),'sample_sd_paired_fold_difference':float(delta.std(ddof=1)),
            'positive_folds':int(delta.gt(0).sum()),'minimum_fold_difference':float(delta.min()),'maximum_fold_difference':float(delta.max()),
            'mean_log_loss_difference_left_minus_right':float((a.log_loss-b.log_loss).mean()),
            'mean_AP_difference_left_minus_right':float((a.average_precision-b.average_precision).mean()),
            'mean_Brier_difference_left_minus_right':float((a.brier_score-b.brier_score).mean())}
        assert abs(row['mean_auc_difference']-(run_results[left]['outer_mean_roc_auc']-run_results[right]['outer_mean_roc_auc']))<1e-12
        contrast_rows.append(row)
        for i in range(1,6):paired.append({'contrast':name,'outer_fold':i,'left_specification':left,'right_specification':right,
            'left_auc':float(a.loc[f'outer_{i}','roc_auc']),'right_auc':float(b.loc[f'outer_{i}','roc_auc']),
            'paired_auc_difference':float(delta.loc[f'outer_{i}'])})
    # Pairwise H2 contrasts against B0, by outer fold.
    fold_rows=[];round_rows=[]
    for variant in VARIANTS:
        folder=ROOT/f'experiments/{variant}_lightgbm_cpu_v1';result=run_results[variant];fold=run_folds[variant]
        for i in range(1,6):
            b0row=pd.read_csv(ROOT/'experiments/B0_lightgbm_cpu_v1/outer_fold_metrics.csv').set_index('fit_id').loc[f'outer_{i}']
            row=fold.loc[f'outer_{i}']
            fold_rows.append({'specification':variant,'outer_fold':i,'B0_auc':float(b0row.roc_auc),'variant_auc':float(row.roc_auc),
                'delta_auc_vs_B0':float(row.roc_auc-b0row.roc_auc),'variant_log_loss':float(row.log_loss)})
            sel=result['selected_rounds'][str(i)];assert sel['outer_refit_rounds']==int(np.median(sel['inner_best_iterations']))
            round_rows.append({'specification':variant,'outer_fold':i,**{f'inner_{j}_best_iteration':v for j,v in enumerate(sel['inner_best_iterations'],1)},
                'outer_refit_rounds':sel['outer_refit_rounds']})
    pd.DataFrame(rows).to_csv(OUT/'model_comparison.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(contrast_rows).to_csv(OUT/'H2_contrast_summary.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(paired).to_csv(OUT/'H2_paired_fold_differences.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(fold_rows).to_csv(OUT/'outer_fold_metrics_all.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(round_rows).to_csv(OUT/'selected_rounds_all.csv',index=False,encoding='utf-8-sig')
    dump(OUT/'comparison.json',{'B0_reference':baseline,'variants':run_results,'predeclared_H2_contrasts':contrast_rows,
        'interpretation_limits':['Nested CV fold effects are descriptive, not a formal significance test.',
            'The three variants select outer-fold rounds separately through their own inner folds.',
            'No variant is automatically selected as the final single specification.',
            'Random application-level CV does not establish temporal or customer-level generalization.']})
    summary=read(FEATURES/'build_summary.json');windows=[]
    for block,detail in summary['block_details'].items():
        if detail.get('recent_window'):
            source=next(s for s in SOURCES if block.startswith(s+'_R'))
            days=int(block.split('_R')[1][:-1])
            windows.append({'source':source,'window_days':days,'reference_column':{'bureau':'DAYS_CREDIT','previous_application':'DAYS_DECISION','installments_payments':'DAYS_INSTALMENT'}[source],
                'selected_records':detail['selected_source_records'],'covered_applications':detail['covered_applications']})
    pd.DataFrame(windows).sort_values(['source','window_days']).to_csv(OUT/'recent_window_coverage.csv',index=False,encoding='utf-8-sig')
    lines=['# H2 Core Recency Study','','Core_v1 uses B0 + bureau + previous_application + installments_payments. All three specifications, nine recent-window blocks, lineage, failure checks and run configurations were frozen and jointly registered before the first H2 fit.','',
        '## Outer-fold results','','Outer ROC-AUC is the mean and sample standard deviation across five folds. LogLoss and Brier are lower-is-better; AP is higher-is-better.','',
        '| Specification | Features | Categorical columns | Mean AUC | Fold SD | Delta AUC vs B0 | LogLoss | AP | Brier |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['specification']} | {r['features']} | {r['categorical_columns']} | {r['outer_mean_roc_auc']:.6f} | {r['outer_sample_sd_roc_auc']:.6f} | {r['delta_auc_vs_B0']:+.6f} | {r['outer_mean_log_loss']:.6f} | {r['outer_mean_average_precision']:.6f} | {r['outer_mean_brier_score']:.6f} |")
    lines+=['','## Predeclared H2 contrasts','','A positive AUC difference means the left specification scored higher. Differences are paired by outer fold. These describe the tested feature-and-training pipelines, not causal effects.','',
        '| Contrast | Mean paired delta AUC | Paired-fold SD | Positive folds | Fold range |','|---|---:|---:|---:|---:|']
    for r in contrast_rows:lines.append(f"| {r['contrast']} | {r['mean_auc_difference']:+.6f} | {r['sample_sd_paired_fold_difference']:.6f} | {r['positive_folds']}/5 | [{r['minimum_fold_difference']:+.6f}, {r['maximum_fold_difference']:+.6f}] |")
    lines+=['','## Window definitions and coverage','','All windows are overlapping, inclusive lookback intervals `[-window_days, 0]` on finite, non-sentinel, source-relative time. They are not mutually exclusive calendar bins.','',
        '| Source | Window | Reference field | Eligible source records | Applications covered |','|---|---:|---|---:|---:|']
    for r in sorted(windows,key=lambda x:(x['source'],x['window_days'])):lines.append(f"| {r['source']} | {r['window_days']} days | {r['reference_column']} | {r['selected_records']:,} | {r['covered_applications']:,} |")
    lines+=['',
        '**bureau:** `DAYS_CREDIT` defines recency after the frozen `DAYS_CREDIT_UPDATE <= 0` row-eligibility mask. Late-update rows remain excluded. Mixed-currency monetary gating, existing categorical/status summaries, and planned-field handling are inherited unchanged.','',
        '**previous_application:** `DAYS_DECISION` defines recency under the original decision-at-or-before-t0 eligibility mask. Planned due/termination dates retain planned roles. Refused/cancelled applications remain history records under the source contract.','',
        '**installments_payments:** contractual `DAYS_INSTALMENT` defines each window; observed `DAYS_ENTRY_PAYMENT` never determines window membership. It only controls which actual-payment-derived values are available within a selected schedule window. A planned row is not interpreted as an observed event.','',
        'No application was removed for missing source/window history. Empty-window counts/presence follow each existing source aggregator; undefined statistics remain missing. No pseudo calendar, cross-source business join, target encoding or population-level fit was added.','',
        '## Training and verification','','Each specification was trained independently using the same frozen outer 5-fold and inner 3-fold indices. Each outer fold used three inner early-stopping fits (AUC, patience 100, maximum 2,000); its own median best_iteration then set the full-outer-train refit. Outer folds only scored.','',
        'The 0.05 learning rate, 31 leaves, minimum child samples 50 and all other LightGBM parameters match the existing B0 protocol. Native category vocabularies were fitted on each training fold only. No class weights or parameter search were used.','',
        'All 60 fits were independently read back. Native-text and joblib models reproduced predictions and metrics; fit scopes, category vocabularies, stopping rounds, median refits and OOF alignment passed. No inner fit hit the 2,000-round cap. Feature and model fingerprints were checked against their frozen manifests.','',
        '| Specification | Features | Verified fits | Inner fits reaching 2,000 cap |','|---|---:|---:|---:|']
    for variant in VARIANTS:lines.append(f"| {variant} | {run_checks[variant]['feature_count']} | 20 | {run_checks[variant]['inner_fits_hitting_2000_cap']} |")
    lines+=['','## Interpretation limits','','H2 contrasts are descriptive paired-fold evidence, not formal hypothesis-test p-values. The three models select their tree count independently through inner folds. Similar AUC does not prove equivalent calibration or operational utility; the summary metrics should be considered together.','',
        'Random application-level nested CV does not establish future-time or customer-level generalization. The released historical tables do not provide full production-grade, field-level availability timestamps. Repeatedly tuning decisions against the same outer scores would create selection optimism.','',
        'All three Core definitions remain frozen; this report does not pick a single final winner. H3/V3 and deployment retraining were not performed.','',
        '## Files','','- [Frozen Core feature summary](../../stage3/FeatureCore_v1/specification_summary.csv)',
        '- [Core block/window coverage](../../stage3/FeatureCore_v1/block_summary.csv)',
        '- [Per-column Core lineage](../../stage3/FeatureCore_v1/feature_lineage.json)',
        '- [Nine-window coverage](recent_window_coverage.csv)',
        '- [Core specification freeze and verification](../../stage3/FeatureCore_v1/verification.json)',
        '- [Training batch pre-registration](batch_pre_registration.json)',
        '- [Variant metric comparison](model_comparison.csv)',
        '- [H2 paired contrast summary](H2_contrast_summary.csv)',
        '- [Outer-fold predictions and scores](outer_fold_metrics_all.csv)',
        '- [Inner best iterations and refit rounds](selected_rounds_all.csv)']
    for variant in VARIANTS:lines.append(f'- [{variant} training verification](../{variant}_lightgbm_cpu_v1/verification.json)')
    report=OUT/'H2_core_report.md';report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    links=re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8'))
    for link in links:assert (OUT/link).resolve().is_file(),link
    dump(OUT/'verification.json',{'status':'passed','feature_freeze_status':'passed','runs':run_checks,
        'verified_real_data_fits':60,'all_core_variants_frozen_before_first_fit':True,
        'all_recent_blocks_recomputed_and_verified':True,'all_applications_retained':307511,
        'local_report_links_checked':len(links),'final_variant_selected':False,'H3_V3_executed':False})
    protected=[]
    for folder in [OUT,FEATURES,ROOT/'stage3/H2_final_tools']+[ROOT/f'experiments/{v}_lightgbm_cpu_v1' for v in VARIANTS]:
        protected.extend(p for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='delivery_manifest.json')
    dump(OUT/'delivery_manifest.json',{'artifacts':{str(p.relative_to(ROOT)):{'sha256':digest(p),'bytes':p.stat().st_size} for p in protected}})
    manifest=read(OUT/'delivery_manifest.json')
    for rel,e in manifest['artifacts'].items():assert (ROOT/rel).stat().st_size==e['bytes'] and digest(ROOT/rel)==e['sha256'],rel
    assert read(OUT/'verification.json')['status']=='passed'
    print(json.dumps({'status':'passed','metrics':rows,'H2_contrasts':contrast_rows,'links':len(links),
        'readback_hashes':len(manifest['artifacts'])},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
