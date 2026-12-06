"""Freeze both full run specifications, package locks and the ensemble decision rule."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import sys,platform
from support import *
import catboost,xgboost,lightgbm,sklearn,scipy


def main():
    path=BATCH/'batch_pre_registration.json'
    recovery=(BATCH/'memory_lifecycle_recovery.json').exists()
    if path.exists() and not recovery:raise RuntimeError('Comparison batch already frozen; inspect before retry')
    if recovery:
        assert read(BATCH/'memory_lifecycle_recovery.json')['status']=='passed'
        for folder in RUNS.values():assert not list((folder/'fit_audits').glob('*.json')) and not (folder/'results.json').exists()
    config=read(BATCH/'frozen_model_configuration.json');assert read(BATCH/'preflight_checks.json')['status']=='passed'
    assert read(BATCH/'feature_reverification.json')['status']=='passed' and read(BATCH/'lightgbm_reuse_verification.json')['status']=='passed'
    assert catboost.__version__==config['catboost']['version'] and xgboost.__version__==config['xgboost']['version']
    tool=Path(__file__).resolve().parent
    code_files=[tool/name for name in ['support.py','engine.py','train_models.py','verify_models.py','preflight.py','verify_inputs.py','freeze_features.py','freeze_config.py',Path(__file__).name]]
    for file in code_files:compile(file.read_text(encoding='utf-8'),str(file),'exec')
    final_manifest=read(FINAL/'freeze_manifest.json');verify_files(final_manifest,FINAL)
    frozen=[FINAL/'freeze_manifest.json',BATCH/'frozen_model_configuration.json',BATCH/'H2_closure.json',BATCH/'H2_descriptive_intervals.csv',
        BATCH/'preflight_checks.json',BATCH/'feature_reverification.json',BATCH/'lightgbm_reuse_verification.json',
        ROOT/'.runtime/model_compare_dependency_lock.json',ROOT/'.runtime/model_compare_package_metadata.json',
        ROOT/'stage2/nested_fold_indices.npz',ROOT/'stage2/protocol_guards.py',
        ROOT/'data/raw/application_train.csv']
    frozen.extend(FINAL/rel for rel in final_manifest['artifacts'])
    if recovery:frozen.append(BATCH/'memory_lifecycle_recovery.json')
    native_recovery=(BATCH/'native_pool_api_recovery.json').exists()
    if native_recovery:
        assert read(BATCH/'native_pool_api_recovery.json')['status']=='passed'
        frozen.append(BATCH/'native_pool_api_recovery.json')
    replay=read(BATCH/'lightgbm_reuse_verification.json');frozen.extend(Path(p) for p in replay['references_sha256'])
    plan={'frozen_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'project_date':'2026-11-17',
        'all_parameters_budgets_and_only_equal_probability_ensemble_frozen_before_new_real_data_fits':True,
        'frozen_model_configuration_sha256':digest(BATCH/'frozen_model_configuration.json'),
        'new_real_data_fits':40,'reused_LightGBM_fits':20,'features':1517,'categorical_columns':92,
        'outer_folds':5,'inner_folds':3,'H2_closure_is_retrospective':True,'no_feature_selection':True,
        'new_runs':{},'frozen_inputs_sha256':{str(p):digest(p) for p in frozen},'code_sha256':{str(p):digest(p) for p in code_files},
        'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,
            'sklearn':sklearn.__version__,'lightgbm':lightgbm.__version__,'catboost':catboost.__version__,'xgboost':xgboost.__version__},
        'quantization_resource_note':'CatBoost Pool.quantize has no public thread_count argument in 1.2.10: own-process CPU affinity is limited to two logical CPUs during quantization, then restored. Native model fits use exactly two threads.',
        'no_weight_search_feature_selection_H3_V3_or_deployment_refit':True}
    for kind,folder in RUNS.items():
        if folder.exists():
            if not recovery:raise RuntimeError('Model directory already exists: '+str(folder))
        else:folder.mkdir()
        run={'learner':kind,'version':config[kind]['version'],'feature_specification':config['feature_specification'],'features':1517,'categorical_columns':92,
            'feature_freeze_sha256':digest(FINAL/'freeze_manifest.json'),'parameter_configuration':config[kind],'budget':config['budget'],
            'selection_metric':'inner_validation ROC-AUC only','outer_labels':'scoring only; never passed to feature preprocessing or fit',
            'same_V2_indices_sha256':digest(ROOT/'stage2/nested_fold_indices.npz'),'class_weight':None,'sample_weight':None,
            'code_sha256':plan['code_sha256'],'frozen_model_configuration_sha256':plan['frozen_model_configuration_sha256']}
        dump(folder/'run_spec.json',run);plan['new_runs'][kind]={'directory':str(folder),'run_spec_sha256':digest(folder/'run_spec.json')}
    if recovery:plan['memory_only_recovery']=read(BATCH/'memory_lifecycle_recovery.json')
    if native_recovery:plan['native_pool_api_recovery']=read(BATCH/'native_pool_api_recovery.json')
    dump(path,plan);validate_batch()
    print({'status':'batch_frozen_before_real_data_fits','new_fits':40,'reused_fits':20,'sha256':digest(path)},flush=True)


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
