"""Seal learner parameters, compute budget and the sole ensemble rule before fitting."""
from datetime import datetime
from zoneinfo import ZoneInfo
from support import ROOT,BATCH,FINAL,RUNS,digest,dump,read


def main():
    path=BATCH/'frozen_model_configuration.json'
    if path.exists():raise RuntimeError('Comparison configuration already sealed; inspect before retry')
    packages=read(ROOT/'.runtime/model_compare_package_metadata.json')
    config={'frozen_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'project_date':'2026-11-17',
        'feature_specification':'FinalFeatures_CoreAllRecent_v1','features':1517,'categorical_columns':92,
        'feature_freeze_sha256':digest(FINAL/'freeze_manifest.json'),'feature_selection_performed':False,
        'primary_score':'mean of five outer ROC-AUCs; pooled OOF is a separate descriptive metric',
        'only_ensemble':{'probability_average':{'lightgbm':1/3,'catboost':1/3,'xgboost':1/3},
            'reference_single_model':'single learner with largest mean outer AUC, chosen globally, not separately per fold',
            'reference_tie_priority':['lightgbm','catboost','xgboost'],'minimum_mean_auc_gain':.0005,
            'minimum_strictly_positive_paired_outer_folds':4,'all_conditions_required':True,
            'no_weight_search_rank_averaging_stacking_calibration_or_subset_ensembles':True},
        'budget':{'new_real_data_learners':2,'configurations_per_learner':1,'inner_fits_per_learner':15,'outer_refits_per_learner':5,
            'max_inner_iterations':2000,'early_stopping_patience':100,'min_delta':0.,'outer_rounds':'median of three inner best_iteration counts, within 1..2000',
            'max_total_iterations_per_learner_including_refits':40000,'threads_per_fit':2,'parallel_fits':1,'device':'CPU',
            'wall_time_truncation':'none; do not change a configuration or truncate tree selection in response to outer scores',
            'LightGBM':'reuse the existing validated 20 fits, zero new training fits'},
        'catboost':{'version':packages['catboost']['version'],'parameters':{
            'loss_function':'Logloss','eval_metric':'AUC','learning_rate':.05,'depth':6,'l2_leaf_reg':3.,
            'bootstrap_type':'No','random_strength':1.,'rsm':1.,'boosting_type':'Plain','boost_from_average':True,
            'leaf_estimation_method':'Newton','leaf_estimation_iterations':10,'border_count':128,'feature_border_type':'GreedyLogSum','nan_mode':'Min',
            'one_hot_max_size':4,'max_ctr_complexity':1,'counter_calc_method':'SkipTest','has_time':False,
            'auto_class_weights':'None','task_type':'CPU','thread_count':2,'random_seed':20261114,
            'allow_writing_files':False,'logging_level':'Silent','used_ram_limit':'4gb'},
            'iterations':'2000 for inner fit; own median for outer fit','inner_fit':{'early_stopping_rounds':100,'use_best_model':True},
            'outer_fit':{'eval_set':None,'use_best_model':False,'early_stopping':False},
            'category_mapping':'sorted nonmissing vocabulary from current training X only; known levels become v_<code>; missing/unseen share a reserved string token',
            'supervised_native_category_statistics':'CatBoost may use training labels internally; validation labels never form category statistics. Counter calculation SkipTest.',
            'numeric_quantization':'fit borders on the current training Pool only; validation/prediction Pool uses the saved training borders'},
        'xgboost':{'version':packages['xgboost']['version'],'parameters':{
            'objective':'binary:logistic','eval_metric':'auc','tree_method':'hist','device':'cpu','eta':.05,'max_depth':6,
            'min_child_weight':5.,'reg_lambda':1.,'reg_alpha':0.,'gamma':0.,'subsample':1.,'colsample_bytree':1.,
            'grow_policy':'depthwise','max_bin':256,'max_cat_to_onehot':4,'max_cat_threshold':64,'scale_pos_weight':1.,
            'base_score':.5,'seed':20261114,'nthread':2,'verbosity':0,'validate_parameters':True,'num_parallel_tree':1},
            'enable_categorical':True,'inner_callback':{'rounds':100,'metric_name':'auc','data_name':'inner_validation','maximize':True,'save_best':True,'min_delta':0.},
            'num_boost_round':'2000 for inner; own median for outer','category_mapping':'pandas categoricals with current-training-only vocabulary; unknown/missing -> code -1',
            'numeric_quantization':'training QuantileDMatrix constructs cuts; validation QuantileDMatrix explicitly references it'},
        'preprocessing_fit_scope':'current training subset only; no validation-label feature construction, screening or mapping',
        'sample_weight':None,'parameter_search':False,'capacity_matching_control':False,'trend_separately_tested':False,
        'recommendation_limit':'The specified recommendation rule reuses the same outer folds; it is not an untouched-test estimate of the selected learner.',
        'H3_V3_executed':False}
    dump(path,config)
    print({'status':'configuration_sealed_before_new_fits','sha256':digest(path)})


if __name__=='__main__':main()
