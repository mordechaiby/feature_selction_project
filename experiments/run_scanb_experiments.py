#!/usr/bin/env python3
"""
SCANB Dataset Feature Selection Experiments

This script runs comprehensive feature selection experiments on the SCANB genomic dataset:
1. Individual feature selection methods
2. Pairwise feature selection combinations  
3. Multi-method feature selection pipelines

For both classification (ER) and regression (Lympho) tasks.

Features timeout handling to prevent long-running experiments from hanging.
"""

import os
import pandas as pd
import numpy as np
from itertools import combinations
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from src.experiment_management import ExperimentManager

# Experiment timeouts (in seconds)
INDIVIDUAL_TIMEOUT = 900    # 15 minutes
PAIRWISE_TIMEOUT = 900     # 30 minutes  
MULTI_METHOD_TIMEOUT = 900 # 60 minutes

def get_selector_config(method_key, task_type):
    """Get selector configuration based on method and task type."""
    base_configs = {
        'variance_threshold': {
            'selector': 'VarianceThresholdSelector',
            'params': {'threshold': 0.01}
        },
        'anova': {
            'selector': 'ANOVASelector',
            'params': {'k': 100, 'mode': 'classification' if task_type == 'classification' else 'regression'}
        },
        'mutual_info': {
            'selector': 'MutualInfoSelector',
            'params': {'k': 100, 'mode': 'classification' if task_type == 'classification' else 'regression'}
        },
        'lasso': {
            'selector': 'LassoSelector',
            'params': {'alpha': 0.01, 'mode': 'classification' if task_type == 'classification' else 'regression'}
        },
        'rfe': {
            'selector': 'RFESelector',
            'params': {'n_features_to_select': 100, 'mode': 'classification' if task_type == 'classification' else 'regression'}
        }
    }
    
    return base_configs.get(method_key, {})


def load_scanb_data():
    """Load and prepare SCANB dataset."""
    print("Loading SCANB dataset...")
    
    # Load data
    data_path = os.path.join('data', 'SCANB.csv')
    label_path = os.path.join('data', 'sampleinfo_SCANB_t.csv')
    
    if not os.path.exists(data_path) or not os.path.exists(label_path):
        raise FileNotFoundError(f"SCANB data files not found. Please ensure {data_path} and {label_path} exist.")
    
    df = pd.read_csv(data_path, index_col=0)
    df_label = pd.read_csv(label_path, index_col=0)
    
    # Prepare Data
    df_t = df.T
    df_t.reset_index(inplace=True, names=['samplename'])
    joined_df = pd.merge(df_t, df_label[['samplename', 'ER', 'Lympho']], on='samplename', how='inner')
    joined_df = joined_df.set_index('samplename', drop=True).rename_axis(None)
    
    # Prepare targets
    y_er = joined_df['ER']  # Classification target
    y_lympho = joined_df['Lympho']  # Regression target
    X = joined_df.drop(columns=['ER', 'Lympho'])
    
    print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"ER classification target: {y_er.nunique()} unique values")
    print(f"Lympho regression target: {y_lympho.dtype} type")
    
    return X, y_er, y_lympho


def get_feature_selection_methods():
    """Define feature selection methods to test."""
    # Define feature selection methods
    methods = ['variance_threshold', 'anova', 'mutual_info', 'lasso', 'rfe']
    
    method_descriptions = {
        'variance_threshold': {'name': 'Variance Threshold Selection'},
        'anova': {'name': 'ANOVA F-test Selection'},
        'mutual_info': {'name': 'Mutual Information Selection'},
        'lasso': {'name': 'Lasso Regularization Selection'},
        'rfe': {'name': 'Recursive Feature Elimination'}
    }
    
    return methods, method_descriptions


def run_individual_experiments(manager, X, y_er, y_lympho, methods, method_descriptions):
    """Run individual feature selection method experiments."""
    print("\n" + "="*80)
    print("PHASE 1: INDIVIDUAL FEATURE SELECTION METHODS")
    print("="*80)
    
    individual_results = []
    
    # Individual experiments on ER (Classification)
    for method_key in methods:
        method_info = method_descriptions[method_key]
        exp_id = f"individual_{method_key}_er_classification"
        
        # Get dynamic selector config
        selector_config = get_selector_config(method_key, 'classification')
        
        experiment_config = {
            'experiment_id': exp_id,
            'name': f"{method_info['name']} - ER Classification",
            'description': f"Individual {method_info['name']} feature selection on ER classification task",
            'pipeline_config': {
                'steps': [selector_config]
            },
            'model_config': {
                'model': 'LogisticRegression',
                'params': {'random_state': 42}
            },
            'dataset_config': {
                'name': 'SCANB_ER',
                'samples': X.shape[0],
                'features': X.shape[1],
                'task': 'classification'
            },
            'evaluation_config': {
                'metrics': ['accuracy', 'precision', 'recall', 'f1'],
                'cross_validation': {'cv': 5, 'scoring': 'accuracy'}
            },
            'baseline_config': {
                'model': 'LogisticRegression',
                'params': {'random_state': 42}
            },
            'expected_improvement': 2.0,
            'tags': ['individual', 'classification', 'ER', method_key]
        }
        
        try:
            setup = manager.create_experiment(**experiment_config)
            results = manager.run_experiment(exp_id, X, y_er, timeout=INDIVIDUAL_TIMEOUT)
            
            # Generate reports
            manager.generate_experiment_report(exp_id, format='html')
            manager.generate_experiment_report(exp_id, format='markdown')
            manager.update_project_status(exp_id)
            
            individual_results.append({
                'method': method_key,
                'task': 'classification',
                'target': 'ER',
                'results': results
            })
            
            print(f"✅ {method_info['name']} - ER Classification: "
                  f"{'SUCCESS' if results.success else 'FAILED'}")
            
        except Exception as e:
            print(f"❌ {method_info['name']} - ER Classification: ERROR - {str(e)}")
            individual_results.append({
                'method': method_key,
                'task': 'classification',
                'target': 'ER',
                'results': None,
                'error': str(e)
            })
    
    # Individual experiments on Lympho (Regression)
    for method_key in methods:
        method_info = method_descriptions[method_key]
        exp_id = f"individual_{method_key}_lympho_regression"
        
        # Get dynamic selector config
        selector_config = get_selector_config(method_key, 'regression')
        
        experiment_config = {
            'experiment_id': exp_id,
            'name': f"{method_info['name']} - Lympho Regression",
            'description': f"Individual {method_info['name']} feature selection on Lympho regression task",
            'pipeline_config': {
                'steps': [selector_config]
            },
            'model_config': {
                'model': 'LinearRegression',
                'params': {}
            },
            'dataset_config': {
                'name': 'SCANB_Lympho',
                'samples': X.shape[0],
                'features': X.shape[1],
                'task': 'regression'
            },
            'evaluation_config': {
                'metrics': ['mse', 'mae', 'r2'],
                'cross_validation': {'cv': 5, 'scoring': 'neg_mean_squared_error'}
            },
            'baseline_config': {
                'model': 'LinearRegression',
                'params': {}
            },
            'expected_improvement': 2.0,
            'tags': ['individual', 'regression', 'Lympho', method_key]
        }
        
        try:
            setup = manager.create_experiment(**experiment_config)
            results = manager.run_experiment(exp_id, X, y_lympho, timeout=INDIVIDUAL_TIMEOUT)
            
            # Generate reports
            manager.generate_experiment_report(exp_id, format='html')
            manager.generate_experiment_report(exp_id, format='markdown')
            manager.update_project_status(exp_id)
            
            individual_results.append({
                'method': method_key,
                'task': 'regression',
                'target': 'Lympho',
                'results': results
            })
            
            print(f"✅ {method_info['name']} - Lympho Regression: "
                  f"{'SUCCESS' if results.success else 'FAILED'}")
            
        except Exception as e:
            print(f"❌ {method_info['name']} - Lympho Regression: ERROR - {str(e)}")
            individual_results.append({
                'method': method_key,
                'task': 'regression',
                'target': 'Lympho',
                'results': None,
                'error': str(e)
            })
    
    return individual_results


def run_pairwise_experiments(manager, X, y_er, y_lympho, methods, method_descriptions):
    """Run pairwise feature selection experiments."""
    print("\n" + "="*80)
    print("PHASE 2: PAIRWISE FEATURE SELECTION COMBINATIONS")
    print("="*80)
    
    pairwise_results = []
    method_keys = list(methods)
    
    for method1, method2 in combinations(method_keys, 2):
        method1_info = method_descriptions[method1]
        method2_info = method_descriptions[method2]
        
        # ER Classification experiments
        exp_id = f"pairwise_{method1}_{method2}_er_classification"
        print(f"\nRunning {method1_info['name']} + {method2_info['name']} on ER Classification...")
        
        # Get dynamic selector configs
        selector1_config = get_selector_config(method1, 'classification')
        selector2_config = get_selector_config(method2, 'classification')
        
        experiment_config = {
            'experiment_id': exp_id,
            'name': f"{method1_info['name']} + {method2_info['name']} - ER Classification",
            'description': f"Combined {method1_info['name']} and {method2_info['name']} for ER classification",
            'pipeline_config': {
                'steps': [selector1_config, selector2_config]
            },
            'model_config': {
                'model': 'LogisticRegression',
                'params': {'random_state': 42}
            },
            'dataset_config': {
                'name': 'SCANB_ER_Combined',
                'samples': X.shape[0],
                'features': X.shape[1],
                'task': 'classification'
            },
            'evaluation_config': {
                'metrics': ['accuracy', 'precision', 'recall', 'f1'],
                'cross_validation': {'cv': 5, 'scoring': 'accuracy'}
            },
            'baseline_config': {
                'model': 'LogisticRegression',
                'params': {'random_state': 42}
            },
            'expected_improvement': 2.0,
            'tags': ['pairwise', 'classification', 'ER', method1, method2]
        }
        
        try:
            setup = manager.create_experiment(**experiment_config)
            results = manager.run_experiment(exp_id, X, y_er, timeout=PAIRWISE_TIMEOUT)
            
            # Generate reports
            manager.generate_experiment_report(exp_id, format='html')
            manager.generate_experiment_report(exp_id, format='markdown')
            manager.update_project_status(exp_id)
            
            pairwise_results.append({
                'methods': [method1, method2],
                'task': 'classification',
                'target': 'ER',
                'results': results
            })
            
            print(f"✅ {method1} + {method2} - ER Classification: "
                  f"{'SUCCESS' if results.success else 'FAILED'}")
            
        except Exception as e:
            print(f"❌ {method1} + {method2} - ER Classification: ERROR - {str(e)}")
            pairwise_results.append({
                'methods': [method1, method2],
                'task': 'classification',
                'target': 'ER',
                'results': None,
                'error': str(e)
            })
        
        # Lympho Regression experiments
        exp_id = f"pairwise_{method1}_{method2}_lympho_regression"
        print(f"Running {method1_info['name']} + {method2_info['name']} on Lympho Regression...")
        
        # Get dynamic selector configs for regression
        selector1_config = get_selector_config(method1, 'regression')
        selector2_config = get_selector_config(method2, 'regression')
        
        experiment_config = {
            'experiment_id': exp_id,
            'name': f"{method1_info['name']} + {method2_info['name']} - Lympho Regression",
            'description': f"Combined {method1_info['name']} and {method2_info['name']} for Lympho regression",
            'pipeline_config': {
                'steps': [selector1_config, selector2_config]
            },
            'model_config': {
                'model': 'LinearRegression',
                'params': {}
            },
            'dataset_config': {
                'name': 'SCANB_Lympho_Combined',
                'samples': X.shape[0],
                'features': X.shape[1],
                'task': 'regression'
            },
            'evaluation_config': {
                'metrics': ['mse', 'mae', 'r2'],
                'cross_validation': {'cv': 5, 'scoring': 'neg_mean_squared_error'}
            },
            'baseline_config': {
                'model': 'LinearRegression',
                'params': {}
            },
            'expected_improvement': 2.0,
            'tags': ['pairwise', 'regression', 'Lympho', method1, method2]
        }
        
        try:
            setup = manager.create_experiment(**experiment_config)
            results = manager.run_experiment(exp_id, X, y_lympho, timeout=PAIRWISE_TIMEOUT)
            
            # Generate reports
            manager.generate_experiment_report(exp_id, format='html')
            manager.generate_experiment_report(exp_id, format='markdown')
            manager.update_project_status(exp_id)
            
            pairwise_results.append({
                'methods': [method1, method2],
                'task': 'regression',
                'target': 'Lympho',
                'results': results
            })
            
            print(f"✅ {method1} + {method2} - Lympho Regression: "
                  f"{'SUCCESS' if results.success else 'FAILED'}")
            
        except Exception as e:
            print(f"❌ {method1} + {method2} - Lympho Regression: ERROR - {str(e)}")
            pairwise_results.append({
                'methods': [method1, method2],
                'task': 'regression',
                'target': 'Lympho',
                'results': None,
                'error': str(e)
            })
    
    return pairwise_results


def run_multi_method_experiments(manager, X, y_er, y_lympho, methods, method_descriptions):
    """Run multi-method feature selection experiments."""
    print("\n" + "="*80)
    print("PHASE 3: MULTI-METHOD FEATURE SELECTION PIPELINES")
    print("="*80)
    
    multi_method_results = []
    method_keys = list(methods)
    
    # Define multi-method combinations
    multi_method_combinations = [
        ['variance_threshold', 'anova', 'lasso'],  # 3-method pipeline 1
        ['variance_threshold', 'mutual_info', 'rfe'],  # 3-method pipeline 2
        ['anova', 'lasso', 'rfe'],  # 3-method pipeline 3
        ['variance_threshold', 'anova', 'mutual_info', 'lasso'],  # 4-method pipeline 4
        ['variance_threshold', 'anova', 'lasso', 'rfe'],  # 4-method pipeline 5
        ['variance_threshold', 'anova', 'mutual_info', 'lasso', 'rfe']  # 5-method pipeline 6
    ]
    
    for i, method_combination in enumerate(multi_method_combinations, 1):
        # Filter out methods that don't exist
        valid_methods = [m for m in method_combination if m in methods]
        if len(valid_methods) < 2:
            continue
        
        method_names = [method_descriptions[m]['name'] for m in valid_methods]
        pipeline_name = f"{len(valid_methods)}-Method Pipeline {i}"
        
        # ER Classification experiments
        exp_id = f"multi_method_{len(valid_methods)}_{i}_er_classification"
        print(f"\nRunning {pipeline_name} on ER Classification...")
        print(f"Methods: {' + '.join(method_names)}")
        
        # Get dynamic selector configs
        selector_configs = [get_selector_config(method, 'classification') for method in valid_methods]
        
        experiment_config = {
            'experiment_id': exp_id,
            'name': f"{pipeline_name} - ER Classification",
            'description': f"Multi-method pipeline with {', '.join(method_names)} for ER classification",
            'pipeline_config': {
                'steps': selector_configs
            },
            'model_config': {
                'model': 'LogisticRegression',
                'params': {'random_state': 42}
            },
            'dataset_config': {
                'name': 'SCANB_ER_MultiMethod',
                'samples': X.shape[0],
                'features': X.shape[1],
                'task': 'classification'
            },
            'evaluation_config': {
                'metrics': ['accuracy', 'precision', 'recall', 'f1'],
                'cross_validation': {'cv': 5, 'scoring': 'accuracy'}
            },
            'baseline_config': {
                'model': 'LogisticRegression',
                'params': {'random_state': 42}
            },
            'expected_improvement': 2.0,
            'tags': ['multi_method', 'classification', 'ER', *valid_methods]
        }
        
        try:
            setup = manager.create_experiment(**experiment_config)
            results = manager.run_experiment(exp_id, X, y_er, timeout=MULTI_METHOD_TIMEOUT)
            
            # Generate reports
            manager.generate_experiment_report(exp_id, format='html')
            manager.generate_experiment_report(exp_id, format='markdown')
            manager.update_project_status(exp_id)
            
            multi_method_results.append({
                'methods': valid_methods,
                'task': 'classification',
                'target': 'ER',
                'results': results
            })
            
            print(f"✅ {pipeline_name} - ER Classification: "
                  f"{'SUCCESS' if results.success else 'FAILED'}")
            
        except Exception as e:
            print(f"❌ {pipeline_name} - ER Classification: ERROR - {str(e)}")
            multi_method_results.append({
                'methods': valid_methods,
                'task': 'classification',
                'target': 'ER',
                'results': None,
                'error': str(e)
            })
        
        # Lympho Regression experiments
        exp_id = f"multi_method_{len(valid_methods)}_{i}_lympho_regression"
        print(f"Running {pipeline_name} on Lympho Regression...")
        
        # Get dynamic selector configs for regression
        selector_configs = [get_selector_config(method, 'regression') for method in valid_methods]
        
        experiment_config = {
            'experiment_id': exp_id,
            'name': f"{pipeline_name} - Lympho Regression",
            'description': f"Multi-method pipeline with {', '.join(method_names)} for Lympho regression",
            'pipeline_config': {
                'steps': selector_configs
            },
            'model_config': {
                'model': 'LinearRegression',
                'params': {}
            },
            'dataset_config': {
                'name': 'SCANB_Lympho_MultiMethod',
                'samples': X.shape[0],
                'features': X.shape[1],
                'task': 'regression'
            },
            'evaluation_config': {
                'metrics': ['mse', 'mae', 'r2'],
                'cross_validation': {'cv': 5, 'scoring': 'neg_mean_squared_error'}
            },
            'baseline_config': {
                'model': 'LinearRegression',
                'params': {}
            },
            'expected_improvement': 2.0,
            'tags': ['multi_method', 'regression', 'Lympho', *valid_methods]
        }
        
        try:
            setup = manager.create_experiment(**experiment_config)
            results = manager.run_experiment(exp_id, X, y_lympho, timeout=MULTI_METHOD_TIMEOUT)
            
            # Generate reports
            manager.generate_experiment_report(exp_id, format='html')
            manager.generate_experiment_report(exp_id, format='markdown')
            manager.update_project_status(exp_id)
            
            multi_method_results.append({
                'methods': valid_methods,
                'task': 'regression',
                'target': 'Lympho',
                'results': results
            })
            
            print(f"✅ {pipeline_name} - Lympho Regression: "
                  f"{'SUCCESS' if results.success else 'FAILED'}")
            
        except Exception as e:
            print(f"❌ {pipeline_name} - Lympho Regression: ERROR - {str(e)}")
            multi_method_results.append({
                'methods': valid_methods,
                'task': 'regression',
                'target': 'Lympho',
                'results': None,
                'error': str(e)
            })
    
    return multi_method_results


def generate_comprehensive_summary(individual_results, pairwise_results, multi_method_results):
    """Generate comprehensive experiment summary."""
    print("\n" + "="*80)
    print("COMPREHENSIVE EXPERIMENT SUMMARY")
    print("="*80)
    
    all_results = individual_results + pairwise_results + multi_method_results
    
    # Overall statistics
    total_experiments = len(all_results)
    successful_experiments = sum(1 for r in all_results if r['results'] and r['results'].success)
    failed_experiments = sum(1 for r in all_results if r['results'] and not r['results'].success)
    timeout_experiments = sum(1 for r in all_results if r['results'] and not r['results'].success and 'timed out' in r['results'].error)
    success_rate = (successful_experiments / total_experiments) * 100 if total_experiments > 0 else 0
    
    print(f"\nOverall Statistics:")
    print(f"Total Experiments: {total_experiments}")
    print(f"Successful: {successful_experiments}")
    print(f"Failed: {failed_experiments}")
    print(f"Timed Out: {timeout_experiments}")
    print(f"Success Rate: {success_rate:.1f}%")
    
    # Timeout configuration
    print(f"\nTimeout Configuration:")
    print(f"Individual Methods: {INDIVIDUAL_TIMEOUT//60} minutes ({INDIVIDUAL_TIMEOUT}s)")
    print(f"Pairwise Combinations: {PAIRWISE_TIMEOUT//60} minutes ({PAIRWISE_TIMEOUT}s)")
    print(f"Multi-Method Pipelines: {MULTI_METHOD_TIMEOUT//60} minutes ({MULTI_METHOD_TIMEOUT}s)")
    
    # Results by phase
    print(f"\nResults by Phase:")
    phases = [
        ("Individual Methods", individual_results),
        ("Pairwise Combinations", pairwise_results),
        ("Multi-Method Pipelines", multi_method_results)
    ]
    
    for phase_name, phase_results in phases:
        if phase_results:
            phase_success = sum(1 for r in phase_results if r['results'] and r['results'].success)
            phase_failed = sum(1 for r in phase_results if r['results'] and not r['results'].success)
            phase_timeout = sum(1 for r in phase_results if r['results'] and not r['results'].success and 'timed out' in r['results'].error)
            phase_total = len(phase_results)
            phase_rate = (phase_success / phase_total) * 100 if phase_total > 0 else 0
            print(f"  {phase_name}: {phase_success}/{phase_total} ({phase_rate:.1f}% success, {phase_timeout} timeouts)")
    
    # Results by task
    print(f"\nResults by Task:")
    classification_results = [r for r in all_results if r['task'] == 'classification']
    regression_results = [r for r in all_results if r['task'] == 'regression']
    
    if classification_results:
        class_success = sum(1 for r in classification_results if r['results'] and r['results'].success)
        class_timeout = sum(1 for r in classification_results if r['results'] and not r['results'].success and 'timed out' in r['results'].error)
        class_total = len(classification_results)
        class_rate = (class_success / class_total) * 100 if class_total > 0 else 0
        print(f"  Classification (ER): {class_success}/{class_total} ({class_rate:.1f}% success, {class_timeout} timeouts)")
    
    if regression_results:
        reg_success = sum(1 for r in regression_results if r['results'] and r['results'].success)
        reg_timeout = sum(1 for r in regression_results if r['results'] and not r['results'].success and 'timed out' in r['results'].error)
        reg_total = len(regression_results)
        reg_rate = (reg_success / reg_total) * 100 if reg_total > 0 else 0
        print(f"  Regression (Lympho): {reg_success}/{reg_total} ({reg_rate:.1f}% success, {reg_timeout} timeouts)")
    
    # Execution time analysis
    successful_results = [r for r in all_results if r['results'] and r['results'].success]
    if successful_results:
        execution_times = [r['results'].execution_time for r in successful_results]
        print(f"\nExecution Time Analysis (Successful Experiments):")
        print(f"  Average: {np.mean(execution_times):.1f}s ({np.mean(execution_times)/60:.1f} min)")
        print(f"  Median: {np.median(execution_times):.1f}s ({np.median(execution_times)/60:.1f} min)")
        print(f"  Min: {np.min(execution_times):.1f}s ({np.min(execution_times)/60:.1f} min)")
        print(f"  Max: {np.max(execution_times):.1f}s ({np.max(execution_times)/60:.1f} min)")
    
    # Best performing experiments
    if successful_results:
        print(f"\nTop Performing Experiments (by feature reduction):")
        sorted_results = sorted(successful_results, 
                              key=lambda x: x['results'].feature_reduction.get('reduction_percentage', 0), 
                              reverse=True)
        
        for i, result in enumerate(sorted_results[:5]):
            reduction = result['results'].feature_reduction.get('reduction_percentage', 0)
            exec_time = result['results'].execution_time
            method_info = result.get('method', 'Multi-method')
            if isinstance(result.get('methods'), list):
                method_info = f"{len(result['methods'])}-method combination"
            
            print(f"  {i+1}. {method_info} ({result['task']}, {result['target']}): {reduction:.1f}% reduction, {exec_time:.1f}s")
    
    # Timeout analysis
    if timeout_experiments > 0:
        print(f"\nTimeout Analysis:")
        timeout_results = [r for r in all_results if r['results'] and not r['results'].success and 'timed out' in r['results'].error]
        
        timeout_by_phase = {}
        for result in timeout_results:
            phase = 'individual' if result.get('method') else ('pairwise' if len(result.get('methods', [])) == 2 else 'multi_method')
            timeout_by_phase[phase] = timeout_by_phase.get(phase, 0) + 1
        
        for phase, count in timeout_by_phase.items():
            print(f"  {phase.replace('_', ' ').title()}: {count} timeouts")
    
    print(f"\n{'='*80}")
    print("SCANB EXPERIMENT SERIES COMPLETED")
    print(f"{'='*80}")
    print("Check the following for detailed results:")
    print("- experiments/reports/ - Individual experiment reports")
    print("- experiments/configs/ - Experiment configurations")
    print("- experiments/results/ - Raw experiment results")
    print("- PROJECT_STATUS.txt - Updated project status")
    print("\nTimeout handling ensured no experiments ran indefinitely.")
    print("Consider adjusting timeout values if needed for future runs.")


def main():
    """Main experiment execution function."""
    print("="*80)
    print("SCANB DATASET COMPREHENSIVE FEATURE SELECTION EXPERIMENTS")
    print("="*80)
    print("This experiment series will test:")
    print("1. Individual feature selection methods")
    print("2. Pairwise feature selection combinations")
    print("3. Multi-method feature selection pipelines")
    print("On both ER classification and Lympho regression tasks")
    print("="*80)
    
    try:
        # Initialize experiment manager
        manager = ExperimentManager()
        
        # Load SCANB dataset
        X, y_er, y_lympho = load_scanb_data()
        
        # Get feature selection methods
        methods, method_descriptions = get_feature_selection_methods()
        
        # Run experiments
        print(f"\nStarting comprehensive experiment series...")
        print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"Methods: {list(methods)}")
        
        # Phase 1: Individual methods
        individual_results = run_individual_experiments(manager, X, y_er, y_lympho, methods, method_descriptions)
        
        # Phase 2: Pairwise combinations
        pairwise_results = run_pairwise_experiments(manager, X, y_er, y_lympho, methods, method_descriptions)
        
        # Phase 3: Multi-method pipelines
        multi_method_results = run_multi_method_experiments(manager, X, y_er, y_lympho, methods, method_descriptions)
        
        # Generate comprehensive summary
        generate_comprehensive_summary(individual_results, pairwise_results, multi_method_results)
        
        print("\n🎉 All SCANB experiments completed successfully!")
        
    except Exception as e:
        print(f"\n❌ SCANB experiment series failed: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main() 