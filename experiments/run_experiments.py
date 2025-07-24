#!/usr/bin/env python3
"""
Run Feature Selection Experiments

This script runs a series of meaningful experiments to demonstrate
the feature selection framework capabilities.
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification, load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.experiment_management import ExperimentManager


def load_datasets():
    """Load various datasets for experimentation."""
    datasets = {}
    
    # 1. Synthetic high-dimensional dataset
    print("Creating synthetic dataset...")
    X_synth, y_synth = make_classification(
        n_samples=1000,
        n_features=100,
        n_informative=20,
        n_redundant=30,
        n_clusters_per_class=1,
        random_state=42
    )
    feature_names = [f"feature_{i:03d}" for i in range(X_synth.shape[1])]
    datasets['synthetic'] = {
        'X': pd.DataFrame(X_synth, columns=feature_names),
        'y': pd.Series(y_synth, name='target'),
        'description': 'Synthetic high-dimensional classification dataset'
    }
    
    # 2. Breast Cancer dataset (real-world medical data)
    print("Loading breast cancer dataset...")
    bc_data = load_breast_cancer()
    datasets['breast_cancer'] = {
        'X': pd.DataFrame(bc_data.data, columns=bc_data.feature_names),
        'y': pd.Series(bc_data.target, name='target'),
        'description': 'Breast cancer diagnostic dataset (medical features)'
    }
    
    # 3. Wine dataset (chemical analysis)
    print("Loading wine dataset...")
    wine_data = load_wine()
    datasets['wine'] = {
        'X': pd.DataFrame(wine_data.data, columns=wine_data.feature_names),
        'y': pd.Series(wine_data.target, name='target'),
        'description': 'Wine classification dataset (chemical features)'
    }
    
    return datasets


def run_experiment_series():
    """Run a comprehensive series of experiments."""
    
    # Initialize experiment manager
    manager = ExperimentManager()
    
    # Load datasets
    datasets = load_datasets()
    
    print("\n" + "="*80)
    print("STARTING COMPREHENSIVE EXPERIMENT SERIES")
    print("="*80)
    
    experiment_configs = [
        # Experiment 1: Basic variance-based selection
        {
            'experiment_id': 'exp_basic_variance',
            'name': 'Basic Variance Threshold Selection',
            'description': 'Remove low-variance features using variance threshold',
            'pipeline_config': {
                'steps': [
                    {
                        'selector': 'VarianceThresholdSelector',
                        'params': {'threshold': 0.01}
                    }
                ]
            },
            'model_config': {
                'model': 'LogisticRegression',
                'params': {'random_state': 42, 'max_iter': 1000}
            },
            'tags': ['basic', 'variance', 'preprocessing']
        },
        
        # Experiment 2: Statistical selection with ANOVA
        {
            'experiment_id': 'exp_anova_selection',
            'name': 'ANOVA F-test Feature Selection',
            'description': 'Select top features using ANOVA F-test',
            'pipeline_config': {
                'steps': [
                    {
                        'selector': 'VarianceThresholdSelector',
                        'params': {'threshold': 0.001}
                    },
                    {
                        'selector': 'ANOVASelector',
                        'params': {'k': 10}
                    }
                ]
            },
            'model_config': {
                'model': 'LogisticRegression',
                'params': {'random_state': 42, 'max_iter': 1000}
            },
            'tags': ['statistical', 'anova', 'pipeline']
        },
        
        # Experiment 3: Model-based selection with Random Forest
        {
            'experiment_id': 'exp_rf_selection',
            'name': 'Random Forest Feature Importance',
            'description': 'Select features based on Random Forest importance',
            'pipeline_config': {
                'steps': [
                    {
                        'selector': 'VarianceThresholdSelector',
                        'params': {'threshold': 0.001}
                    },
                    {
                        'selector': 'RandomForestSelector',
                        'params': {'n_estimators': 100, 'max_features': 15}
                    }
                ]
            },
            'model_config': {
                'model': 'RandomForestClassification',
                'params': {'n_estimators': 100, 'random_state': 42}
            },
            'tags': ['model-based', 'random-forest', 'importance']
        },
        
        # Experiment 4: Regularization-based selection
        {
            'experiment_id': 'exp_lasso_selection',
            'name': 'Lasso Regularization Selection',
            'description': 'Feature selection using L1 regularization (Lasso)',
            'pipeline_config': {
                'steps': [
                    {
                        'selector': 'VarianceThresholdSelector',
                        'params': {'threshold': 0.001}
                    },
                    {
                        'selector': 'LassoSelector',
                        'params': {'alpha': 0.01}
                    }
                ]
            },
            'model_config': {
                'model': 'LogisticRegression',
                'params': {'random_state': 42, 'max_iter': 1000}
            },
            'tags': ['regularization', 'lasso', 'l1']
        },
        
        # Experiment 5: Comprehensive multi-step pipeline
        {
            'experiment_id': 'exp_comprehensive',
            'name': 'Comprehensive Multi-Step Pipeline',
            'description': 'Multi-step feature selection with variance, correlation, and statistical tests',
            'pipeline_config': {
                'steps': [
                    {
                        'selector': 'VarianceThresholdSelector',
                        'params': {'threshold': 0.001}
                    },
                    {
                        'selector': 'DropHighCorrelationSelector',
                        'params': {'threshold': 0.95}
                    },
                    {
                        'selector': 'ANOVASelector',
                        'params': {'k': 20}
                    }
                ]
            },
            'model_config': {
                'model': 'RandomForestClassification',
                'params': {'n_estimators': 100, 'random_state': 42}
            },
            'tags': ['comprehensive', 'multi-step', 'pipeline']
        }
    ]
    
    # Run experiments on different datasets
    results_summary = []
    
    for dataset_name, dataset in datasets.items():
        print(f"\n{'='*60}")
        print(f"RUNNING EXPERIMENTS ON {dataset_name.upper()} DATASET")
        print(f"{'='*60}")
        print(f"Description: {dataset['description']}")
        print(f"Shape: {dataset['X'].shape}")
        
        X, y = dataset['X'], dataset['y']
        
        # Standardize features for some experiments
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )
        
        for config in experiment_configs:
            exp_id = f"{config['experiment_id']}_{dataset_name}"
            
            # Update configuration for this specific experiment
            experiment_config = config.copy()
            experiment_config['experiment_id'] = exp_id
            experiment_config['dataset_config'] = {
                'name': dataset_name,
                'samples': X.shape[0],
                'features': X.shape[1],
                'description': dataset['description']
            }
            experiment_config['evaluation_config'] = {
                'metrics': ['accuracy', 'precision', 'recall', 'f1']
            }
            experiment_config['baseline_config'] = {
                'model': experiment_config['model_config']['model'],
                'params': experiment_config['model_config']['params']
            }
            experiment_config['expected_improvement'] = 2.0
            
            print(f"\n  Running {config['name']} on {dataset_name}...")
            
            try:
                # Create experiment
                setup = manager.create_experiment(**experiment_config)
                
                # Choose dataset (scaled for Lasso, original for others)
                data_X = X_scaled if 'lasso' in exp_id.lower() else X
                
                # Run experiment
                results = manager.run_experiment(exp_id, data_X, y)
                
                # Generate reports
                html_report = manager.generate_experiment_report(exp_id, format='html')
                md_report = manager.generate_experiment_report(exp_id, format='markdown')
                
                # Update documentation
                manager.update_project_status(exp_id)
                manager.update_thesis_documentation(exp_id)
                
                # Collect results
                results_summary.append({
                    'experiment_id': exp_id,
                    'dataset': dataset_name,
                    'method': config['name'],
                    'success': results.success,
                    'execution_time': results.execution_time,
                    'feature_reduction': results.feature_reduction.get('reduction_percentage', 0),
                    'metrics': results.metrics,
                    'improvement': results.improvement_over_baseline,
                    'error': results.error
                })
                
                # Print summary
                status = "✅ SUCCESS" if results.success else "❌ FAILED"
                print(f"    Status: {status}")
                print(f"    Execution Time: {results.execution_time:.2f}s")
                print(f"    Feature Reduction: {results.feature_reduction.get('reduction_percentage', 0):.1f}%")
                
                if results.success and results.improvement_over_baseline:
                    best_metric = max(results.improvement_over_baseline.keys(), 
                                    key=lambda k: results.improvement_over_baseline[k])
                    best_improvement = results.improvement_over_baseline[best_metric]
                    print(f"    Best Improvement: {best_improvement:.2f}% ({best_metric})")
                
                if results.error:
                    print(f"    Error: {results.error}")
                
            except Exception as e:
                print(f"    ❌ EXPERIMENT FAILED: {str(e)}")
                results_summary.append({
                    'experiment_id': exp_id,
                    'dataset': dataset_name,
                    'method': config['name'],
                    'success': False,
                    'execution_time': 0,
                    'feature_reduction': 0,
                    'metrics': {},
                    'improvement': {},
                    'error': str(e)
                })
    
    # Generate comprehensive summary
    print(f"\n{'='*80}")
    print("EXPERIMENT SERIES SUMMARY")
    print(f"{'='*80}")
    
    # Create summary DataFrame
    summary_df = pd.DataFrame(results_summary)
    
    print(f"\nTotal Experiments: {len(results_summary)}")
    print(f"Successful: {summary_df['success'].sum()}")
    print(f"Failed: {(~summary_df['success']).sum()}")
    print(f"Success Rate: {summary_df['success'].mean()*100:.1f}%")
    
    # Show results by dataset
    print(f"\n{'Results by Dataset:'}")
    for dataset_name in summary_df['dataset'].unique():
        dataset_results = summary_df[summary_df['dataset'] == dataset_name]
        success_rate = dataset_results['success'].mean() * 100
        avg_reduction = dataset_results[dataset_results['success']]['feature_reduction'].mean()
        print(f"  {dataset_name}: {success_rate:.1f}% success, {avg_reduction:.1f}% avg reduction")
    
    # Show results by method
    print(f"\n{'Results by Method:'}")
    for method in summary_df['method'].unique():
        method_results = summary_df[summary_df['method'] == method]
        success_rate = method_results['success'].mean() * 100
        avg_reduction = method_results[method_results['success']]['feature_reduction'].mean()
        print(f"  {method}: {success_rate:.1f}% success, {avg_reduction:.1f}% avg reduction")
    
    # Show best performing experiments
    successful_results = summary_df[summary_df['success']]
    if len(successful_results) > 0:
        print(f"\n{'Top Performing Experiments (by feature reduction):'}")
        top_experiments = successful_results.nlargest(5, 'feature_reduction')
        for _, exp in top_experiments.iterrows():
            print(f"  {exp['experiment_id']}: {exp['feature_reduction']:.1f}% reduction")
    
    print(f"\n{'='*80}")
    print("EXPERIMENT SERIES COMPLETED")
    print(f"{'='*80}")
    print("Check the following for detailed results:")
    print("- experiments/reports/ - Individual experiment reports")
    print("- experiments/configs/ - Experiment configurations")
    print("- experiments/results/ - Raw experiment results")
    print("- PROJECT_STATUS.txt - Updated project status")
    print("- docs/THESIS_DOCUMENTATION.md - Updated thesis documentation")
    
    return results_summary


if __name__ == "__main__":
    try:
        results = run_experiment_series()
        print("\n🎉 All experiments completed successfully!")
    except Exception as e:
        print(f"\n❌ Experiment series failed: {str(e)}")
        import traceback
        traceback.print_exc() 