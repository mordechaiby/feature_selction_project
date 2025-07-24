"""
Comprehensive SCANB Dataset Testing Script.

This script runs all feature selection methods (individual and combinations)
on both SCANB categorical (PAM50) and continuous (Lympho) targets.

Phase 3.1 & 3.2: Individual method testing
Phase 3.3: Method combination testing
"""

import sys
from pathlib import Path

# Add parent directory to path
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

import json
import time
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
import numpy as np
import yaml
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from src.utils import (
    setup_experiment_logging,
    finalize_experiment_logging,
    create_selector,
    get_default_methods_config,
)
from src.implementations.pipelines import create_distributed_pipeline
from src.implementations.pipelines.basic import BasicPipelineStep


def load_config(config_path: str) -> Dict[str, Any]:
    """Load experiment configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_scanb_dataset(config: Dict[str, Any]) -> tuple:
    """
    Load SCANB dataset based on configuration.
    
    Args:
        config: Configuration dictionary with dataset info
    
    Returns:
        X, y, task_type
    """
    dataset_config = config['dataset']
    
    print(f"📂 Loading dataset: {dataset_config['name']}")
    print(f"   Description: {dataset_config['description']}")
    
    # Load data
    df = pd.read_csv(dataset_config['path'], index_col=0)
    print(f"   ✅ Loaded: {df.shape[0]} samples × {df.shape[1]-1} features")
    
    # Separate features and target
    target_col = dataset_config['target_column']
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    task_type = dataset_config['task_type']
    
    print(f"   🎯 Target: {target_col} ({task_type})")
    if task_type == 'classification':
        print(f"   📊 Classes: {y.unique()}")
        print(f"   📈 Distribution: {dict(y.value_counts())}")
    else:
        print(f"   📊 Range: {y.min():.3f} to {y.max():.3f}")
        print(f"   📈 Mean: {y.mean():.3f} ± {y.std():.3f}")
    
    # Prefilter if specified
    exp_config = config.get('experiment', {})
    prefilter = exp_config.get('prefilter_features')
    
    if prefilter is not None and prefilter < X.shape[1]:
        print(f"   ⚡ Pre-filtering to {prefilter} most variable features...")
        variances = X.var()
        top_features = variances.nlargest(prefilter).index
        X = X[top_features]
        print(f"   ✅ Reduced to {X.shape[1]} features")
    else:
        print(f"   📊 Using FULL dataset (no prefiltering)")
    
    # Make features non-negative for chi-square (if needed)
    X_min = X.min().min()
    if X_min < 0:
        X = X - X_min + 0.01
        print(f"   🔧 Made features non-negative (chi-square compatibility)")
    
    return X, y, task_type


def test_individual_method(
    method_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    task_type: str,
    timeout: int = 300,
    cv_folds: int = 5,
    random_state: int = 42,
    use_dask: bool = False,
    n_workers: int = 4
) -> Dict[str, Any]:
    """
    Test a single feature selection method.
    
    Args:
        method_name: Name of the method to test
        X: Feature matrix
        y: Target vector
        task_type: 'classification' or 'regression'
        timeout: Timeout in seconds
        cv_folds: Number of CV folds
        random_state: Random state for reproducibility
        use_dask: Whether to use Dask for processing
        n_workers: Number of Dask workers
    
    Returns:
        Dictionary with test results
    """
    print(f"\n{'='*70}")
    print(f"🧪 Testing Method: {method_name}")
    if use_dask:
        print(f"   🌐 Using Dask with {n_workers} workers")
    print(f"{'='*70}")
    
    result = {
        "method_name": method_name,
        "status": "unknown",
        "n_features_original": X.shape[1],
        "n_features_selected": 0,
        "reduction_ratio": 0.0,
        "fit_time": 0.0,
        "cv_mean_score": None,
        "cv_std_score": None,
        "test_score": None,
        "error": None,
        "metadata": {},
        "use_dask": use_dask,
    }
    
    try:
        # Create selector
        selector = create_selector(method_name, task_type, X.shape[1])
        
        # Use Dask pipeline if configured
        if use_dask:
            pipeline = create_distributed_pipeline(
                [selector],
                n_workers=n_workers,
                scheduler='threads',
                timeout_per_step=timeout
            )
            
            start_time = time.time()
            pipeline_result = pipeline.run(X, y)
            fit_time = time.time() - start_time
            
            X_selected = pipeline_result.final_data
            pipeline.close()
        else:
            # Standard processing
            start_time = time.time()
            transformed_result = selector.fit_transform(X, y)
            fit_time = time.time() - start_time
            X_selected = transformed_result.data
        
        n_selected = X_selected.shape[1]
        reduction_ratio = 1 - (n_selected / X.shape[1])
        
        print(f"   ⏱️  Fit time: {fit_time:.2f}s")
        print(f"   📊 Features: {X.shape[1]} → {n_selected} ({100*reduction_ratio:.1f}% reduction)")
        
        # Cross-validation evaluation
        print(f"   🔄 Running {cv_folds}-fold CV...")
        if task_type == 'classification':
            model = LogisticRegression(max_iter=200, random_state=random_state)
            scoring = 'accuracy'
        else:
            model = Ridge(random_state=random_state)
            scoring = 'r2'
        
        cv_scores = cross_val_score(
            model, X_selected, y,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=1
        )
        
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        
        print(f"   🎯 CV {scoring}: {cv_mean:.4f} ± {cv_std:.4f}")
        print(f"   ✅ SUCCESS")
        
        # Get metadata from the appropriate result object
        if use_dask:
            metadata = pipeline_result.metadata if hasattr(pipeline_result, 'metadata') else {}
        else:
            metadata = transformed_result.metadata if hasattr(transformed_result, 'metadata') else {}
        
        result.update({
            "status": "success",
            "n_features_selected": n_selected,
            "reduction_ratio": reduction_ratio,
            "fit_time": fit_time,
            "cv_mean_score": cv_mean,
            "cv_std_score": cv_std,
            "metadata": metadata,
        })
        
    except Exception as e:
        print(f"   ❌ ERROR: {str(e)}")
        result.update({
            "status": "error",
            "error": str(e),
        })
    
    return result


def test_method_combination(
    combination: Dict[str, Any],
    X: pd.DataFrame,
    y: pd.Series,
    task_type: str,
    timeout: int = 300,
    cv_folds: int = 5,
) -> Dict[str, Any]:
    """
    Test a method combination (pipeline of multiple methods).
    
    Args:
        combination: Combination configuration
        X: Feature matrix
        y: Target vector
        task_type: 'classification' or 'regression'
        timeout: Timeout in seconds
        cv_folds: Number of CV folds
    
    Returns:
        Dictionary with test results
    """
    from cli.run_pipeline import run_feature_selection_pipeline
    
    name = combination['name']
    print(f"\n{'='*70}")
    print(f"🧪 Testing Combination: {name}")
    print(f"{'='*70}")
    print(f"   📝 {combination.get('description', 'No description')}")
    
    result = {
        "combination_name": name,
        "description": combination.get('description', ''),
        "status": "unknown",
        "n_features_original": X.shape[1],
        "n_features_selected": 0,
        "reduction_ratio": 0.0,
        "total_time": 0.0,
        "cv_mean_score": None,
        "cv_std_score": None,
        "error": None,
    }
    
    try:
        # Prepare configuration (remove 'name' and 'description' keys)
        config = {k: v for k, v in combination.items() if k not in ['name', 'description']}
        
        # Run pipeline
        start_time = time.time()
        result_df, report = run_feature_selection_pipeline(
            df=pd.concat([X, y], axis=1),
            y_column=y.name,
            methods_to_run=config,
            timeout=timeout,
            output_dir=None,  # Don't save during testing
            verbose=False,
        )
        total_time = time.time() - start_time
        
        # Extract results
        n_selected = result_df.shape[1] - 1  # Exclude target column
        reduction_ratio = 1 - (n_selected / X.shape[1])
        
        # Get CV score from report
        cv_mean = report.get('summary', {}).get('cv_mean_score', None)
        cv_std = report.get('summary', {}).get('cv_std_score', None)
        
        print(f"   ⏱️  Total time: {total_time:.2f}s")
        print(f"   📊 Features: {X.shape[1]} → {n_selected} ({100*reduction_ratio:.1f}% reduction)")
        if cv_mean:
            print(f"   🎯 CV Score: {cv_mean:.4f} ± {cv_std:.4f}")
        print(f"   ✅ SUCCESS")
        
        result.update({
            "status": "success",
            "n_features_selected": n_selected,
            "reduction_ratio": reduction_ratio,
            "total_time": total_time,
            "cv_mean_score": cv_mean,
            "cv_std_score": cv_std,
            "report": report,
        })
        
    except Exception as e:
        print(f"   ❌ ERROR: {str(e)}")
        result.update({
            "status": "error",
            "error": str(e),
        })
    
    return result


def run_individual_method_tests(config_path: str, output_dir: str):
    """
    Run individual method tests on SCANB dataset.
    
    Args:
        config_path: Path to configuration YAML
        output_dir: Output directory for results
    """
    # Load configuration
    config = load_config(config_path)
    
    # Setup logging
    experiment_id = f"scanb_individual_{config['dataset']['task_type']}_{int(time.time())}"
    output_path = Path(output_dir) / experiment_id
    output_path.mkdir(parents=True, exist_ok=True)
    
    logger = setup_experiment_logging(experiment_id, str(output_path))
    
    logger.info(f"Starting individual method testing")
    logger.info(f"Configuration: {config_path}")
    
    # Load dataset
    X, y, task_type = load_scanb_dataset(config)
    
    # Get experiment settings
    exp_config = config.get('experiment', {})
    timeout = exp_config.get('timeout_per_method', 300)
    cv_folds = exp_config.get('cv_folds', 5)
    random_state = exp_config.get('random_state', 42)
    use_dask = exp_config.get('use_dask', False)
    n_workers = exp_config.get('n_workers', 4)
    
    if use_dask:
        print(f"\n🌐 Dask enabled: {n_workers} workers")
    
    # Collect all methods to test
    all_methods = []
    for category in ['preprocessing_methods', 'statistical_methods', 'model_based_methods', 'dimensionality_methods']:
        methods = config.get(category, [])
        all_methods.extend(methods)
    
    print(f"\n{'='*70}")
    print(f"📋 TESTING {len(all_methods)} INDIVIDUAL METHODS")
    print(f"{'='*70}")
    
    # Test each method
    results = []
    for i, method_name in enumerate(all_methods, 1):
        print(f"\n[{i}/{len(all_methods)}]")
        logger.info(f"Testing method {i}/{len(all_methods)}: {method_name}")
        
        result = test_individual_method(
            method_name, X, y, task_type,
            timeout=timeout,
            cv_folds=cv_folds,
            random_state=random_state,
            use_dask=use_dask,
            n_workers=n_workers
        )
        results.append(result)
        
        # Save intermediate results
        results_df = pd.DataFrame(results)
        results_df.to_csv(output_path / "individual_methods_results.csv", index=False)
    
    # Create summary
    print(f"\n{'='*70}")
    print(f"📊 INDIVIDUAL METHOD TESTING SUMMARY")
    print(f"{'='*70}")
    
    results_df = pd.DataFrame(results)
    
    successful = results_df[results_df['status'] == 'success']
    failed = results_df[results_df['status'] != 'success']
    
    print(f"\n✅ Successful: {len(successful)}/{len(results)}")
    print(f"❌ Failed: {len(failed)}/{len(results)}")
    
    if len(successful) > 0:
        print(f"\n🏆 TOP 5 BY CV SCORE:")
        top_5 = successful.nlargest(5, 'cv_mean_score')
        for idx, row in top_5.iterrows():
            print(f"   {row['method_name']}: {row['cv_mean_score']:.4f} ({row['n_features_selected']} features)")
        
        print(f"\n⚡ TOP 5 FASTEST:")
        fastest_5 = successful.nsmallest(5, 'fit_time')
        for idx, row in fastest_5.iterrows():
            print(f"   {row['method_name']}: {row['fit_time']:.2f}s ({row['cv_mean_score']:.4f} score)")
    
    # Save final results
    results_df.to_csv(output_path / "individual_methods_results.csv", index=False)
    
    # Save summary report
    summary = {
        "experiment_id": experiment_id,
        "dataset": config['dataset']['name'],
        "task_type": task_type,
        "n_methods_tested": len(results),
        "n_successful": len(successful),
        "n_failed": len(failed),
        "timestamp": datetime.now().isoformat(),
        "top_methods": top_5[['method_name', 'cv_mean_score', 'n_features_selected']].to_dict('records') if len(successful) > 0 else [],
    }
    
    with open(output_path / "summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Results saved to: {output_path}")
    finalize_experiment_logging()
    
    print(f"\n💾 Results saved to: {output_path}")
    
    return results_df


def run_combination_tests(config_path: str, output_dir: str, target_type: str):
    """
    Run method combination tests on SCANB dataset.
    
    Args:
        config_path: Path to combinations configuration YAML
        output_dir: Output directory for results
        target_type: 'categorical' or 'continuous'
    """
    # Load configuration
    config = load_config(config_path)
    
    # Setup logging
    experiment_id = f"scanb_combinations_{target_type}_{int(time.time())}"
    output_path = Path(output_dir) / experiment_id
    output_path.mkdir(parents=True, exist_ok=True)
    
    logger = setup_experiment_logging(experiment_id, str(output_path))
    
    logger.info(f"Starting combination testing for {target_type}")
    
    # Load dataset
    dataset_config = config['dataset'][target_type]
    df = pd.read_csv(dataset_config['path'], index_col=0)
    
    target_col = dataset_config['target_column']
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    task_type = dataset_config['task_type']
    
    print(f"📂 Loaded {target_type} dataset: {X.shape[0]} samples × {X.shape[1]} features")
    
    # Prefilter
    exp_config = config.get('experiment', {})
    prefilter = exp_config.get('prefilter_features')
    
    if prefilter is not None and prefilter < X.shape[1]:
        variances = X.var()
        top_features = variances.nlargest(prefilter).index
        X = X[top_features]
        print(f"   ⚡ Pre-filtered to {X.shape[1]} features")
    else:
        print(f"   📊 Using FULL dataset (no prefiltering)")
    
    # Make non-negative
    X_min = X.min().min()
    if X_min < 0:
        X = X - X_min + 0.01
    
    # Get combinations to test
    combinations = config.get('combinations', [])
    
    print(f"\n{'='*70}")
    print(f"📋 TESTING {len(combinations)} METHOD COMBINATIONS")
    print(f"{'='*70}")
    
    # Test each combination
    results = []
    for i, combination in enumerate(combinations, 1):
        print(f"\n[{i}/{len(combinations)}]")
        logger.info(f"Testing combination {i}/{len(combinations)}: {combination['name']}")
        
        result = test_method_combination(
            combination, X, y, task_type,
            timeout=exp_config.get('timeout_per_combination', 300),
            cv_folds=exp_config.get('cv_folds', 5),
        )
        results.append(result)
        
        # Save intermediate results
        results_df = pd.DataFrame(results)
        results_df.to_csv(output_path / "combination_results.csv", index=False)
    
    # Create summary
    print(f"\n{'='*70}")
    print(f"📊 COMBINATION TESTING SUMMARY")
    print(f"{'='*70}")
    
    results_df = pd.DataFrame(results)
    
    successful = results_df[results_df['status'] == 'success']
    failed = results_df[results_df['status'] != 'success']
    
    print(f"\n✅ Successful: {len(successful)}/{len(results)}")
    print(f"❌ Failed: {len(failed)}/{len(results)}")
    
    if len(successful) > 0:
        print(f"\n🏆 TOP 5 COMBINATIONS BY CV SCORE:")
        # Convert cv_mean_score to numeric and drop any NaN values
        successful_with_scores = successful.copy()
        successful_with_scores['cv_mean_score'] = pd.to_numeric(successful_with_scores['cv_mean_score'], errors='coerce')
        successful_with_scores = successful_with_scores.dropna(subset=['cv_mean_score'])
        
        if len(successful_with_scores) > 0:
            top_5 = successful_with_scores.nlargest(min(5, len(successful_with_scores)), 'cv_mean_score')
            for idx, row in top_5.iterrows():
                print(f"   {row['combination_name']}")
                print(f"      Score: {row['cv_mean_score']:.4f} ± {row['cv_std_score']:.4f}")
                print(f"      Features: {row['n_features_selected']}")
                print(f"      Time: {row['total_time']:.2f}s")
        else:
            print("   No combinations with valid CV scores")
    
    # Save results
    results_df.to_csv(output_path / "combination_results.csv", index=False)
    
    # Save summary
    # Get top combinations if available
    top_combinations = []
    if len(successful) > 0:
        successful_with_scores = successful.copy()
        successful_with_scores['cv_mean_score'] = pd.to_numeric(successful_with_scores['cv_mean_score'], errors='coerce')
        successful_with_scores = successful_with_scores.dropna(subset=['cv_mean_score'])
        if len(successful_with_scores) > 0:
            top_5_for_summary = successful_with_scores.nlargest(min(5, len(successful_with_scores)), 'cv_mean_score')
            top_combinations = top_5_for_summary[['combination_name', 'cv_mean_score', 'n_features_selected']].to_dict('records')
    
    summary = {
        "experiment_id": experiment_id,
        "target_type": target_type,
        "task_type": task_type,
        "n_combinations_tested": len(results),
        "n_successful": len(successful),
        "n_failed": len(failed),
        "timestamp": datetime.now().isoformat(),
        "top_combinations": top_combinations,
    }
    
    with open(output_path / "summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Results saved to: {output_path}")
    finalize_experiment_logging()
    
    print(f"\n💾 Results saved to: {output_path}")
    
    return results_df


def main():
    """Main function to run all SCANB tests."""
    print("="*70)
    print("🧬 COMPREHENSIVE SCANB DATASET TESTING")
    print("="*70)
    print("Phase 3.1 & 3.2: Individual Method Testing")
    print("Phase 3.3: Method Combination Testing")
    print("="*70)
    
    output_dir = "experiments/scanb_results"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Test individual methods - Categorical
    print("\n" + "="*70)
    print("📊 PART 1: INDIVIDUAL METHODS - CATEGORICAL (PAM50)")
    print("="*70)
    
    results_cat_individual = run_individual_method_tests(
        "configs/scanb_categorical_individual.yaml",
        output_dir
    )
    
    # Test individual methods - Continuous
    print("\n" + "="*70)
    print("📊 PART 2: INDIVIDUAL METHODS - CONTINUOUS (Lympho)")
    print("="*70)
    
    results_cont_individual = run_individual_method_tests(
        "configs/scanb_continuous_individual.yaml",
        output_dir
    )
    
    # Test combinations - Categorical
    print("\n" + "="*70)
    print("📊 PART 3: METHOD COMBINATIONS - CATEGORICAL (PAM50)")
    print("="*70)
    
    results_cat_combinations = run_combination_tests(
        "configs/scanb_combinations.yaml",
        output_dir,
        target_type="categorical"
    )
    
    # Test combinations - Continuous
    print("\n" + "="*70)
    print("📊 PART 4: METHOD COMBINATIONS - CONTINUOUS (Lympho)")
    print("="*70)
    
    results_cont_combinations = run_combination_tests(
        "configs/scanb_combinations.yaml",
        output_dir,
        target_type="continuous"
    )
    
    # Final summary
    print("\n" + "="*70)
    print("🎉 ALL SCANB TESTING COMPLETE!")
    print("="*70)
    print(f"\n📁 All results saved to: {output_dir}/")
    print(f"\nResults generated:")
    print(f"   • Categorical individual methods")
    print(f"   • Continuous individual methods")
    print(f"   • Categorical method combinations")
    print(f"   • Continuous method combinations")
    
    return {
        'categorical_individual': results_cat_individual,
        'continuous_individual': results_cont_individual,
        'categorical_combinations': results_cat_combinations,
        'continuous_combinations': results_cont_combinations,
    }


if __name__ == "__main__":
    results = main()

