#!/usr/bin/env python3
"""
Final Feature Selection Pipeline

This script provides a production-ready, flexible interface for running feature selection
pipelines on any dataset with comprehensive reporting and timeout support.

Key Features:
- Flexible method configuration (dict or YAML file)
- Robust timeout handling per method
- Multiple pipeline types (basic, parallel, conditional, composite)
- Detailed step-by-step reporting
- Intelligent dataset-size-based method filtering
- Production-ready error handling

Usage:
    # Simple usage with defaults
    result_df, report = run_feature_selection_pipeline(df, 'target_column')
    
    # Custom methods configuration
    methods_config = {
        'preprocessing': ['variance_threshold', 'drop_correlation'],
        'statistical': ['anova_medium'],
        'model_based': ['lasso_moderate']
    }
    result_df, report = run_feature_selection_pipeline(
        df, 'target_column', 
        methods_to_run=methods_config,
        timeout=30,
        pipeline_method='basic'
    )
    
    # Using YAML configuration file
    result_df, report = run_feature_selection_pipeline(
        df, 'target_column',
        methods_to_run='path/to/config.yaml'
    )
"""

import sys
import os
from pathlib import Path
import warnings
import yaml
import json
warnings.filterwarnings('ignore')

# Add parent directory to Python path
parent_dir = Path(__file__).parent.parent
sys.path.insert(0, str(parent_dir))

# Import the new logging system
from src.utils.logging import (
    setup_experiment_logging, get_experiment_logger, finalize_experiment_logging,
    log_dataframe_info, log_step_start, log_step_completion, log_feature_reduction,
    log_performance_metrics, log_experiment_summary
)

import pandas as pd
import numpy as np
import time
from datetime import datetime
from typing import List, Optional, Union, Dict, Any, Tuple

# Import evaluation models for best method finding
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

# Feature selectors are now imported through utils (create_selector function)

# Import pipeline system
from src.implementations.pipelines import (
    BasicPipeline, 
    BasicPipelineStep,
    ParallelPipeline,
    ConditionalPipeline,
    CompositePipeline
)
from src.interfaces.pipeline import StepStatus

# Import new utility functions
from src.utils import (
    generate_method_combinations,
    create_selector,
    get_default_methods_config,
    load_methods_config,
    determine_task_type,
    create_sample_config_file,
    save_report,
    save_pipeline_results,
    save_best_methods_results,
    save_best_methods_results_organized
)











def create_pipeline(pipeline_method: str, steps: List, timeout: Optional[float] = None):
    """
    Create a pipeline based on the specified method.
    
    Args:
        pipeline_method: Type of pipeline ('basic', 'parallel', 'conditional', 'composite')
        steps: List of pipeline steps
        timeout: Default timeout for steps
        
    Returns:
        Configured pipeline instance
    """
    if pipeline_method == 'basic':
        return BasicPipeline(
            steps=steps,
            name="final_feature_selection_pipeline",
            timeout=timeout,
            skip_on_timeout=True,
            fail_fast=False
        )
    elif pipeline_method == 'parallel':
        return ParallelPipeline(
            steps=steps,
            name="parallel_feature_selection_pipeline",
            timeout=timeout
        )
    elif pipeline_method == 'conditional':
        return ConditionalPipeline(
            steps=steps,
            name="conditional_feature_selection_pipeline",
            timeout=timeout
        )
    elif pipeline_method == 'composite':
        return CompositePipeline(
            pipelines=[BasicPipeline(steps, timeout=timeout)],
            name="composite_feature_selection_pipeline"
        )
    else:
        raise ValueError(f"Unknown pipeline method: {pipeline_method}. Available: basic, parallel, conditional, composite")


def run_feature_selection_pipeline(
    df: pd.DataFrame,
    y_column: str,
    methods_to_run: Union[str, Dict, None] = None,
    timeout: Optional[float] = 60,
    pipeline_method: str = 'basic',
    verbose: bool = True,
    output_dir: Optional[str] = None,
    auto_save: bool = True
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Run feature selection pipeline with comprehensive reporting.
    
    Args:
        df: Input DataFrame with features and target
        y_column: Name of the target column
        methods_to_run: Configuration dict, YAML file path, or None for defaults
        timeout: Timeout in seconds per method (default: 60)
        pipeline_method: Pipeline type ('basic', 'parallel', 'conditional', 'composite')
        verbose: Whether to print progress information
        output_dir: Optional output directory (defaults to experiments/execution_id)
        auto_save: Whether to automatically save results to disk (default: True)
        
    Returns:
        Tuple of (result_dataframe, detailed_report)
        
    Raises:
        ValueError: If target column not found or invalid configuration
        FileNotFoundError: If configuration file not found
    """
    
    start_time = time.time()
    execution_id = f"pipeline_{int(start_time)}"
    
    # Create output directory
    if output_dir is None:
        output_dir = f"experiments/{execution_id}"
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Setup experiment logging
    logger = setup_experiment_logging(execution_id, output_dir, enable_console=verbose)
    
    logger.info("🚀 Final Feature Selection Pipeline")
    logger.info("=" * 60)
    logger.info(f"⚡ Execution ID: {execution_id}")
    logger.info(f"📁 Output Dir: {output_dir}")
    logger.info(f"⏰ Timeout: {timeout}s per method")
    logger.info(f"🔧 Pipeline: {pipeline_method}")
    
    # Initialize report
    report = {
        'execution_id': execution_id,
        'output_directory': output_dir,
        'start_time': datetime.fromtimestamp(start_time).isoformat(),
        'input_info': {},
        'configuration': {},
        'step_reports': [],
        'summary': {},
        'errors': [],
        'warnings': []
    }
    
    try:
        # Validate inputs
        if y_column not in df.columns:
            raise ValueError(f"Target column '{y_column}' not found. Available: {list(df.columns)}")
        
        # Load configuration
        config = load_methods_config(methods_to_run)
        report['configuration'] = config
        
        # Separate features and target
        X = df.drop(y_column, axis=1)
        y = df[y_column]
        
        # Record input information
        task_type = determine_task_type(y)
        report['input_info'] = {
            'n_samples': X.shape[0],
            'n_features': X.shape[1],
            'target_column': y_column,
            'task_type': task_type,
            'target_classes': sorted(y.unique().tolist()) if task_type == 'classification' else None,
            'target_range': [float(y.min()), float(y.max())] if task_type == 'regression' else None
        }
        
        log_dataframe_info(logger, X, "Input features")
        logger.info(f"🎯 Target: {y_column} ({task_type})")
        if task_type == 'classification':
            logger.info(f"🏷️  Classes: {report['input_info']['target_classes']}")
        else:
            logger.info(f"📈 Range: {report['input_info']['target_range'][0]:.2f} to {report['input_info']['target_range'][1]:.2f}")
        
        # Handle non-numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        non_numeric_cols = X.select_dtypes(exclude=[np.number]).columns
        
        if len(non_numeric_cols) > 0:
            logger.warning(f"Removing {len(non_numeric_cols)} non-numeric columns")
            report['warnings'].append(f"Removed {len(non_numeric_cols)} non-numeric columns: {list(non_numeric_cols)}")
            X = X[numeric_cols]
        
        # Create pipeline steps based on configuration
        pipeline_steps = []
        step_number = 1
        
        for category_name, category_config in config.items():
            if not isinstance(category_config, dict) or not category_config.get('enabled', True):
                continue
            
            # Check feature limit if specified
            max_features_limit = category_config.get('max_features_limit')
            if max_features_limit and X.shape[1] > max_features_limit:
                warning_msg = f"Skipping {category_name} methods (dataset too large: {X.shape[1]} > {max_features_limit})"
                logger.warning(warning_msg)
                report['warnings'].append(warning_msg)
                continue
            
            methods = category_config.get('methods', [])
            if not methods:
                continue
            
            logger.info(f"\n📋 {category_name.title()} Methods:")
            logger.info(f"   📝 {category_config.get('description', 'No description')}")
            
            for method_name in methods:
                try:
                    selector = create_selector(method_name, task_type, X.shape[1])
                    step = BasicPipelineStep(
                        selector=selector, 
                        name=f"step_{step_number:02d}_{method_name}",
                        timeout=timeout,
                        skip_on_timeout=True
                    )
                    pipeline_steps.append(step)
                    
                    logger.info(f"   {step_number:2d}. {method_name}")
                    
                    step_number += 1
                    
                except Exception as e:
                    error_msg = f"Error configuring method '{method_name}': {str(e)}"
                    logger.error(error_msg)
                    report['errors'].append(error_msg)
        
        if not pipeline_steps:
            raise ValueError("No valid pipeline steps configured")
        
        # Create and run pipeline
        pipeline = create_pipeline(pipeline_method, pipeline_steps, timeout)
        
        logger.info(f"\n🔄 Running {pipeline_method} pipeline with {len(pipeline_steps)} steps...")
        
        # Determine which methods need target variable
        methods_needing_y = [
            'anova_small', 'anova_medium', 'anova_large',
            'mutual_info_small', 'mutual_info_medium',
            'select_percentile_10', 'select_percentile_25',
            'lasso_strict', 'lasso_moderate', 'rfe_small', 'rfe_medium',
            'random_forest_small', 'random_forest_medium',
            'forward_selection', 'backward_elimination', 'stepwise_selection',
            'genetic_algorithm', 'particle_swarm'
        ]
        
        all_methods = [step.name.split('_', 2)[-1] for step in pipeline_steps]
        needs_y = any(method in methods_needing_y for method in all_methods)
        
        # Run pipeline
        pipeline_start = time.time()
        if needs_y:
            result = pipeline.run(X, y)
        else:
            result = pipeline.run(X)
        pipeline_time = time.time() - pipeline_start
        
        # Process results and create detailed report
        if result.success:
            X_selected = result.final_data
            
            # Create step reports
            for step_result in result.step_results:
                step_report = {
                    'step_name': step_result.step_name,
                    'status': step_result.status.value,
                    'execution_time': step_result.execution_time,
                    'success': step_result.status == StepStatus.COMPLETED,
                    'timeout': step_result.status == StepStatus.TIMEOUT,
                    'error': step_result.error,
                    'metadata': step_result.metadata or {}
                }
                
                if step_result.result:
                    step_report.update({
                        'features_before': step_result.metadata.get('n_features_in', 'unknown'),
                        'features_after': step_result.metadata.get('n_features_out', 'unknown'),
                        'features_removed': len(step_result.result.features_removed) if step_result.result.features_removed else 0,
                        'features_added': len(step_result.result.features_added) if step_result.result.features_added else 0,
                    })
                
                report['step_reports'].append(step_report)
            
            # Create summary
            successful_steps = sum(1 for r in report['step_reports'] if r['success'])
            timeout_steps = sum(1 for r in report['step_reports'] if r['timeout'])
            failed_steps = len(report['step_reports']) - successful_steps - timeout_steps
            
            report['summary'] = {
                'success': True,
                'total_execution_time': time.time() - start_time,
                'pipeline_execution_time': pipeline_time,
                'total_steps': len(pipeline_steps),
                'successful_steps': successful_steps,
                'timeout_steps': timeout_steps,
                'failed_steps': failed_steps,
                'features_original': X.shape[1],
                'features_final': X_selected.shape[1],
                'features_removed': X.shape[1] - X_selected.shape[1],
                'reduction_percentage': ((X.shape[1] - X_selected.shape[1]) / X.shape[1]) * 100,
                'pipeline_method': pipeline_method,
                'timeout_setting': timeout
            }
            
            logger.info(f"\n✅ Pipeline completed successfully!")
            logger.info(f"⏱️  Total time: {report['summary']['total_execution_time']:.2f}s")
            log_feature_reduction(logger, X.shape[1], X_selected.shape[1])
            logger.info(f"📊 Steps: {successful_steps}/{len(pipeline_steps)} successful, {timeout_steps} timeouts, {failed_steps} failed")
            
            # Combine selected features with target
            result_df = X_selected.copy()
            result_df[y_column] = y.values
            
            # Auto-save results if enabled and output_dir was created automatically
            if auto_save and output_dir.startswith('experiments/'):
                save_pipeline_results(result_df, report, output_dir, logger)
            
            return result_df, report
            
        else:
            # Pipeline failed
            report['summary'] = {
                'success': False,
                'error': result.error,
                'total_execution_time': time.time() - start_time,
                'pipeline_execution_time': pipeline_time,
                'features_original': X.shape[1],
                'pipeline_method': pipeline_method,
                'timeout_setting': timeout
            }
            
            logger.error(f"Pipeline failed: {result.error}")
            
            # Finalize logging before returning
            log_file = finalize_experiment_logging()
            if log_file:
                report['log_file'] = log_file
            
            # Return original data
            return df.copy(), report
    
    except Exception as e:
        # Handle any unexpected errors
        error_msg = f"Unexpected error: {str(e)}"
        report['errors'].append(error_msg)
        report['summary'] = {
            'success': False,
            'error': error_msg,
            'total_execution_time': time.time() - start_time
        }
        
        logger.error(f"Pipeline error: {error_msg}")
        
        # Finalize logging before returning
        log_file = finalize_experiment_logging()
        if log_file:
            report['log_file'] = log_file
        
        return df.copy(), report











# generate_method_combinations function moved to src/utils/method_combinations.py



def evaluate_feature_selection_combination(
    df: pd.DataFrame, 
    target_column: str, 
    config: Dict[str, Any], 
    combination_name: str,
    timeout: int = 30,
    verbose: bool = False,
    max_features_for_evaluation: int = 50000
) -> Dict[str, Any]:
    """
    Evaluate a feature selection configuration using cross-validation.
    
    Args:
        df: Input DataFrame
        target_column: Target column name
        config: Feature selection configuration
        combination_name: Name of the combination
        timeout: Timeout per method
        verbose: Whether to print detailed information
        
    Returns:
        Dictionary with evaluation results
    """
    
    try:
        # Run feature selection pipeline
        start_time = time.time()
        result_df, report = run_feature_selection_pipeline(
            df, target_column, 
            methods_to_run=config, 
            timeout=timeout, 
            verbose=False,
            auto_save=False  # Don't save full data during evaluation
        )
        selection_time = time.time() - start_time
        
        # Check if pipeline was successful
        if not report['summary']['success']:
            return {
                'combination_name': combination_name,
                'success': False,
                'error': report['summary'].get('error', 'Pipeline failed'),
                'cv_mean_score': 0.0,
                'test_score': 0.0,
                'selection_time': selection_time
            }
        
        # Check if we have too many features for evaluation (configurable limit)
        if max_features_for_evaluation > 0 and result_df.shape[1] > max_features_for_evaluation:  # Including target column
            return {
                'combination_name': combination_name,
                'success': False,
                'error': f'Too many features for evaluation: {result_df.shape[1]-1} (max {max_features_for_evaluation-1})',
                'cv_mean_score': 0.0,
                'test_score': 0.0,
                'selection_time': selection_time,
                'features_too_many': True,
                'max_features_for_evaluation': max_features_for_evaluation-1
            }
        
        # Separate features and target
        X_selected = result_df.drop(target_column, axis=1)
        y = result_df[target_column]
        
        # Determine task type
        task_type = determine_task_type(y)
        
        # Scale features for better model performance
        scaler = StandardScaler()
        X_scaled = pd.DataFrame(
            scaler.fit_transform(X_selected), 
            columns=X_selected.columns, 
            index=X_selected.index
        )
        
        # Choose appropriate model and metric
        if task_type == 'classification':
            model = LogisticRegression(random_state=42, max_iter=1000)
            scoring = 'accuracy'
            model_name = 'Logistic Regression'
        else:
            model = LinearRegression()
            scoring = 'r2'
            model_name = 'Linear Regression'
        
        # Perform cross-validation with timeout protection
        eval_start_time = time.time()
        try:
            cv_scores = cross_val_score(model, X_scaled, y, cv=3, scoring=scoring)  # Reduced CV folds for speed
            
            # Check if evaluation is taking too long
            if time.time() - eval_start_time > timeout:
                return {
                    'combination_name': combination_name,
                    'success': False,
                    'error': f'Evaluation timeout: took longer than {timeout}s',
                    'cv_mean_score': 0.0,
                    'test_score': 0.0,
                    'selection_time': selection_time,
                    'evaluation_timeout': True
                }
        except Exception as e:
            return {
                'combination_name': combination_name,
                'success': False,
                'error': f'CV evaluation failed: {str(e)}',
                'cv_mean_score': 0.0,
                'test_score': 0.0,
                'selection_time': selection_time
            }
        
        # Train model for additional metrics
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X_scaled, y, test_size=0.2, random_state=42, 
                stratify=y if task_type == 'classification' else None
            )
        except Exception as e:
            # Use CV score as test score if train/test split fails
            test_score = cv_scores.mean()
            additional_metrics = {'test_score_fallback': True}
        else:
            # Normal case: train/test split succeeded
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Calculate additional metrics
            if task_type == 'classification':
                test_score = accuracy_score(y_test, y_pred)
                additional_metrics = {
                    'test_accuracy': test_score,
                    'train_accuracy': model.score(X_train, y_train)
                }
            else:
                test_score = r2_score(y_test, y_pred)
                additional_metrics = {
                    'test_r2': test_score,
                    'train_r2': model.score(X_train, y_train),
                    'rmse': np.sqrt(mean_squared_error(y_test, y_pred))
                }
        
        # Calculate feature reduction
        original_features = df.shape[1] - 1  # Subtract target column
        selected_features = X_selected.shape[1]
        feature_reduction = ((original_features - selected_features) / original_features) * 100
        
        results = {
            'combination_name': combination_name,
            'success': True,
            'cv_mean_score': cv_scores.mean(),
            'cv_std_score': cv_scores.std(),
            'test_score': test_score,
            'original_features': original_features,
            'selected_features': selected_features,
            'feature_reduction': feature_reduction,
            'selection_time': selection_time,
            'task_type': task_type,
            'model_name': model_name,
            'scoring_metric': scoring,
            'successful_steps': report['summary']['successful_steps'],
            'total_steps': report['summary']['total_steps'],
            'timeout_steps': report['summary']['timeout_steps'],
            **additional_metrics
        }
        
        if verbose:
            # Note: These will be logged by the main logger in find_best_methods
            pass
        
        return results
        
    except Exception as e:
        if verbose:
            # Note: Errors will be logged by the main logger in find_best_methods
            pass
        
        return {
            'combination_name': combination_name,
            'success': False,
            'error': str(e),
            'cv_mean_score': 0.0,
            'test_score': 0.0,
            'selection_time': 0.0
        }


def find_best_methods(
    df: pd.DataFrame, 
    target_column: str, 
    max_combinations: int = 15,
    timeout: int = 30,
    output_dir: Optional[str] = None,
    max_total_time: Optional[int] = None,  # Maximum total time in seconds (auto-calculated if None)
    prefilter_features: int = 10000,  # Pre-filter to this many features for evaluation
    max_features_for_evaluation: int = 50000  # Maximum features for evaluation (-1 = no limit)
) -> List[Dict[str, Any]]:
    """
    Find the best feature selection method combinations for the given dataset.
    
    Args:
        df: Input DataFrame
        target_column: Target column name
        max_combinations: Maximum number of combinations to test
        timeout: Timeout per method in seconds
        output_dir: Optional output directory (defaults to experiments/best_methods_XXXXX)
        max_total_time: Maximum total time for all combinations (auto-calculated if None)
        prefilter_features: Pre-filter to N features for evaluation (use -1 to disable)
        max_features_for_evaluation: Maximum features for evaluation (use -1 to disable limit)
        
    Returns:
        List of evaluation results, sorted by performance
    """
    
    total_start_time = time.time()
    execution_id = f"best_methods_{int(total_start_time)}"
    
    # Auto-calculate max_total_time if not provided
    if max_total_time is None:
        # Calculate based on: (max_combinations * timeout) + 20% buffer + 60s overhead
        buffer_time = max(60, int(max_combinations * timeout * 0.2))
        max_total_time = max_combinations * timeout + buffer_time
    
    # Validate that total time is sufficient
    minimum_total_time = max_combinations * timeout
    if max_total_time < minimum_total_time:
        # If user provided too low value, warn and adjust
        original_max_total_time = max_total_time
        max_total_time = minimum_total_time + 60  # Add 60s buffer
    
    # Create output directory
    if output_dir is None:
        output_dir = f"experiments/{execution_id}"
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Setup experiment logging for best methods finding
    logger = setup_experiment_logging(execution_id, output_dir, enable_console=True)
    
    logger.info(f"🔍 FINDING BEST FEATURE SELECTION METHODS")
    logger.info("=" * 60)
    logger.info(f"⚡ Execution ID: {execution_id}")
    logger.info(f"📁 Output Dir: {output_dir}")
    logger.info(f"Dataset: {df.shape[0]} samples × {df.shape[1]-1} features")
    logger.info(f"Target: {target_column} ({determine_task_type(df[target_column])})")
    logger.info(f"Testing: {max_combinations} method combinations")
    
    # Log timeout configuration with validation info
    if 'original_max_total_time' in locals():
        logger.warning(f"⚠️  Total timeout {original_max_total_time}s was too low, adjusted to {max_total_time}s")
    
    logger.info(f"Timeout: {timeout}s per method, {max_total_time}s total")
    
    # Show calculation if auto-calculated
    if max_total_time > max_combinations * timeout:
        expected_time = max_combinations * timeout
        buffer_time = max_total_time - expected_time
        logger.info(f"⏱️  Estimated: {expected_time}s needed + {buffer_time}s buffer = {max_total_time}s total")
    
    # Pre-filter dataset if it's too large (unless disabled with -1)
    df_filtered = df.copy()
    if prefilter_features > 0 and df.shape[1] - 1 > prefilter_features:  # Subtract target column
        logger.info(f"⚡ Pre-filtering to {prefilter_features} most variable features for evaluation...")
        
        X_temp = df.drop(target_column, axis=1)
        y_temp = df[target_column]
        
        # Use variance to pre-filter
        variances = X_temp.var()
        top_features = variances.nlargest(prefilter_features).index
        
        df_filtered = X_temp[top_features].copy()
        df_filtered[target_column] = y_temp
        
        logger.info(f"   Pre-filtered: {df.shape[1]-1} → {df_filtered.shape[1]-1} features")
    elif prefilter_features <= 0:
        logger.info(f"⚡ Pre-filtering disabled - using full dataset with {df.shape[1]-1} features")
    
    logger.info("=" * 60)
    
    # Generate method combinations
    is_large_dataset = df.shape[1] > 5000
    combinations = generate_method_combinations(large_dataset=is_large_dataset)[:max_combinations]
    
    results = []
    
    for i, combo in enumerate(combinations, 1):
        # Check total time limit
        if time.time() - total_start_time > max_total_time:
            logger.warning(f"⏰ Stopping after {max_total_time}s total time limit reached")
            break
            
        combo_start_time = time.time()
        logger.info(f"\n{i:2d}. {combo['name']} - {datetime.now().strftime('%H:%M:%S')}")
        logger.info(f"    📝 {combo['description']}")
        
        # Evaluate this combination on the filtered dataset
        result = evaluate_feature_selection_combination(
            df_filtered, target_column, combo['config'], combo['name'], timeout, verbose=True, max_features_for_evaluation=max_features_for_evaluation
        )
        result['description'] = combo['description']
        
        combo_elapsed = time.time() - combo_start_time
        status_emoji = "✅" if result['success'] else "❌"
        logger.info(f"    {status_emoji} Completed in {combo_elapsed:.1f}s (Total: {time.time() - total_start_time:.1f}s)")
        
        results.append(result)
    
    # Sort by performance (CV score)
    successful_results = [r for r in results if r['success']]
    successful_results.sort(key=lambda x: x['cv_mean_score'], reverse=True)
    
    # Print top results
    print_best_results(successful_results, logger)
    
    # Save organized results
    save_best_methods_results_organized(successful_results, df_filtered, target_column, output_dir, execution_id, logger)
    
    # Finalize logging for best methods
    log_file = finalize_experiment_logging()
    
    return successful_results


def print_best_results(results: List[Dict[str, Any]], logger = None, top_n: int = 5):
    """Print the top N best results in a formatted way."""
    
    if logger is None:
        logger = get_experiment_logger(__name__)
    
    logger.info(f"\n🏆 TOP {top_n} BEST METHOD COMBINATIONS")
    logger.info("=" * 70)
    
    if not results:
        logger.warning("❌ No successful results to display")
        return
    
    # Determine task type from first result
    task_type = results[0].get('task_type', 'unknown')
    metric_name = 'Accuracy' if task_type == 'classification' else 'R²'
    
    for i, result in enumerate(results[:top_n], 1):
        logger.info(f"\n{i}. {result['combination_name'].upper()}")
        logger.info(f"   📝 {result['description']}")
        logger.info(f"   🎯 CV {metric_name}: {result['cv_mean_score']:.4f} ± {result['cv_std_score']:.4f}")
        logger.info(f"   📊 Test {metric_name}: {result['test_score']:.4f}")
        logger.info(f"   📉 Features: {result['original_features']} → {result['selected_features']} ({result['feature_reduction']:.1f}% reduction)")
        logger.info(f"   ⏱️  Time: {result['selection_time']:.2f}s")
        logger.info(f"   📋 Steps: {result['successful_steps']}/{result['total_steps']} successful")
    
    # Recommendations
    logger.info(f"\n💡 RECOMMENDATIONS")
    logger.info("=" * 30)
    
    if results:
        best = results[0]
        logger.info(f"🥇 Best Performance: '{best['combination_name']}'")
        logger.info(f"   Score: {best['cv_mean_score']:.4f}, Features: {best['selected_features']}, Time: {best['selection_time']:.1f}s")
        
        # Find best balance (good performance + reasonable features + fast)
        balanced_results = []
        for r in results:
            if (r['cv_mean_score'] >= 0.7 * best['cv_mean_score'] and  # At least 70% of best score
                r['selected_features'] >= 5 and  # At least 5 features
                r['selected_features'] <= r['original_features'] * 0.5 and  # Max 50% of original
                r['selection_time'] <= 60):  # Max 60 seconds
                balanced_results.append(r)
        
        if balanced_results:
            balanced_best = balanced_results[0]
            logger.info(f"⚖️  Best Balance: '{balanced_best['combination_name']}'")
            logger.info(f"   Score: {balanced_best['cv_mean_score']:.4f}, Features: {balanced_best['selected_features']}, Time: {balanced_best['selection_time']:.1f}s")
        
        # Find fastest good method
        fast_results = [r for r in results if r['cv_mean_score'] >= 0.8 * best['cv_mean_score']]
        if fast_results:
            fast_best = min(fast_results, key=lambda x: x['selection_time'])
            logger.info(f"⚡ Fastest Good: '{fast_best['combination_name']}'")
            logger.info(f"   Score: {fast_best['cv_mean_score']:.4f}, Features: {fast_best['selected_features']}, Time: {fast_best['selection_time']:.1f}s")


# save_best_methods_results function moved to src/utils/pipeline_results.py


# save_best_methods_results_organized function moved to src/utils/pipeline_results.py



def demo_pipeline():
    """Demonstrate the pipeline with synthetic data."""
    print("🧪 FEATURE SELECTION PIPELINE DEMONSTRATION")
    print("=" * 60)
    
    # Create synthetic test data
    np.random.seed(42)
    n_samples, n_features = 1000, 100
    
    # Generate features with different characteristics
    X_informative = np.random.randn(n_samples, 20)  # Informative features
    X_noise = np.random.randn(n_samples, 80) * 0.1  # Noise features
    X = np.column_stack([X_informative, X_noise])
    
    # Generate target
    y = (X_informative[:, :5].sum(axis=1) > 0).astype(int)
    
    # Create DataFrame
    feature_names = [f'feature_{i:03d}' for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_names)
    df['target'] = y
    
    print(f"📊 Created synthetic dataset: {n_samples} samples × {n_features} features")
    
    # Test with different configurations
    configs = [
        ('Default Configuration', None),
        ('Preprocessing Only', {'preprocessing': {'enabled': True, 'methods': ['variance_threshold', 'drop_correlation']}}),
        ('Statistical Methods', {'statistical': {'enabled': True, 'methods': ['anova_medium', 'select_percentile_25']}}),
    ]
    
    for config_name, config in configs:
        print(f"\n🔬 Testing: {config_name}")
        print("-" * 40)
        
        try:
            result_df, report = run_feature_selection_pipeline(
                df, 'target',
                methods_to_run=config,
                timeout=30,
                verbose=False
            )
            
            summary = report['summary']
            if summary['success']:
                print(f"✅ Success: {summary['features_original']} → {summary['features_final']} features ({summary['reduction_percentage']:.1f}% reduction)")
                print(f"⏱️  Time: {summary['total_execution_time']:.2f}s")
                print(f"📊 Steps: {summary['successful_steps']}/{summary['total_steps']} successful")
            else:
                print(f"❌ Failed: {summary.get('error', 'Unknown error')}")
                
        except Exception as e:
            print(f"❌ Error: {e}")


def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Final Feature Selection Pipeline')
    parser.add_argument('--demo', action='store_true', help='Run demonstration with synthetic data')
    parser.add_argument('--create-config', action='store_true', help='Create sample configuration file')
    parser.add_argument('--find-best', action='store_true', help='Find best method combinations for your dataset')
    parser.add_argument('--data', type=str, help='Path to CSV data file')
    parser.add_argument('--target', type=str, help='Target column name')
    parser.add_argument('--config', type=str, help='Configuration file path')
    parser.add_argument('--timeout', type=int, default=60, help='Timeout per method (seconds)')
    parser.add_argument('--pipeline', type=str, default='basic', 
                       choices=['basic', 'parallel', 'conditional', 'composite'],
                       help='Pipeline method')
    parser.add_argument('--max-combinations', type=int, default=15, help='Max combinations to test (for --find-best)')
    parser.add_argument('--max-total-time', type=int, help='Max total time for all combinations (auto-calculated if not set)')
    parser.add_argument('--prefilter-features', type=int, default=2000, help='Pre-filter to N features for --find-best (default: 2000, use -1 to disable pre-filtering)')
    parser.add_argument('--max-features-for-evaluation', type=int, default=50000, help='Max features for evaluation (default: 50000, use -1 to disable limit)')
    parser.add_argument('--output-dir', type=str, help='Output directory (defaults to experiments/execution_id)')
    parser.add_argument('--output', type=str, help='Output file for results (legacy, use --output-dir instead)')
    parser.add_argument('--report', type=str, help='Output file for report (legacy, use --output-dir instead)')
    
    args = parser.parse_args()
    
    if args.demo:
        demo_pipeline()
        return
    
    if args.create_config:
        create_sample_config_file()
        return
    
    if args.find_best:
        if not args.data or not args.target:
            print("❌ --find-best requires --data and --target arguments")
            print("Usage: python run_pipeline.py --find-best --data data.csv --target target_column")
            return
        
        try:
            df = pd.read_csv(args.data, index_col=0)
            print(f"📂 Loaded data for best method search: {df.shape}")
            
            # Find best methods
            results = find_best_methods(
                df, args.target,
                max_combinations=args.max_combinations,
                timeout=args.timeout,
                output_dir=args.output_dir,
                max_total_time=args.max_total_time,
                prefilter_features=args.prefilter_features,
                max_features_for_evaluation=args.max_features_for_evaluation
            )
            
            print(f"\n✨ Best method search complete!")
            
        except Exception as e:
            print(f"❌ Error in best method search: {e}")
            return
        
        return
    
    if args.data and args.target:
        # Load data and run pipeline
        try:
            df = pd.read_csv(args.data, index_col=0)
            print(f"📂 Loaded data: {df.shape}")
            
            result_df, report = run_feature_selection_pipeline(
                df, args.target,
                methods_to_run=args.config,
                timeout=args.timeout,
                pipeline_method=args.pipeline,
                output_dir=args.output_dir
            )
            
            # Handle legacy output options (if output_dir wasn't used for auto-save)
            if not args.output_dir and (args.output or args.report):
                if args.output:
                    result_df.to_csv(args.output)
                    print(f"💾 Results saved to {args.output}")
                
                if args.report:
                    save_report(report, args.report)
                    print(f"📋 Report saved to {args.report}")
            elif args.output_dir:
                # Manual save to specified directory
                save_pipeline_results(result_df, report, args.output_dir, verbose=True)
                
        except Exception as e:
            print(f"❌ Error: {e}")
            return
    
    else:
        print("Feature Selection Pipeline")
        print("=" * 50)
        print("\nUsage:")
        print("  python run_pipeline.py --demo                              # Run demonstration")
        print("  python run_pipeline.py --create-config                    # Create sample config")
        print("  python run_pipeline.py --data data.csv --target target    # Run pipeline")
        print("  python run_pipeline.py --find-best --data data.csv --target target  # Find best methods")
        print("\nPython API:")
        print("  from cli.run_pipeline import run_feature_selection_pipeline, find_best_methods")
        print("  result_df, report = run_feature_selection_pipeline(df, 'target_column')")
        print("  best_results = find_best_methods(df, 'target_column')")


if __name__ == "__main__":
    main() 