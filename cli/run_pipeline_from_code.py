#!/usr/bin/env python3
"""
Example: Running the Pipeline from Python Code

This example shows how to use the run_pipeline.py functionality
directly from within your Python code instead of using the command line.
"""

import pandas as pd
from cli.run_pipeline import run_feature_selection_pipeline, find_best_methods
from src.utils.logging import setup_experiment_logging, finalize_experiment_logging

def main():
    """Example of running the pipeline from Python code."""
    
    # Setup experiment logging (optional - the pipeline will set up its own if not provided)
    experiment_id = "manual_pipeline_example"
    logger = setup_experiment_logging(experiment_id, f"experiments/{experiment_id}/", enable_console=True)
    
    # 1. Load your data
    logger.info("📂 Loading SCANB data...")
    df = pd.read_csv('data/prepared_data/scanb_categorical.csv', index_col=0)
    logger.info(f"   Loaded: {df.shape[0]} samples × {df.shape[1]} features")
    
    # 2. Define custom configuration (just like your test case)
    custom_config = {
        'preprocessing': {
            'enabled': True,
            'methods': ['variance_threshold', 'drop_missing', 'drop_correlation'],
            'description': 'Basic data cleanup and preprocessing'
        },
        'statistical': {
            'enabled': False,  # Disable for this example
            'methods': [],
            'description': 'Statistical methods (disabled)'
        },
        'model_based': {
            'enabled': False,  # Disable for this example
            'methods': [],
            'description': 'Model-based methods (disabled)'
        },
        'dimensionality': {
            'enabled': False,  # Disable for this example
            'methods': [],
            'description': 'Dimensionality reduction (disabled)'
        },
        'sequential': {
            'enabled': False,  # Disable for this example
            'methods': [],
            'description': 'Sequential methods (disabled)'
        },
        'wrapper': {
            'enabled': False,  # Disable for this example
            'methods': [],
            'description': 'Wrapper methods (disabled)'
        }
    }
    
    # 3. Run the pipeline directly from code
    logger.info("\n🚀 Running feature selection pipeline...")
    result_df, report = run_feature_selection_pipeline(
        df=df,
        y_column='PAM50',
        methods_to_run=custom_config,
        timeout=5,  # 5 second timeout like your test
        pipeline_method='basic',
        verbose=True  # Set to False if you want less output
    )
    
    # 4. Analyze the results
    logger.info("\n📊 Analysis of Results:")
    logger.info(f"   Original features: {df.shape[1] - 1}")
    logger.info(f"   Selected features: {result_df.shape[1] - 1}")
    logger.info(f"   Reduction: {report['summary']['reduction_percentage']:.1f}%")
    logger.info(f"   Execution time: {report['summary']['total_execution_time']:.2f}s")
    logger.info(f"   Success rate: {report['summary']['successful_steps']}/{report['summary']['total_steps']}")
    
    # 5. Access step-by-step details
    logger.info(f"\n🔍 Step-by-Step Results:")
    for i, step in enumerate(report['step_reports'], 1):
        status_emoji = "✅" if step['success'] else "⏰" if step['timeout'] else "❌"
        logger.info(f"   {i}. {step['step_name']}: {status_emoji} {step['status']} ({step['execution_time']:.2f}s)")
    
    # 6. Check where results were saved
    logger.info(f"\n📁 Results automatically saved to: {report['output_directory']}")
    if 'log_file' in report:
        logger.info(f"📋 Pipeline logs saved to: {report['log_file']}")
    
    # 7. Use the result DataFrame for further analysis
    logger.info(f"\n🎯 Final dataset shape: {result_df.shape}")
    logger.info(f"   Target distribution: {result_df['PAM50'].value_counts().to_dict()}")
    
    # 8. Optional: Find best methods for comparison (uncomment to run)
    logger.info(f"\n🔍 Finding best methods for this dataset...")
    best_results = find_best_methods(
        df, 'PAM50', 
        max_combinations=3,  # Small number for demo
        timeout=10,
        prefilter_features=1000,  # Pre-filter for large datasets
        max_features_for_evaluation=50000,  # Max features for evaluation (-1 = no limit)
        output_dir=None  # Will auto-create organized folder
    )
    
    if best_results:
        logger.info(f"\n🏆 Best method found: {best_results[0]['combination_name']}")
        logger.info(f"   Score: {best_results[0]['cv_mean_score']:.4f}")
        logger.info(f"   Features: {best_results[0]['selected_features']}")
        logger.info(f"   Time: {best_results[0]['selection_time']:.1f}s")
        logger.info(f"\n💡 The best config has been saved to experiments/best_methods_XXXXX/")
        logger.info(f"   You can reuse it with: --config experiments/best_methods_XXXXX/best_methods_XXXXX_best_config.yaml")
    
    # Finalize our manual logging (pipeline logging is handled separately)
    finalize_experiment_logging()
    
    return result_df, report

if __name__ == "__main__":
    result_df, report = main()
    # Note: Final completion message will be in the experiment log files 