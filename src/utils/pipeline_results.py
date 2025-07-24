"""
Pipeline results saving utilities.

This module provides utilities for saving pipeline execution results
in various formats including CSV, JSON, YAML, and human-readable summaries.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import yaml

from .method_combinations import generate_method_combinations


def save_report(report: Dict[str, Any], output_path: str):
    """
    Save the pipeline report to a file.

    Args:
        report: Report dictionary to save
        output_path: Path where to save the report
    """
    output_file = Path(output_path)

    if output_file.suffix.lower() == ".json":
        with open(output_file, "w") as f:
            json.dump(report, f, indent=2, default=str)
    elif output_file.suffix.lower() in [".yaml", ".yml"]:
        with open(output_file, "w") as f:
            yaml.dump(report, f, default_flow_style=False)
    else:
        # Default to JSON
        with open(output_file.with_suffix(".json"), "w") as f:
            json.dump(report, f, indent=2, default=str)


def save_pipeline_results(
    result_df: pd.DataFrame, report: Dict[str, Any], output_dir: str, logger=None
):
    """
    Save pipeline results to organized output directory.

    Args:
        result_df: Result DataFrame
        report: Pipeline execution report
        output_dir: Output directory path
        logger: Logger instance for logging save information
    """
    output_path = Path(output_dir)
    execution_id = report["execution_id"]

    # Save results CSV
    results_file = output_path / f"{execution_id}_results.csv"
    result_df.to_csv(results_file, index=True)

    # Save detailed report
    report_file = output_path / f"{execution_id}_report.json"
    save_report(report, str(report_file))

    # Save configuration for reproducibility
    if "configuration" in report:
        config_file = output_path / f"{execution_id}_config.yaml"
        with open(config_file, "w") as f:
            yaml.dump(report["configuration"], f, default_flow_style=False)

    # Save summary report (human-readable)
    summary_file = output_path / f"{execution_id}_summary.txt"
    with open(summary_file, "w") as f:
        f.write(f"Feature Selection Pipeline Summary\n")
        f.write(f"={'=' * 50}\n\n")
        f.write(f"Execution ID: {execution_id}\n")
        f.write(f"Start Time: {report['start_time']}\n")
        f.write(f"Output Directory: {output_dir}\n\n")

        if "input_info" in report:
            info = report["input_info"]
            f.write(f"Input Dataset:\n")
            f.write(f"  Samples: {info.get('n_samples', 'unknown')}\n")
            f.write(f"  Features: {info.get('n_features', 'unknown')}\n")
            f.write(
                f"  Target: {info.get('target_column', 'unknown')} ({info.get('task_type', 'unknown')})\n\n"
            )

        if "summary" in report and report["summary"]:
            summary = report["summary"]
            f.write(f"Results:\n")
            f.write(f"  Success: {summary.get('success', 'unknown')}\n")
            f.write(f"  Total Time: {summary.get('total_execution_time', 0):.2f}s\n")
            f.write(
                f"  Features: {summary.get('features_original', 0)} → {summary.get('features_final', 0)}\n"
            )
            f.write(f"  Reduction: {summary.get('reduction_percentage', 0):.1f}%\n")
            f.write(
                f"  Steps: {summary.get('successful_steps', 0)}/{summary.get('total_steps', 0)} successful\n"
            )
            f.write(f"  Timeouts: {summary.get('timeout_steps', 0)}\n")
            f.write(f"  Failed: {summary.get('failed_steps', 0)}\n\n")

        if "step_reports" in report:
            f.write(f"Step Details:\n")
            for i, step in enumerate(report["step_reports"], 1):
                f.write(
                    f"  {i}. {step['step_name']}: {step['status']} ({step['execution_time']:.2f}s)\n"
                )

    if logger:
        logger.info(f"\n📁 Results saved to: {output_dir}")
        logger.info(f"  📊 Data: {results_file.name}")
        logger.info(f"  📋 Report: {report_file.name}")
        logger.info(f"  🔧 Config: {config_file.name}")
        logger.info(f"  📝 Summary: {summary_file.name}")

    return {
        "results_file": str(results_file),
        "report_file": str(report_file),
        "config_file": str(config_file),
        "summary_file": str(summary_file),
    }


def save_best_methods_results(results: List[Dict[str, Any]], output_file: str):
    """
    Save best methods results to CSV file (legacy function).

    Args:
        results: List of evaluation results
        output_file: Output file path
    """

    if not results:
        print("❌ No results to save")
        return

    # Convert to DataFrame
    df_results = pd.DataFrame(results)

    # Select key columns for the CSV
    key_columns = [
        "combination_name",
        "description",
        "cv_mean_score",
        "cv_std_score",
        "test_score",
        "original_features",
        "selected_features",
        "feature_reduction",
        "selection_time",
        "task_type",
        "successful_steps",
        "total_steps",
        "timeout_steps",
        "success",
    ]

    # Include additional metrics if they exist
    for col in ["test_accuracy", "train_accuracy", "test_r2", "train_r2", "rmse"]:
        if col in df_results.columns:
            key_columns.append(col)

    df_export = df_results[key_columns]
    df_export.to_csv(output_file, index=False)

    print(f"\n💾 Best methods results saved to: {output_file}")


def save_best_methods_results_organized(
    results: List[Dict[str, Any]],
    df_filtered: pd.DataFrame,
    target_column: str,
    output_dir: str,
    execution_id: str,
    logger=None,
):
    """
    Save best methods results in organized format with best config and sample data.

    Args:
        results: List of evaluation results
        df_filtered: The filtered dataset used for evaluation
        target_column: Target column name
        output_dir: Output directory path
        execution_id: Execution ID for file naming
        logger: Logger instance for logging save information
    """

    if not results:
        if logger:
            logger.warning("❌ No results to save")
        return

    output_path = Path(output_dir)

    # 1. Save detailed results CSV
    results_file = output_path / f"{execution_id}_comparison.csv"
    df_results = pd.DataFrame(results)

    # Select key columns for the CSV
    key_columns = [
        "combination_name",
        "description",
        "cv_mean_score",
        "cv_std_score",
        "test_score",
        "original_features",
        "selected_features",
        "feature_reduction",
        "selection_time",
        "task_type",
        "successful_steps",
        "total_steps",
        "timeout_steps",
        "success",
    ]

    # Include additional metrics if they exist
    for col in ["test_accuracy", "train_accuracy", "test_r2", "train_r2", "rmse"]:
        if col in df_results.columns:
            key_columns.append(col)

    df_export = df_results[key_columns]
    df_export.to_csv(results_file, index=False)

    # 2. Save best method configuration as YAML
    if results:
        best_result = results[0]  # Results are sorted by performance

        # Get the configuration from the generate_method_combinations
        combinations = generate_method_combinations(large_dataset=df_filtered.shape[1] > 5000)
        best_config = None

        for combo in combinations:
            if combo["name"] == best_result["combination_name"]:
                best_config = combo["config"]
                break

        if best_config:
            config_file = output_path / f"{execution_id}_best_config.yaml"

            # Use the direct config structure (compatible with --config parameter)
            # Add metadata as comments at the top of the file
            config_content = f"""# Best Feature Selection Configuration
# Generated by: {execution_id}
# Best Method: {best_result['combination_name']}
# Description: {best_result['description']}
# Performance: CV Score = {best_result['cv_mean_score']:.4f} ± {best_result['cv_std_score']:.4f}
# Test Score: {best_result['test_score']:.4f}
# Features: {best_result['original_features']} → {best_result['selected_features']} ({best_result['feature_reduction']:.1f}% reduction)
# Execution Time: {best_result['selection_time']:.2f}s
# Dataset: {df_filtered.shape[0]} samples × {df_filtered.shape[1]-1} features
# Target: {target_column} ({best_result['task_type']})
# 
# Usage: python cli/run_pipeline.py --data your_data.csv --target {target_column} --config {config_file.name}

"""

            with open(config_file, "w") as f:
                f.write(config_content)
                yaml.dump(best_config, f, default_flow_style=False, indent=2)

            # Also save detailed metadata in a separate file
            metadata_file = output_path / f"{execution_id}_metadata.yaml"
            metadata = {
                "execution_id": execution_id,
                "best_method": best_result["combination_name"],
                "description": best_result["description"],
                "performance": {
                    "cv_score": float(best_result["cv_mean_score"]),
                    "cv_std": float(best_result["cv_std_score"]),
                    "test_score": float(best_result["test_score"]),
                    "features_selected": int(best_result["selected_features"]),
                    "feature_reduction_pct": float(best_result["feature_reduction"]),
                    "execution_time_seconds": float(best_result["selection_time"]),
                },
                "dataset_info": {
                    "target_column": target_column,
                    "n_samples": int(df_filtered.shape[0]),
                    "n_features_evaluated": int(df_filtered.shape[1] - 1),
                    "task_type": best_result["task_type"],
                },
            }

            with open(metadata_file, "w") as f:
                yaml.dump(metadata, f, default_flow_style=False, indent=2)

        # 3. Save sample of filtered dataset used for evaluation
        sample_file = output_path / f"{execution_id}_filtered_sample.csv"
        # Save a sample of the filtered dataset (max 100 rows for reference)
        sample_size = min(100, df_filtered.shape[0])
        df_sample = df_filtered.sample(n=sample_size, random_state=42)
        df_sample.to_csv(sample_file, index=True)

    # 4. Save human-readable summary
    summary_file = output_path / f"{execution_id}_summary.txt"
    with open(summary_file, "w") as f:
        f.write(f"Best Feature Selection Methods Comparison\n")
        f.write(f"={'=' * 50}\n\n")
        f.write(f"Execution ID: {execution_id}\n")
        f.write(f"Target Column: {target_column}\n")
        f.write(f"Dataset: {df_filtered.shape[0]} samples × {df_filtered.shape[1]-1} features\n")
        f.write(f"Methods Tested: {len(results)}\n")
        f.write(f"Successful: {len([r for r in results if r['success']])}\n\n")

        if results:
            f.write(f"🏆 BEST METHOD: {results[0]['combination_name']}\n")
            f.write(f"Description: {results[0]['description']}\n")
            f.write(
                f"Performance: {results[0]['cv_mean_score']:.4f} ± {results[0]['cv_std_score']:.4f}\n"
            )
            f.write(f"Features Selected: {results[0]['selected_features']}\n")
            f.write(f"Reduction: {results[0]['feature_reduction']:.1f}%\n")
            f.write(f"Execution Time: {results[0]['selection_time']:.2f}s\n\n")

            f.write(f"All Results (sorted by performance):\n")
            f.write(f"-" * 40 + "\n")
            for i, result in enumerate(results, 1):
                status = "✅" if result["success"] else "❌"
                f.write(
                    f"{i:2d}. {status} {result['combination_name']}: {result.get('cv_mean_score', 0):.4f}\n"
                )

    if logger:
        logger.info(f"\n📁 Best methods results saved to: {output_dir}")
        logger.info(f"  📊 Comparison: {results_file.name}")
        if results and best_config:
            logger.info(f"  🏆 Best Config: {config_file.name} (ready to use with --config)")
            logger.info(f"  📋 Summary: {summary_file.name}")
            logger.info(f"  📋 Metadata: {metadata_file.name}")
            logger.info(f"  🔬 Sample Data: {sample_file.name}")

    return {
        "results_file": str(results_file),
        "config_file": str(config_file) if results and best_config else None,
        "metadata_file": str(metadata_file) if results and best_config else None,
        "summary_file": str(summary_file),
        "sample_file": str(sample_file) if results else None,
    }
