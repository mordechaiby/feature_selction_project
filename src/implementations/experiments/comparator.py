"""
Experiment comparison and analysis implementations.

This module provides tools for comparing, ranking, and analyzing
experiment results for comprehensive experiment evaluation.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.interfaces.experiment import ExperimentComparator, ExperimentResult
from src.utils.visualization import save_all_plots, set_plot_style


class ExperimentComparator(ExperimentComparator):
    """
    Comprehensive experiment comparator implementation.
    
    This class provides tools for comparing, ranking, and analyzing
    experiment results across multiple metrics and dimensions.
    """
    
    def __init__(self, output_dir: str = "experiment_analysis"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
        
        # Set up plotting style
        set_plot_style()
    
    def compare_experiments(self, results: List[ExperimentResult], 
                           metrics: List[str]) -> pd.DataFrame:
        """
        Compare experiments across specified metrics.
        
        Args:
            results: List of experiment results to compare
            metrics: List of metric names to compare
            
        Returns:
            DataFrame with comparison results
        """
        if not results:
            return pd.DataFrame()
        
        comparison_data = []
        
        for result in results:
            row = {
                'experiment_name': result.experiment_name,
                'status': result.status.value,
                'duration_seconds': result.duration,
                'success': result.success,
                'start_time': result.start_time,
                'end_time': result.end_time
            }
            
            # Add requested metrics
            for metric in metrics:
                row[metric] = result.metrics.get(metric, np.nan)
            
            # Add metadata
            if result.metadata:
                for key, value in result.metadata.items():
                    if isinstance(value, (int, float, str, bool)):
                        row[f'meta_{key}'] = value
            
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        
        # Add derived metrics
        df['success_rate'] = df['success'].astype(float)
        
        # Add rankings for each metric
        for metric in metrics:
            if metric in df.columns:
                df[f'{metric}_rank'] = df[metric].rank(ascending=False, method='min')
        
        # Calculate overall score (weighted average of normalized metrics)
        self._calculate_overall_score(df, metrics)
        
        return df
    
    def _calculate_overall_score(self, df: pd.DataFrame, metrics: List[str],
                                weights: Optional[Dict[str, float]] = None) -> None:
        """
        Calculate overall score for experiments.
        
        Args:
            df: DataFrame with experiment results
            metrics: List of metrics to include in score
            weights: Optional weights for each metric
        """
        if not metrics:
            return
        
        # Default equal weights
        if weights is None:
            weights = {metric: 1.0 for metric in metrics}
        
        # Normalize metrics to 0-1 scale
        normalized_scores = []
        total_weight = 0
        
        for metric in metrics:
            if metric in df.columns and not df[metric].isna().all():
                # Normalize to 0-1 (assuming higher is better)
                metric_values = df[metric].fillna(0)
                if metric_values.max() != metric_values.min():
                    normalized = (metric_values - metric_values.min()) / (metric_values.max() - metric_values.min())
                else:
                    normalized = pd.Series([0.5] * len(metric_values), index=metric_values.index)
                
                weight = weights.get(metric, 1.0)
                normalized_scores.append(normalized * weight)
                total_weight += weight
        
        if normalized_scores and total_weight > 0:
            df['overall_score'] = sum(normalized_scores) / total_weight
            df['overall_rank'] = df['overall_score'].rank(ascending=False, method='min')
        else:
            df['overall_score'] = 0.0
            df['overall_rank'] = 1
    
    def rank_experiments(self, results: List[ExperimentResult], 
                        metric: str, ascending: bool = False) -> List[ExperimentResult]:
        """
        Rank experiments by a specific metric.
        
        Args:
            results: List of experiment results to rank
            metric: Metric name to rank by
            ascending: Whether to rank in ascending order
            
        Returns:
            List of experiment results sorted by the metric
        """
        if not results:
            return results
        
        # Filter results that have the metric
        valid_results = [r for r in results if metric in r.metrics and r.metrics[metric] is not None]
        
        if not valid_results:
            self.logger.warning(f"No experiments found with metric: {metric}")
            return results
        
        # Sort by metric
        sorted_results = sorted(
            valid_results, 
            key=lambda r: r.metrics[metric], 
            reverse=not ascending
        )
        
        # Add results without the metric at the end
        invalid_results = [r for r in results if metric not in r.metrics or r.metrics[metric] is None]
        
        return sorted_results + invalid_results
    
    def find_best_experiment(self, results: List[ExperimentResult], 
                            metric: str, ascending: bool = False) -> Optional[ExperimentResult]:
        """
        Find the best experiment based on a specific metric.
        
        Args:
            results: List of experiment results
            metric: Metric name to optimize
            ascending: Whether lower values are better
            
        Returns:
            Best experiment result or None if not found
        """
        ranked_results = self.rank_experiments(results, metric, ascending)
        
        if ranked_results and metric in ranked_results[0].metrics:
            return ranked_results[0]
        
        return None
    
    def generate_report(self, results: List[ExperimentResult], 
                       output_path: str) -> None:
        """
        Generate a comprehensive experiment report.
        
        Args:
            results: List of experiment results
            output_path: Path to save the report
        """
        if not results:
            self.logger.warning("No results to generate report")
            return
        
        # Extract all metrics
        all_metrics = set()
        for result in results:
            all_metrics.update(result.metrics.keys())
        
        metrics_list = list(all_metrics)
        
        # Create comparison DataFrame
        comparison_df = self.compare_experiments(results, metrics_list)
        
        # Generate report
        report_lines = []
        report_lines.append("# Experiment Analysis Report")
        report_lines.append(f"Generated on: {pd.Timestamp.now()}")
        report_lines.append(f"Total experiments: {len(results)}")
        report_lines.append("")
        
        # Summary statistics
        report_lines.append("## Summary Statistics")
        successful_experiments = sum(1 for r in results if r.success)
        report_lines.append(f"- Successful experiments: {successful_experiments}/{len(results)} ({successful_experiments/len(results)*100:.1f}%)")
        
        if comparison_df['duration_seconds'].notna().any():
            avg_duration = comparison_df['duration_seconds'].mean()
            report_lines.append(f"- Average duration: {avg_duration:.2f} seconds")
        
        report_lines.append("")
        
        # Best experiments by metric
        report_lines.append("## Best Experiments by Metric")
        for metric in metrics_list:
            best_exp = self.find_best_experiment(results, metric)
            if best_exp:
                report_lines.append(f"- **{metric}**: {best_exp.experiment_name} ({best_exp.metrics[metric]:.4f})")
        
        report_lines.append("")
        
        # Detailed comparison table
        report_lines.append("## Detailed Comparison")
        report_lines.append("```")
        report_lines.append(comparison_df.to_string(index=False))
        report_lines.append("```")
        
        # Save report
        with open(output_path, 'w') as f:
            f.write('\n'.join(report_lines))
        
        # Generate visualizations
        self._generate_visualizations(comparison_df, metrics_list)
        
        self.logger.info(f"Generated experiment report: {output_path}")
    
    def _generate_visualizations(self, df: pd.DataFrame, metrics: List[str]) -> None:
        """
        Generate visualization plots for experiment comparison.
        
        Args:
            df: DataFrame with experiment comparison data
            metrics: List of metrics to visualize
        """
        try:
            # 1. Success rate visualization
            if 'success' in df.columns:
                plt.figure(figsize=(10, 6))
                success_counts = df['success'].value_counts()
                plt.pie(success_counts.values, labels=['Failed', 'Success'], autopct='%1.1f%%')
                plt.title('Experiment Success Rate')
                plt.savefig(self.output_dir / 'success_rate.png', dpi=300, bbox_inches='tight')
                plt.close()
            
            # 2. Duration comparison
            if 'duration_seconds' in df.columns and df['duration_seconds'].notna().any():
                plt.figure(figsize=(12, 6))
                df_sorted = df.sort_values('duration_seconds')
                plt.bar(range(len(df_sorted)), df_sorted['duration_seconds'])
                plt.xticks(range(len(df_sorted)), df_sorted['experiment_name'], rotation=45)
                plt.ylabel('Duration (seconds)')
                plt.title('Experiment Duration Comparison')
                plt.tight_layout()
                plt.savefig(self.output_dir / 'duration_comparison.png', dpi=300, bbox_inches='tight')
                plt.close()
            
            # 3. Metrics comparison heatmap
            if metrics:
                metric_cols = [col for col in metrics if col in df.columns]
                if metric_cols:
                    plt.figure(figsize=(12, 8))
                    metric_data = df[['experiment_name'] + metric_cols].set_index('experiment_name')
                    
                    # Normalize for better visualization
                    metric_data_norm = metric_data.div(metric_data.max(), axis=1)
                    
                    sns.heatmap(metric_data_norm.T, annot=True, cmap='viridis', fmt='.3f')
                    plt.title('Normalized Metrics Comparison')
                    plt.tight_layout()
                    plt.savefig(self.output_dir / 'metrics_heatmap.png', dpi=300, bbox_inches='tight')
                    plt.close()
            
            # 4. Overall score ranking
            if 'overall_score' in df.columns:
                plt.figure(figsize=(12, 6))
                df_sorted = df.sort_values('overall_score', ascending=False)
                bars = plt.bar(range(len(df_sorted)), df_sorted['overall_score'])
                plt.xticks(range(len(df_sorted)), df_sorted['experiment_name'], rotation=45)
                plt.ylabel('Overall Score')
                plt.title('Overall Experiment Ranking')
                
                # Color bars based on success
                for i, (_, row) in enumerate(df_sorted.iterrows()):
                    if row['success']:
                        bars[i].set_color('green')
                    else:
                        bars[i].set_color('red')
                
                plt.tight_layout()
                plt.savefig(self.output_dir / 'overall_ranking.png', dpi=300, bbox_inches='tight')
                plt.close()
            
            # 5. Metric correlation matrix
            if len(metrics) > 1:
                metric_cols = [col for col in metrics if col in df.columns and df[col].notna().any()]
                if len(metric_cols) > 1:
                    plt.figure(figsize=(10, 8))
                    correlation_matrix = df[metric_cols].corr()
                    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0)
                    plt.title('Metric Correlation Matrix')
                    plt.tight_layout()
                    plt.savefig(self.output_dir / 'metric_correlation.png', dpi=300, bbox_inches='tight')
                    plt.close()
            
            self.logger.info(f"Generated visualizations in: {self.output_dir}")
            
        except Exception as e:
            self.logger.error(f"Failed to generate visualizations: {e}")
    
    def get_statistical_summary(self, results: List[ExperimentResult]) -> Dict[str, Any]:
        """
        Get statistical summary of experiment results.
        
        Args:
            results: List of experiment results
            
        Returns:
            Dictionary with statistical summary
        """
        if not results:
            return {}
        
        # Extract all metrics
        all_metrics = set()
        for result in results:
            all_metrics.update(result.metrics.keys())
        
        summary = {
            'total_experiments': len(results),
            'successful_experiments': sum(1 for r in results if r.success),
            'failed_experiments': sum(1 for r in results if not r.success),
            'success_rate': sum(1 for r in results if r.success) / len(results),
            'metrics': {}
        }
        
        # Calculate statistics for each metric
        for metric in all_metrics:
            values = [r.metrics[metric] for r in results if metric in r.metrics and r.metrics[metric] is not None]
            
            if values:
                summary['metrics'][metric] = {
                    'count': len(values),
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'median': np.median(values),
                    'q25': np.percentile(values, 25),
                    'q75': np.percentile(values, 75)
                }
        
        # Duration statistics
        durations = [r.duration for r in results if r.duration is not None]
        if durations:
            summary['duration_stats'] = {
                'mean': np.mean(durations),
                'std': np.std(durations),
                'min': np.min(durations),
                'max': np.max(durations),
                'median': np.median(durations)
            }
        
        return summary
    
    def compare_experiment_groups(self, results: List[ExperimentResult], 
                                 group_by: str) -> pd.DataFrame:
        """
        Compare experiments grouped by a specific attribute.
        
        Args:
            results: List of experiment results
            group_by: Attribute to group by (from metadata)
            
        Returns:
            DataFrame with grouped comparison
        """
        if not results:
            return pd.DataFrame()
        
        # Extract all metrics
        all_metrics = set()
        for result in results:
            all_metrics.update(result.metrics.keys())
        
        # Group experiments
        groups = {}
        for result in results:
            group_value = result.metadata.get(group_by, 'unknown')
            if group_value not in groups:
                groups[group_value] = []
            groups[group_value].append(result)
        
        # Calculate group statistics
        group_stats = []
        for group_name, group_results in groups.items():
            stats = {
                'group': group_name,
                'count': len(group_results),
                'success_rate': sum(1 for r in group_results if r.success) / len(group_results)
            }
            
            # Add metric statistics
            for metric in all_metrics:
                values = [r.metrics[metric] for r in group_results 
                         if metric in r.metrics and r.metrics[metric] is not None]
                if values:
                    stats[f'{metric}_mean'] = np.mean(values)
                    stats[f'{metric}_std'] = np.std(values)
                    stats[f'{metric}_best'] = np.max(values)  # Assuming higher is better
            
            group_stats.append(stats)
        
        return pd.DataFrame(group_stats) 