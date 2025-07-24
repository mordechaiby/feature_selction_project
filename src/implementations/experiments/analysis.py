"""
Experiment analysis implementations for the feature selection system.

This module provides advanced analysis tools for experiment evaluation,
insights generation, and performance understanding.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix

from src.interfaces.experiment import ExperimentResult
from src.utils.visualization import set_plot_style


class ExperimentAnalyzer:
    """
    Comprehensive experiment analyzer for insights and evaluation.
    
    This class provides advanced analysis capabilities for understanding
    experiment results, identifying patterns, and generating insights.
    """
    
    def __init__(self, output_dir: str = "experiment_analysis"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)
        
        # Set up plotting style
        set_plot_style()
    
    def analyze_experiment_trends(self, results: List[ExperimentResult],
                                 time_window: str = 'day') -> Dict[str, Any]:
        """
        Analyze trends in experiment results over time.
        
        Args:
            results: List of experiment results
            time_window: Time window for aggregation ('hour', 'day', 'week')
            
        Returns:
            Dictionary with trend analysis
        """
        if not results:
            return {}
        
        # Convert to DataFrame
        data = []
        for result in results:
            data.append({
                'experiment_name': result.experiment_name,
                'start_time': result.start_time,
                'success': result.success,
                'duration': result.duration,
                **result.metrics
            })
        
        df = pd.DataFrame(data)
        df['start_time'] = pd.to_datetime(df['start_time'])
        
        # Group by time window
        if time_window == 'hour':
            df['time_group'] = df['start_time'].dt.floor('H')
        elif time_window == 'day':
            df['time_group'] = df['start_time'].dt.floor('D')
        elif time_window == 'week':
            df['time_group'] = df['start_time'].dt.floor('W')
        else:
            raise ValueError(f"Invalid time_window: {time_window}")
        
        # Calculate trends
        trends = {}
        
        # Success rate trend
        success_trend = df.groupby('time_group')['success'].agg(['mean', 'count']).reset_index()
        trends['success_rate'] = {
            'data': success_trend.to_dict('records'),
            'correlation': self._calculate_time_correlation(success_trend, 'mean'),
            'trend': 'improving' if success_trend['mean'].corr(range(len(success_trend))) > 0 else 'declining'
        }
        
        # Duration trend
        duration_trend = df.groupby('time_group')['duration'].agg(['mean', 'std', 'count']).reset_index()
        trends['duration'] = {
            'data': duration_trend.to_dict('records'),
            'correlation': self._calculate_time_correlation(duration_trend, 'mean'),
            'trend': 'improving' if duration_trend['mean'].corr(range(len(duration_trend))) < 0 else 'declining'
        }
        
        # Metric trends
        metric_columns = [col for col in df.columns if col not in ['experiment_name', 'start_time', 'success', 'duration', 'time_group']]
        
        for metric in metric_columns:
            if df[metric].notna().any():
                metric_trend = df.groupby('time_group')[metric].agg(['mean', 'std', 'count']).reset_index()
                trends[metric] = {
                    'data': metric_trend.to_dict('records'),
                    'correlation': self._calculate_time_correlation(metric_trend, 'mean'),
                    'trend': 'improving' if metric_trend['mean'].corr(range(len(metric_trend))) > 0 else 'declining'
                }
        
        return trends
    
    def _calculate_time_correlation(self, trend_data: pd.DataFrame, value_col: str) -> float:
        """Calculate correlation between time and metric values."""
        if len(trend_data) < 2:
            return 0.0
        
        return trend_data[value_col].corr(range(len(trend_data)))
    
    def identify_experiment_patterns(self, results: List[ExperimentResult]) -> Dict[str, Any]:
        """
        Identify patterns in experiment configurations and results.
        
        Args:
            results: List of experiment results
            
        Returns:
            Dictionary with identified patterns
        """
        if not results:
            return {}
        
        patterns = {}
        
        # Extract configuration patterns
        config_patterns = self._analyze_config_patterns(results)
        patterns['configuration_patterns'] = config_patterns
        
        # Performance patterns
        performance_patterns = self._analyze_performance_patterns(results)
        patterns['performance_patterns'] = performance_patterns
        
        # Failure patterns
        failure_patterns = self._analyze_failure_patterns(results)
        patterns['failure_patterns'] = failure_patterns
        
        return patterns
    
    def _analyze_config_patterns(self, results: List[ExperimentResult]) -> Dict[str, Any]:
        """Analyze patterns in experiment configurations."""
        config_data = []
        
        for result in results:
            if result.metadata:
                config_row = {'success': result.success}
                config_row.update(result.metadata)
                config_data.append(config_row)
        
        if not config_data:
            return {}
        
        df = pd.DataFrame(config_data)
        
        patterns = {}
        
        # Find parameters that correlate with success
        success_correlations = {}
        for col in df.columns:
            if col != 'success' and pd.api.types.is_numeric_dtype(df[col]):
                correlation = df[col].corr(df['success'].astype(int))
                if not np.isnan(correlation):
                    success_correlations[col] = correlation
        
        patterns['success_correlations'] = dict(sorted(success_correlations.items(), key=lambda x: abs(x[1]), reverse=True))
        
        # Find most common successful configurations
        successful_configs = df[df['success'] == True]
        if len(successful_configs) > 0:
            common_configs = {}
            for col in successful_configs.columns:
                if col != 'success':
                    value_counts = successful_configs[col].value_counts()
                    if len(value_counts) > 0:
                        common_configs[col] = value_counts.head(3).to_dict()
            
            patterns['common_successful_configs'] = common_configs
        
        return patterns
    
    def _analyze_performance_patterns(self, results: List[ExperimentResult]) -> Dict[str, Any]:
        """Analyze patterns in experiment performance."""
        performance_data = []
        
        for result in results:
            if result.success and result.metrics:
                row = {'duration': result.duration}
                row.update(result.metrics)
                performance_data.append(row)
        
        if not performance_data:
            return {}
        
        df = pd.DataFrame(performance_data)
        
        patterns = {}
        
        # Metric correlations
        correlation_matrix = df.corr()
        patterns['metric_correlations'] = correlation_matrix.to_dict()
        
        # Performance clusters
        if len(df) > 5:
            # Use PCA for dimensionality reduction
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 1:
                pca = PCA(n_components=min(2, len(numeric_cols)))
                pca_data = pca.fit_transform(df[numeric_cols].fillna(0))
                
                # Cluster experiments
                n_clusters = min(3, len(df) // 2)
                if n_clusters > 1:
                    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
                    clusters = kmeans.fit_predict(pca_data)
                    
                    # Analyze cluster characteristics
                    cluster_analysis = {}
                    for i in range(n_clusters):
                        cluster_data = df[clusters == i]
                        cluster_analysis[f'cluster_{i}'] = {
                            'size': len(cluster_data),
                            'characteristics': cluster_data.mean().to_dict()
                        }
                    
                    patterns['performance_clusters'] = cluster_analysis
        
        return patterns
    
    def _analyze_failure_patterns(self, results: List[ExperimentResult]) -> Dict[str, Any]:
        """Analyze patterns in experiment failures."""
        failed_results = [r for r in results if not r.success]
        
        if not failed_results:
            return {'total_failures': 0}
        
        patterns = {
            'total_failures': len(failed_results),
            'failure_rate': len(failed_results) / len(results)
        }
        
        # Error analysis
        error_counts = {}
        for result in failed_results:
            if result.error:
                error_type = result.error.split(':')[0] if ':' in result.error else result.error
                error_counts[error_type] = error_counts.get(error_type, 0) + 1
        
        patterns['error_types'] = dict(sorted(error_counts.items(), key=lambda x: x[1], reverse=True))
        
        # Duration analysis for failures
        failure_durations = [r.duration for r in failed_results if r.duration]
        if failure_durations:
            patterns['failure_duration_stats'] = {
                'mean': np.mean(failure_durations),
                'std': np.std(failure_durations),
                'median': np.median(failure_durations)
            }
        
        return patterns
    
    def generate_performance_report(self, results: List[ExperimentResult],
                                   baseline_metric: str = 'accuracy') -> Dict[str, Any]:
        """
        Generate comprehensive performance report.
        
        Args:
            results: List of experiment results
            baseline_metric: Metric to use as baseline
            
        Returns:
            Performance report dictionary
        """
        if not results:
            return {}
        
        report = {
            'summary': self._generate_summary_stats(results),
            'baseline_analysis': self._analyze_baseline_performance(results, baseline_metric),
            'statistical_tests': self._perform_statistical_tests(results),
            'recommendations': self._generate_recommendations(results)
        }
        
        return report
    
    def _generate_summary_stats(self, results: List[ExperimentResult]) -> Dict[str, Any]:
        """Generate summary statistics for experiments."""
        successful_results = [r for r in results if r.success]
        
        summary = {
            'total_experiments': len(results),
            'successful_experiments': len(successful_results),
            'success_rate': len(successful_results) / len(results) if results else 0,
            'avg_duration': np.mean([r.duration for r in results if r.duration]),
            'total_duration': sum([r.duration for r in results if r.duration])
        }
        
        # Metric statistics
        if successful_results:
            all_metrics = set()
            for result in successful_results:
                all_metrics.update(result.metrics.keys())
            
            metric_stats = {}
            for metric in all_metrics:
                values = [r.metrics[metric] for r in successful_results if metric in r.metrics]
                if values:
                    metric_stats[metric] = {
                        'mean': np.mean(values),
                        'std': np.std(values),
                        'min': np.min(values),
                        'max': np.max(values),
                        'median': np.median(values)
                    }
            
            summary['metric_statistics'] = metric_stats
        
        return summary
    
    def _analyze_baseline_performance(self, results: List[ExperimentResult], 
                                    baseline_metric: str) -> Dict[str, Any]:
        """Analyze performance relative to baseline."""
        successful_results = [r for r in results if r.success and baseline_metric in r.metrics]
        
        if not successful_results:
            return {'error': f'No successful results with metric {baseline_metric}'}
        
        values = [r.metrics[baseline_metric] for r in successful_results]
        
        # Calculate baseline (median performance)
        baseline_value = np.median(values)
        
        # Categorize experiments
        above_baseline = [r for r in successful_results if r.metrics[baseline_metric] > baseline_value]
        below_baseline = [r for r in successful_results if r.metrics[baseline_metric] < baseline_value]
        
        analysis = {
            'baseline_value': baseline_value,
            'above_baseline': len(above_baseline),
            'below_baseline': len(below_baseline),
            'improvement_rate': len(above_baseline) / len(successful_results),
            'best_performance': max(values),
            'worst_performance': min(values),
            'performance_range': max(values) - min(values)
        }
        
        return analysis
    
    def _perform_statistical_tests(self, results: List[ExperimentResult]) -> Dict[str, Any]:
        """Perform statistical tests on experiment results."""
        successful_results = [r for r in results if r.success]
        
        if len(successful_results) < 3:
            return {'error': 'Insufficient data for statistical tests'}
        
        tests = {}
        
        # Extract all metrics
        all_metrics = set()
        for result in successful_results:
            all_metrics.update(result.metrics.keys())
        
        # Perform normality tests
        for metric in all_metrics:
            values = [r.metrics[metric] for r in successful_results if metric in r.metrics]
            if len(values) >= 3:
                # Shapiro-Wilk test for normality
                stat, p_value = stats.shapiro(values)
                tests[f'{metric}_normality'] = {
                    'statistic': stat,
                    'p_value': p_value,
                    'is_normal': p_value > 0.05
                }
        
        # Compare groups if we have metadata
        if successful_results[0].metadata:
            # Group by a categorical variable (if available)
            for result in successful_results:
                for key, value in result.metadata.items():
                    if isinstance(value, (str, bool)):
                        # Group experiments by this variable
                        groups = {}
                        for r in successful_results:
                            group_value = r.metadata.get(key, 'unknown')
                            if group_value not in groups:
                                groups[group_value] = []
                            groups[group_value].append(r)
                        
                        # Perform t-test if we have two groups
                        if len(groups) == 2:
                            group_names = list(groups.keys())
                            for metric in all_metrics:
                                values1 = [r.metrics[metric] for r in groups[group_names[0]] if metric in r.metrics]
                                values2 = [r.metrics[metric] for r in groups[group_names[1]] if metric in r.metrics]
                                
                                if len(values1) >= 2 and len(values2) >= 2:
                                    stat, p_value = stats.ttest_ind(values1, values2)
                                    tests[f'{metric}_{key}_ttest'] = {
                                        'statistic': stat,
                                        'p_value': p_value,
                                        'significant': p_value < 0.05,
                                        'group1_mean': np.mean(values1),
                                        'group2_mean': np.mean(values2)
                                    }
                        
                        break  # Only test first categorical variable
                break
        
        return tests
    
    def _generate_recommendations(self, results: List[ExperimentResult]) -> List[str]:
        """Generate recommendations based on experiment analysis."""
        recommendations = []
        
        successful_results = [r for r in results if r.success]
        failed_results = [r for r in results if not r.success]
        
        # Success rate recommendations
        success_rate = len(successful_results) / len(results) if results else 0
        if success_rate < 0.5:
            recommendations.append("Low success rate detected. Consider reviewing experiment configurations and error handling.")
        
        # Duration recommendations
        if successful_results:
            durations = [r.duration for r in successful_results if r.duration]
            if durations:
                avg_duration = np.mean(durations)
                if avg_duration > 300:  # 5 minutes
                    recommendations.append("Long experiment durations detected. Consider optimizing algorithms or using sampling.")
        
        # Failure pattern recommendations
        if failed_results:
            error_types = {}
            for result in failed_results:
                if result.error:
                    error_type = result.error.split(':')[0] if ':' in result.error else result.error
                    error_types[error_type] = error_types.get(error_type, 0) + 1
            
            if error_types:
                most_common_error = max(error_types, key=error_types.get)
                recommendations.append(f"Most common error: {most_common_error}. Consider addressing this issue first.")
        
        # Performance recommendations
        if successful_results and len(successful_results) > 1:
            # Check for metric variations
            all_metrics = set()
            for result in successful_results:
                all_metrics.update(result.metrics.keys())
            
            for metric in all_metrics:
                values = [r.metrics[metric] for r in successful_results if metric in r.metrics]
                if len(values) > 1:
                    cv = np.std(values) / np.mean(values)  # Coefficient of variation
                    if cv > 0.3:  # High variation
                        recommendations.append(f"High variation in {metric} detected. Consider parameter tuning or ensemble methods.")
        
        return recommendations
    
    def visualize_experiment_analysis(self, results: List[ExperimentResult]) -> None:
        """
        Create comprehensive visualizations for experiment analysis.
        
        Args:
            results: List of experiment results
        """
        if not results:
            self.logger.warning("No results to visualize")
            return
        
        try:
            # 1. Success rate over time
            self._plot_success_rate_over_time(results)
            
            # 2. Performance distribution
            self._plot_performance_distribution(results)
            
            # 3. Metric correlation heatmap
            self._plot_metric_correlations(results)
            
            # 4. Experiment duration analysis
            self._plot_duration_analysis(results)
            
            # 5. Error analysis
            self._plot_error_analysis(results)
            
            self.logger.info(f"Generated analysis visualizations in: {self.output_dir}")
            
        except Exception as e:
            self.logger.error(f"Failed to generate visualizations: {e}")
    
    def _plot_success_rate_over_time(self, results: List[ExperimentResult]) -> None:
        """Plot success rate over time."""
        df = pd.DataFrame([{
            'start_time': r.start_time,
            'success': r.success
        } for r in results])
        
        df['start_time'] = pd.to_datetime(df['start_time'])
        df = df.sort_values('start_time')
        
        # Calculate rolling success rate
        df['rolling_success'] = df['success'].rolling(window=10, min_periods=1).mean()
        
        plt.figure(figsize=(12, 6))
        plt.plot(df['start_time'], df['rolling_success'], linewidth=2)
        plt.title('Success Rate Over Time (Rolling Average)')
        plt.xlabel('Time')
        plt.ylabel('Success Rate')
        plt.ylim(0, 1)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'success_rate_over_time.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_performance_distribution(self, results: List[ExperimentResult]) -> None:
        """Plot distribution of performance metrics."""
        successful_results = [r for r in results if r.success]
        
        if not successful_results:
            return
        
        # Get all metrics
        all_metrics = set()
        for result in successful_results:
            all_metrics.update(result.metrics.keys())
        
        # Create subplots
        n_metrics = len(all_metrics)
        if n_metrics == 0:
            return
        
        cols = min(3, n_metrics)
        rows = (n_metrics + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
        if rows == 1:
            axes = [axes] if cols == 1 else axes
        else:
            axes = axes.flatten()
        
        for i, metric in enumerate(all_metrics):
            values = [r.metrics[metric] for r in successful_results if metric in r.metrics]
            
            if values:
                axes[i].hist(values, bins=20, alpha=0.7, edgecolor='black')
                axes[i].set_title(f'{metric} Distribution')
                axes[i].set_xlabel(metric)
                axes[i].set_ylabel('Frequency')
                axes[i].grid(True, alpha=0.3)
        
        # Hide empty subplots
        for i in range(n_metrics, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'performance_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_metric_correlations(self, results: List[ExperimentResult]) -> None:
        """Plot correlation matrix of metrics."""
        successful_results = [r for r in results if r.success]
        
        if not successful_results:
            return
        
        # Create DataFrame with all metrics
        metric_data = []
        for result in successful_results:
            if result.metrics:
                metric_data.append(result.metrics)
        
        if not metric_data:
            return
        
        df = pd.DataFrame(metric_data)
        
        # Calculate correlation matrix
        correlation_matrix = df.corr()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5)
        plt.title('Metric Correlation Matrix')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'metric_correlations.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_duration_analysis(self, results: List[ExperimentResult]) -> None:
        """Plot experiment duration analysis."""
        durations = [r.duration for r in results if r.duration]
        
        if not durations:
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Duration histogram
        ax1.hist(durations, bins=20, alpha=0.7, edgecolor='black')
        ax1.set_title('Experiment Duration Distribution')
        ax1.set_xlabel('Duration (seconds)')
        ax1.set_ylabel('Frequency')
        ax1.grid(True, alpha=0.3)
        
        # Duration vs success
        success_durations = [r.duration for r in results if r.duration and r.success]
        failure_durations = [r.duration for r in results if r.duration and not r.success]
        
        if success_durations and failure_durations:
            ax2.boxplot([success_durations, failure_durations], labels=['Success', 'Failure'])
            ax2.set_title('Duration by Success Status')
            ax2.set_ylabel('Duration (seconds)')
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'duration_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_error_analysis(self, results: List[ExperimentResult]) -> None:
        """Plot error analysis."""
        failed_results = [r for r in results if not r.success and r.error]
        
        if not failed_results:
            return
        
        # Count error types
        error_counts = {}
        for result in failed_results:
            error_type = result.error.split(':')[0] if ':' in result.error else result.error
            error_counts[error_type] = error_counts.get(error_type, 0) + 1
        
        if not error_counts:
            return
        
        plt.figure(figsize=(12, 6))
        errors = list(error_counts.keys())
        counts = list(error_counts.values())
        
        plt.bar(errors, counts)
        plt.title('Error Type Distribution')
        plt.xlabel('Error Type')
        plt.ylabel('Count')
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'error_analysis.png', dpi=300, bbox_inches='tight')
        plt.close() 