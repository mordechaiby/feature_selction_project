"""
Utilities module for the feature selection system.

This module contains utility functions and classes for logging,
configuration, memory monitoring, timing, and visualization.
"""

# Config module removed for simplified testing
# from .config import (
#     ConfigFormat,
#     ConfigManager,
#     ExperimentConfig,
#     create_config_template,
#     load_config,
#     save_config,
# )
from .logging import (
    experiment_logging_context,
    finalize_experiment_logging,
    get_experiment_logger,
    log_dataframe_info,
    log_experiment_summary,
    log_feature_reduction,
    log_performance_metrics,
    log_step_completion,
    log_step_start,
    setup_experiment_logging,
)
from .memory import (
    MemoryMonitor,
    MemoryProfiler,
    MemorySnapshot,
    force_garbage_collection,
    get_dataframe_memory_usage,
    get_memory_usage,
    global_monitor,
    optimize_dataframe_memory,
    profile_function,
)
from .method_combinations import generate_method_combinations
from .method_config import (
    create_sample_config_file,
    determine_task_type,
    get_default_methods_config,
    load_methods_config,
)
from .monitoring import (
    Alert,
    AlertLevel,
    AlertManager,
    HealthCheck,
    HealthChecker,
    HealthStatus,
    Metric,
    MetricsCollector,
    MetricType,
    MonitoringDashboard,
    MonitoringSystem,
    PerformanceMonitor,
    ResourceMonitor,
    get_monitoring_system,
    setup_monitoring,
)
from .monitoring_integration import (
    MonitoredExperiment,
    MonitoredPipelineStep,
    MonitoringIntegration,
    get_monitoring_integration,
    monitor_experiment,
    monitor_operation,
    monitor_pipeline,
    monitor_selector,
)
from .pipeline_results import (
    save_best_methods_results,
    save_best_methods_results_organized,
    save_pipeline_results,
    save_report,
)
from .selector_factory import create_selector, get_available_methods

# Dask utilities (Phase 2.2)
from .dask_utils import (
    chunked_correlation_matrix,
    compute_correlation_dask,
    compute_missing_ratio_dask,
    compute_variance_dask,
    ensure_dask,
    ensure_pandas,
    parallel_apply_dask,
)

from .timing import (
    PerformanceTracker,
    TimeoutManager,
    Timer,
    TimingResult,
    benchmark_function,
    global_performance_tracker,
    global_timeout_manager,
    global_timer,
    measure_execution_time,
    timeout_decorator,
    timing_decorator,
)
from .visualization import (
    close_all_plots,
    create_experiment_report,
    plot_correlation_matrix,
    plot_data_distribution,
    plot_feature_importance,
    plot_memory_usage,
    plot_performance_metrics,
    plot_pipeline_flow,
    plot_selection_results,
    plot_timing_results,
    save_all_plots,
    set_plot_style,
)

__all__ = [
    # Logging
    "setup_experiment_logging",
    "get_experiment_logger",
    "finalize_experiment_logging",
    "experiment_logging_context",
    "log_dataframe_info",
    "log_step_start",
    "log_step_completion",
    "log_feature_reduction",
    "log_performance_metrics",
    "log_experiment_summary",
    # Configuration (removed for simplified testing)
    # "ConfigFormat",
    # "ExperimentConfig", 
    # "ConfigManager",
    # "load_config",
    # "save_config",
    # "create_config_template",
    # Memory monitoring
    "MemorySnapshot",
    "MemoryMonitor",
    "MemoryProfiler",
    "get_memory_usage",
    "get_dataframe_memory_usage",
    "optimize_dataframe_memory",
    "profile_function",
    "force_garbage_collection",
    "global_monitor",
    # Timing
    "TimingResult",
    "Timer",
    "TimeoutManager",
    "PerformanceTracker",
    "timing_decorator",
    "timeout_decorator",
    "benchmark_function",
    "measure_execution_time",
    "global_timer",
    "global_timeout_manager",
    "global_performance_tracker",
    # Visualization
    "plot_feature_importance",
    "plot_selection_results",
    "plot_performance_metrics",
    "plot_correlation_matrix",
    "plot_memory_usage",
    "plot_timing_results",
    "plot_pipeline_flow",
    "plot_data_distribution",
    "create_experiment_report",
    "set_plot_style",
    "save_all_plots",
    "close_all_plots",
    # Monitoring and Observability
    "MetricType",
    "AlertLevel",
    "HealthStatus",
    "Metric",
    "Alert",
    "HealthCheck",
    "MetricsCollector",
    "AlertManager",
    "HealthChecker",
    "ResourceMonitor",
    "PerformanceMonitor",
    "MonitoringDashboard",
    "MonitoringSystem",
    "get_monitoring_system",
    "setup_monitoring",
    # Monitoring Integration
    "MonitoringIntegration",
    "MonitoredPipelineStep",
    "MonitoredExperiment",
    "get_monitoring_integration",
    "monitor_operation",
    "monitor_selector",
    "monitor_pipeline",
    "monitor_experiment",
    # Method combinations
    "generate_method_combinations",
    # Selector factory
    "create_selector",
    "get_available_methods",
    # Method configuration
    "get_default_methods_config",
    "load_methods_config",
    "determine_task_type",
    # Dask utilities (Phase 2.2)
    "ensure_pandas",
    "ensure_dask",
    "compute_correlation_dask",
    "compute_variance_dask",
    "compute_missing_ratio_dask",
    "chunked_correlation_matrix",
    "parallel_apply_dask",
    "create_sample_config_file",
    # Pipeline results
    "save_report",
    "save_pipeline_results",
    "save_best_methods_results",
    "save_best_methods_results_organized",
]
