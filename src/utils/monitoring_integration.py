"""
Monitoring integration utilities for the feature selection framework.

This module provides decorators, context managers, and integration utilities
to seamlessly add monitoring and observability to existing components.
"""

import functools
import logging
import time
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Callable, Dict, Optional, TypeVar, Union

from .monitoring import (
    AlertLevel,
    HealthStatus,
    MetricType,
    MonitoringSystem,
    get_monitoring_system,
)

# Type variable for decorated functions
F = TypeVar("F", bound=Callable[..., Any])


class MonitoringIntegration:
    """
    Provides integration utilities for monitoring framework components.

    This class offers decorators and context managers to easily add
    monitoring capabilities to existing code.
    """

    def __init__(self, monitoring_system: Optional[MonitoringSystem] = None):
        self.monitoring_system = monitoring_system or get_monitoring_system()
        self.logger = logging.getLogger(__name__)

    def monitor_operation(
        self,
        operation_name: str,
        track_performance: bool = True,
        track_errors: bool = True,
        alert_on_failure: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Callable[[F], F]:
        """
        Decorator to monitor function execution.

        Args:
            operation_name: Name of the operation being monitored
            track_performance: Whether to track performance metrics
            track_errors: Whether to track error metrics
            alert_on_failure: Whether to trigger alerts on failures
            metadata: Additional metadata to include

        Returns:
            Decorated function
        """

        def decorator(func: F) -> F:
            @functools.wraps(func)
            def wrapper(*args, **kwargs):
                start_time = time.time()
                success = True
                error_msg = None

                # Record operation start
                self.monitoring_system.metrics_collector.record_metric(
                    f"{operation_name}_started",
                    1,
                    MetricType.COUNTER,
                    labels=metadata,
                    description=f"Start of {operation_name}",
                )

                try:
                    result = func(*args, **kwargs)
                    return result

                except Exception as e:
                    success = False
                    error_msg = str(e)

                    if track_errors:
                        self.monitoring_system.metrics_collector.record_metric(
                            f"{operation_name}_errors",
                            1,
                            MetricType.COUNTER,
                            labels={**(metadata or {}), "error_type": type(e).__name__},
                            description=f"Error count for {operation_name}",
                        )

                    if alert_on_failure:
                        self.monitoring_system.alert_manager.trigger_alert(
                            f"{operation_name}_failure",
                            AlertLevel.ERROR,
                            f"Operation {operation_name} failed: {error_msg}",
                            labels=metadata,
                        )

                    raise

                finally:
                    execution_time = time.time() - start_time

                    if track_performance:
                        self.monitoring_system.performance_monitor.track_operation(
                            operation_name, execution_time, success, metadata
                        )

                    # Record operation completion
                    self.monitoring_system.metrics_collector.record_metric(
                        f"{operation_name}_completed",
                        1,
                        MetricType.COUNTER,
                        labels={**(metadata or {}), "success": str(success)},
                        description=f"Completion of {operation_name}",
                    )

            return wrapper

        return decorator

    @contextmanager
    def monitor_context(
        self,
        operation_name: str,
        track_performance: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Context manager for monitoring operations.

        Args:
            operation_name: Name of the operation being monitored
            track_performance: Whether to track performance metrics
            metadata: Additional metadata to include
        """
        start_time = time.time()
        success = True
        error_msg = None

        # Record operation start
        self.monitoring_system.metrics_collector.record_metric(
            f"{operation_name}_started",
            1,
            MetricType.COUNTER,
            labels=metadata,
            description=f"Start of {operation_name}",
        )

        try:
            yield

        except Exception as e:
            success = False
            error_msg = str(e)

            self.monitoring_system.metrics_collector.record_metric(
                f"{operation_name}_errors",
                1,
                MetricType.COUNTER,
                labels={**(metadata or {}), "error_type": type(e).__name__},
                description=f"Error count for {operation_name}",
            )

            raise

        finally:
            execution_time = time.time() - start_time

            if track_performance:
                self.monitoring_system.performance_monitor.track_operation(
                    operation_name, execution_time, success, metadata
                )

            # Record operation completion
            self.monitoring_system.metrics_collector.record_metric(
                f"{operation_name}_completed",
                1,
                MetricType.COUNTER,
                labels={**(metadata or {}), "success": str(success)},
                description=f"Completion of {operation_name}",
            )

    def track_data_metrics(
        self,
        operation_name: str,
        data_before: Any,
        data_after: Any,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Track data transformation metrics.

        Args:
            operation_name: Name of the operation
            data_before: Data before transformation
            data_after: Data after transformation
            metadata: Additional metadata
        """
        try:
            # Track data shape changes
            if hasattr(data_before, "shape") and hasattr(data_after, "shape"):
                before_rows, before_cols = data_before.shape
                after_rows, after_cols = data_after.shape

                self.monitoring_system.metrics_collector.record_metric(
                    f"{operation_name}_rows_before",
                    before_rows,
                    MetricType.GAUGE,
                    labels=metadata,
                    description=f"Rows before {operation_name}",
                )

                self.monitoring_system.metrics_collector.record_metric(
                    f"{operation_name}_rows_after",
                    after_rows,
                    MetricType.GAUGE,
                    labels=metadata,
                    description=f"Rows after {operation_name}",
                )

                self.monitoring_system.metrics_collector.record_metric(
                    f"{operation_name}_cols_before",
                    before_cols,
                    MetricType.GAUGE,
                    labels=metadata,
                    description=f"Columns before {operation_name}",
                )

                self.monitoring_system.metrics_collector.record_metric(
                    f"{operation_name}_cols_after",
                    after_cols,
                    MetricType.GAUGE,
                    labels=metadata,
                    description=f"Columns after {operation_name}",
                )

                # Track reduction ratios
                if before_cols > 0:
                    col_reduction_ratio = (before_cols - after_cols) / before_cols
                    self.monitoring_system.metrics_collector.record_metric(
                        f"{operation_name}_col_reduction_ratio",
                        col_reduction_ratio,
                        MetricType.GAUGE,
                        labels=metadata,
                        description=f"Column reduction ratio for {operation_name}",
                    )

                if before_rows > 0:
                    row_reduction_ratio = (before_rows - after_rows) / before_rows
                    self.monitoring_system.metrics_collector.record_metric(
                        f"{operation_name}_row_reduction_ratio",
                        row_reduction_ratio,
                        MetricType.GAUGE,
                        labels=metadata,
                        description=f"Row reduction ratio for {operation_name}",
                    )

        except Exception as e:
            self.logger.error(f"Failed to track data metrics for {operation_name}: {e}")

    def create_pipeline_health_check(self, pipeline_name: str, pipeline_instance: Any) -> Callable:
        """
        Create a health check function for a pipeline.

        Args:
            pipeline_name: Name of the pipeline
            pipeline_instance: Pipeline instance to check

        Returns:
            Health check function
        """

        def health_check():
            try:
                # Basic pipeline health checks
                if not hasattr(pipeline_instance, "steps"):
                    return {
                        "name": f"{pipeline_name}_health",
                        "status": HealthStatus.UNHEALTHY,
                        "message": f"Pipeline {pipeline_name} missing steps attribute",
                        "timestamp": datetime.now(),
                    }

                if not pipeline_instance.steps:
                    return {
                        "name": f"{pipeline_name}_health",
                        "status": HealthStatus.DEGRADED,
                        "message": f"Pipeline {pipeline_name} has no steps",
                        "timestamp": datetime.now(),
                    }

                # Check if pipeline is properly configured
                step_count = len(pipeline_instance.steps)

                return {
                    "name": f"{pipeline_name}_health",
                    "status": HealthStatus.HEALTHY,
                    "message": f"Pipeline {pipeline_name} healthy with {step_count} steps",
                    "timestamp": datetime.now(),
                    "details": {"step_count": step_count},
                }

            except Exception as e:
                return {
                    "name": f"{pipeline_name}_health",
                    "status": HealthStatus.CRITICAL,
                    "message": f"Pipeline {pipeline_name} health check failed: {str(e)}",
                    "timestamp": datetime.now(),
                }

        return health_check

    def setup_experiment_monitoring(self, experiment_name: str) -> None:
        """
        Setup monitoring for an experiment.

        Args:
            experiment_name: Name of the experiment
        """

        # Register experiment-specific health checks
        def experiment_health_check():
            try:
                # Check if experiment is running
                # This is a placeholder - would need actual experiment state
                return {
                    "name": f"{experiment_name}_health",
                    "status": HealthStatus.HEALTHY,
                    "message": f"Experiment {experiment_name} is healthy",
                    "timestamp": datetime.now(),
                }
            except Exception as e:
                return {
                    "name": f"{experiment_name}_health",
                    "status": HealthStatus.CRITICAL,
                    "message": f"Experiment {experiment_name} health check failed: {str(e)}",
                    "timestamp": datetime.now(),
                }

        self.monitoring_system.health_checker.register_health_check(
            f"{experiment_name}_health", experiment_health_check
        )

        # Setup experiment-specific alert handlers
        def experiment_alert_handler(alert):
            if experiment_name in alert.labels.get("experiment", ""):
                self.logger.warning(f"Experiment {experiment_name} alert: {alert.message}")

        self.monitoring_system.alert_manager.add_alert_handler(experiment_alert_handler)


class MonitoredPipelineStep:
    """
    Wrapper for pipeline steps that adds monitoring capabilities.

    This class wraps existing pipeline steps to automatically
    add monitoring without modifying the original code.
    """

    def __init__(
        self, step, step_name: str, monitoring_integration: Optional[MonitoringIntegration] = None
    ):
        self.step = step
        self.step_name = step_name
        self.monitoring = monitoring_integration or MonitoringIntegration()

    def run(self, *args, **kwargs):
        """Run the step with monitoring."""
        with self.monitoring.monitor_context(
            f"pipeline_step_{self.step_name}", metadata={"step_name": self.step_name}
        ):
            # Track input data if available
            if args and hasattr(args[0], "shape"):
                input_data = args[0]

                result = self.step.run(*args, **kwargs)

                # Track output data if available
                if hasattr(result, "selected_features") and hasattr(
                    result.selected_features, "shape"
                ):
                    self.monitoring.track_data_metrics(
                        f"step_{self.step_name}",
                        input_data,
                        result.selected_features,
                        metadata={"step_name": self.step_name},
                    )

                return result
            else:
                return self.step.run(*args, **kwargs)


class MonitoredExperiment:
    """
    Wrapper for experiments that adds monitoring capabilities.

    This class wraps existing experiments to automatically
    add monitoring without modifying the original code.
    """

    def __init__(
        self,
        experiment,
        experiment_name: str,
        monitoring_integration: Optional[MonitoringIntegration] = None,
    ):
        self.experiment = experiment
        self.experiment_name = experiment_name
        self.monitoring = monitoring_integration or MonitoringIntegration()

        # Setup experiment monitoring
        self.monitoring.setup_experiment_monitoring(experiment_name)

    def run(self, *args, **kwargs):
        """Run the experiment with monitoring."""
        with self.monitoring.monitor_context(
            f"experiment_{self.experiment_name}", metadata={"experiment_name": self.experiment_name}
        ):
            return self.experiment.run(*args, **kwargs)


# Global monitoring integration instance
_global_monitoring_integration: Optional[MonitoringIntegration] = None


def get_monitoring_integration() -> MonitoringIntegration:
    """
    Get the global monitoring integration instance.

    Returns:
        MonitoringIntegration instance
    """
    global _global_monitoring_integration

    if _global_monitoring_integration is None:
        _global_monitoring_integration = MonitoringIntegration()

    return _global_monitoring_integration


# Convenience decorators using global integration
def monitor_operation(operation_name: str, **kwargs) -> Callable[[F], F]:
    """
    Convenience decorator for monitoring operations.

    Args:
        operation_name: Name of the operation
        **kwargs: Additional arguments passed to monitor_operation

    Returns:
        Decorated function
    """
    return get_monitoring_integration().monitor_operation(operation_name, **kwargs)


def monitor_selector(selector_name: str) -> Callable[[F], F]:
    """
    Convenience decorator for monitoring selector operations.

    Args:
        selector_name: Name of the selector

    Returns:
        Decorated function
    """
    return monitor_operation(
        f"selector_{selector_name}",
        track_performance=True,
        track_errors=True,
        alert_on_failure=True,
        metadata={"component": "selector", "selector_name": selector_name},
    )


def monitor_pipeline(pipeline_name: str) -> Callable[[F], F]:
    """
    Convenience decorator for monitoring pipeline operations.

    Args:
        pipeline_name: Name of the pipeline

    Returns:
        Decorated function
    """
    return monitor_operation(
        f"pipeline_{pipeline_name}",
        track_performance=True,
        track_errors=True,
        alert_on_failure=True,
        metadata={"component": "pipeline", "pipeline_name": pipeline_name},
    )


def monitor_experiment(experiment_name: str) -> Callable[[F], F]:
    """
    Convenience decorator for monitoring experiment operations.

    Args:
        experiment_name: Name of the experiment

    Returns:
        Decorated function
    """
    return monitor_operation(
        f"experiment_{experiment_name}",
        track_performance=True,
        track_errors=True,
        alert_on_failure=True,
        metadata={"component": "experiment", "experiment_name": experiment_name},
    )
