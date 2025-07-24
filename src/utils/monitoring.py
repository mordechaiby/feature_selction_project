"""
Enhanced monitoring and observability system for the feature selection framework.

This module provides comprehensive monitoring capabilities including metrics collection,
performance tracking, alerting, health checks, and resource utilization monitoring.
"""

import json
import logging
import queue
import threading
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import psutil

from .memory import MemoryMonitor
from .timing import Timer, TimingResult


class MetricType(Enum):
    """Types of metrics that can be collected."""

    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"
    SUMMARY = "summary"


class AlertLevel(Enum):
    """Alert severity levels."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class HealthStatus(Enum):
    """System health status levels."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    CRITICAL = "critical"


@dataclass
class Metric:
    """
    Represents a single metric measurement.

    Attributes:
        name: Metric name
        value: Metric value
        metric_type: Type of metric
        timestamp: When the metric was recorded
        labels: Additional labels/tags
        description: Metric description
    """

    name: str
    value: Union[float, int]
    metric_type: MetricType
    timestamp: datetime
    labels: Dict[str, str] = None
    description: str = ""

    def __post_init__(self):
        if self.labels is None:
            self.labels = {}


@dataclass
class Alert:
    """
    Represents an alert/notification.

    Attributes:
        name: Alert name
        level: Alert severity level
        message: Alert message
        timestamp: When the alert was triggered
        labels: Additional labels/tags
        resolved: Whether the alert has been resolved
        resolved_at: When the alert was resolved
    """

    name: str
    level: AlertLevel
    message: str
    timestamp: datetime
    labels: Dict[str, str] = None
    resolved: bool = False
    resolved_at: Optional[datetime] = None

    def __post_init__(self):
        if self.labels is None:
            self.labels = {}


@dataclass
class HealthCheck:
    """
    Represents a health check result.

    Attributes:
        name: Health check name
        status: Health status
        message: Status message
        timestamp: When the check was performed
        details: Additional details
        duration_ms: Check duration in milliseconds
    """

    name: str
    status: HealthStatus
    message: str
    timestamp: datetime
    details: Dict[str, Any] = None
    duration_ms: float = 0.0

    def __post_init__(self):
        if self.details is None:
            self.details = {}


class MetricsCollector:
    """
    Collects and stores metrics from the feature selection framework.

    This class provides methods to record various types of metrics and
    maintains a time-series database of measurements.
    """

    def __init__(self, max_metrics: int = 10000):
        self.max_metrics = max_metrics
        self.metrics: deque = deque(maxlen=max_metrics)
        self.metric_summaries: Dict[str, Dict[str, Any]] = defaultdict(dict)
        self._lock = threading.Lock()
        self.logger = logging.getLogger(__name__)

    def record_metric(
        self,
        name: str,
        value: Union[float, int],
        metric_type: MetricType = MetricType.GAUGE,
        labels: Optional[Dict[str, str]] = None,
        description: str = "",
    ) -> None:
        """
        Record a metric measurement.

        Args:
            name: Metric name
            value: Metric value
            metric_type: Type of metric
            labels: Additional labels/tags
            description: Metric description
        """
        metric = Metric(
            name=name,
            value=value,
            metric_type=metric_type,
            timestamp=datetime.now(),
            labels=labels or {},
            description=description,
        )

        with self._lock:
            self.metrics.append(metric)
            self._update_summary(metric)

        self.logger.debug(f"Recorded metric: {name}={value} ({metric_type.value})")

    def _update_summary(self, metric: Metric) -> None:
        """Update metric summary statistics."""
        summary = self.metric_summaries[metric.name]

        if "count" not in summary:
            summary["count"] = 0
            summary["sum"] = 0
            summary["min"] = float("inf")
            summary["max"] = float("-inf")
            summary["last_value"] = None
            summary["last_timestamp"] = None

        summary["count"] += 1
        summary["sum"] += metric.value
        summary["min"] = min(summary["min"], metric.value)
        summary["max"] = max(summary["max"], metric.value)
        summary["mean"] = summary["sum"] / summary["count"]
        summary["last_value"] = metric.value
        summary["last_timestamp"] = metric.timestamp

    def get_metrics(
        self,
        name: Optional[str] = None,
        since: Optional[datetime] = None,
        labels: Optional[Dict[str, str]] = None,
    ) -> List[Metric]:
        """
        Retrieve metrics based on filters.

        Args:
            name: Filter by metric name
            since: Filter by timestamp (metrics after this time)
            labels: Filter by labels

        Returns:
            List of matching metrics
        """
        with self._lock:
            metrics = list(self.metrics)

        # Apply filters
        if name:
            metrics = [m for m in metrics if m.name == name]

        if since:
            metrics = [m for m in metrics if m.timestamp >= since]

        if labels:
            metrics = [m for m in metrics if all(m.labels.get(k) == v for k, v in labels.items())]

        return metrics

    def get_metric_summary(self, name: str) -> Dict[str, Any]:
        """
        Get summary statistics for a metric.

        Args:
            name: Metric name

        Returns:
            Dictionary with summary statistics
        """
        with self._lock:
            return self.metric_summaries.get(name, {}).copy()

    def get_all_summaries(self) -> Dict[str, Dict[str, Any]]:
        """Get summary statistics for all metrics."""
        with self._lock:
            return {k: v.copy() for k, v in self.metric_summaries.items()}


class AlertManager:
    """
    Manages alerts and notifications for the monitoring system.

    This class handles alert creation, resolution, and notification
    to various channels (console, file, external systems).
    """

    def __init__(self, alert_retention_hours: int = 24):
        self.alert_retention_hours = alert_retention_hours
        self.alerts: List[Alert] = []
        self.alert_handlers: List[Callable[[Alert], None]] = []
        self._lock = threading.Lock()
        self.logger = logging.getLogger(__name__)

    def add_alert_handler(self, handler: Callable[[Alert], None]) -> None:
        """
        Add an alert handler function.

        Args:
            handler: Function that takes an Alert and handles it
        """
        self.alert_handlers.append(handler)

    def trigger_alert(
        self, name: str, level: AlertLevel, message: str, labels: Optional[Dict[str, str]] = None
    ) -> Alert:
        """
        Trigger a new alert.

        Args:
            name: Alert name
            level: Alert severity level
            message: Alert message
            labels: Additional labels/tags

        Returns:
            The created alert
        """
        alert = Alert(
            name=name, level=level, message=message, timestamp=datetime.now(), labels=labels or {}
        )

        with self._lock:
            self.alerts.append(alert)
            self._cleanup_old_alerts()

        # Notify handlers
        for handler in self.alert_handlers:
            try:
                handler(alert)
            except Exception as e:
                self.logger.error(f"Alert handler failed: {e}")

        self.logger.warning(f"Alert triggered: {name} ({level.value}) - {message}")
        return alert

    def resolve_alert(self, alert_name: str) -> bool:
        """
        Resolve an alert by name.

        Args:
            alert_name: Name of the alert to resolve

        Returns:
            True if alert was found and resolved, False otherwise
        """
        with self._lock:
            for alert in self.alerts:
                if alert.name == alert_name and not alert.resolved:
                    alert.resolved = True
                    alert.resolved_at = datetime.now()
                    self.logger.info(f"Alert resolved: {alert_name}")
                    return True
        return False

    def get_active_alerts(self, level: Optional[AlertLevel] = None) -> List[Alert]:
        """
        Get all active (unresolved) alerts.

        Args:
            level: Optional filter by alert level

        Returns:
            List of active alerts
        """
        with self._lock:
            alerts = [a for a in self.alerts if not a.resolved]

        if level:
            alerts = [a for a in alerts if a.level == level]

        return alerts

    def get_alert_history(self, hours: int = 24) -> List[Alert]:
        """
        Get alert history for the specified time period.

        Args:
            hours: Number of hours to look back

        Returns:
            List of alerts from the specified time period
        """
        cutoff = datetime.now() - timedelta(hours=hours)

        with self._lock:
            return [a for a in self.alerts if a.timestamp >= cutoff]

    def _cleanup_old_alerts(self) -> None:
        """Remove old alerts beyond retention period."""
        cutoff = datetime.now() - timedelta(hours=self.alert_retention_hours)
        self.alerts = [a for a in self.alerts if a.timestamp >= cutoff]


class HealthChecker:
    """
    Performs health checks on various system components.

    This class provides methods to check the health of different
    parts of the feature selection framework.
    """

    def __init__(self):
        self.health_checks: Dict[str, Callable[[], HealthCheck]] = {}
        self.logger = logging.getLogger(__name__)

    def register_health_check(self, name: str, check_func: Callable[[], HealthCheck]) -> None:
        """
        Register a health check function.

        Args:
            name: Health check name
            check_func: Function that returns a HealthCheck result
        """
        self.health_checks[name] = check_func
        self.logger.debug(f"Registered health check: {name}")

    def run_health_check(self, name: str) -> HealthCheck:
        """
        Run a specific health check.

        Args:
            name: Name of the health check to run

        Returns:
            HealthCheck result
        """
        if name not in self.health_checks:
            return HealthCheck(
                name=name,
                status=HealthStatus.UNHEALTHY,
                message=f"Health check '{name}' not found",
                timestamp=datetime.now(),
            )

        start_time = time.time()
        try:
            result = self.health_checks[name]()
            result.duration_ms = (time.time() - start_time) * 1000
            return result
        except Exception as e:
            return HealthCheck(
                name=name,
                status=HealthStatus.CRITICAL,
                message=f"Health check failed: {str(e)}",
                timestamp=datetime.now(),
                duration_ms=(time.time() - start_time) * 1000,
            )

    def run_all_health_checks(self) -> Dict[str, HealthCheck]:
        """
        Run all registered health checks.

        Returns:
            Dictionary mapping check names to results
        """
        results = {}
        for name in self.health_checks:
            results[name] = self.run_health_check(name)
        return results

    def get_overall_health(self) -> HealthStatus:
        """
        Get overall system health based on all health checks.

        Returns:
            Overall health status
        """
        results = self.run_all_health_checks()

        if not results:
            return HealthStatus.HEALTHY

        statuses = [r.status for r in results.values()]

        if HealthStatus.CRITICAL in statuses:
            return HealthStatus.CRITICAL
        elif HealthStatus.UNHEALTHY in statuses:
            return HealthStatus.UNHEALTHY
        elif HealthStatus.DEGRADED in statuses:
            return HealthStatus.DEGRADED
        else:
            return HealthStatus.HEALTHY


class ResourceMonitor:
    """
    Monitors system resource utilization.

    This class tracks CPU, memory, disk, and network usage
    to provide insights into system performance.
    """

    def __init__(self, collection_interval: float = 5.0):
        self.collection_interval = collection_interval
        self.monitoring_active = False
        self.monitoring_thread: Optional[threading.Thread] = None
        self.metrics_collector = MetricsCollector()
        self.logger = logging.getLogger(__name__)

    def start_monitoring(self) -> None:
        """Start background resource monitoring."""
        if self.monitoring_active:
            return

        self.monitoring_active = True
        self.monitoring_thread = threading.Thread(target=self._monitoring_loop)
        self.monitoring_thread.daemon = True
        self.monitoring_thread.start()
        self.logger.info("Resource monitoring started")

    def stop_monitoring(self) -> None:
        """Stop background resource monitoring."""
        self.monitoring_active = False
        if self.monitoring_thread:
            self.monitoring_thread.join()
        self.logger.info("Resource monitoring stopped")

    def _monitoring_loop(self) -> None:
        """Background monitoring loop."""
        while self.monitoring_active:
            self._collect_resource_metrics()
            time.sleep(self.collection_interval)

    def _collect_resource_metrics(self) -> None:
        """Collect current resource metrics."""
        try:
            # CPU metrics
            cpu_percent = psutil.cpu_percent(interval=None)
            self.metrics_collector.record_metric(
                "system_cpu_percent",
                cpu_percent,
                MetricType.GAUGE,
                description="CPU usage percentage",
            )

            # Memory metrics
            memory = psutil.virtual_memory()
            self.metrics_collector.record_metric(
                "system_memory_percent",
                memory.percent,
                MetricType.GAUGE,
                description="Memory usage percentage",
            )
            self.metrics_collector.record_metric(
                "system_memory_available_mb",
                memory.available / (1024 * 1024),
                MetricType.GAUGE,
                description="Available memory in MB",
            )

            # Disk metrics
            disk = psutil.disk_usage("/")
            disk_percent = (disk.used / disk.total) * 100
            self.metrics_collector.record_metric(
                "system_disk_percent",
                disk_percent,
                MetricType.GAUGE,
                description="Disk usage percentage",
            )

            # Process-specific metrics
            process = psutil.Process()
            process_memory = process.memory_info()
            self.metrics_collector.record_metric(
                "process_memory_mb",
                process_memory.rss / (1024 * 1024),
                MetricType.GAUGE,
                description="Process memory usage in MB",
            )
            self.metrics_collector.record_metric(
                "process_cpu_percent",
                process.cpu_percent(),
                MetricType.GAUGE,
                description="Process CPU usage percentage",
            )

        except Exception as e:
            self.logger.error(f"Failed to collect resource metrics: {e}")

    def get_current_resources(self) -> Dict[str, Any]:
        """
        Get current resource utilization.

        Returns:
            Dictionary with current resource metrics
        """
        try:
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage("/")

            process = psutil.Process()
            process_memory = process.memory_info()

            return {
                "cpu_percent": cpu_percent,
                "memory_percent": memory.percent,
                "memory_available_mb": memory.available / (1024 * 1024),
                "disk_percent": (disk.used / disk.total) * 100,
                "process_memory_mb": process_memory.rss / (1024 * 1024),
                "process_cpu_percent": process.cpu_percent(),
                "timestamp": datetime.now(),
            }
        except Exception as e:
            self.logger.error(f"Failed to get current resources: {e}")
            return {}


class PerformanceMonitor:
    """
    Monitors performance metrics for the feature selection framework.

    This class tracks execution times, throughput, error rates,
    and other performance indicators.
    """

    def __init__(self):
        self.metrics_collector = MetricsCollector()
        self.timer = Timer()
        self.logger = logging.getLogger(__name__)

    def track_operation(
        self,
        operation_name: str,
        execution_time: float,
        success: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Track an operation's performance.

        Args:
            operation_name: Name of the operation
            execution_time: Time taken in seconds
            success: Whether the operation succeeded
            metadata: Additional metadata
        """
        labels = {"operation": operation_name}
        if metadata:
            labels.update({k: str(v) for k, v in metadata.items()})

        # Record execution time
        self.metrics_collector.record_metric(
            f"{operation_name}_duration_seconds",
            execution_time,
            MetricType.HISTOGRAM,
            labels=labels,
            description=f"Duration of {operation_name} operation",
        )

        # Record success/failure
        self.metrics_collector.record_metric(
            f"{operation_name}_success",
            1 if success else 0,
            MetricType.COUNTER,
            labels=labels,
            description=f"Success indicator for {operation_name}",
        )

        # Record operation count
        self.metrics_collector.record_metric(
            f"{operation_name}_total",
            1,
            MetricType.COUNTER,
            labels=labels,
            description=f"Total count of {operation_name} operations",
        )

    def get_operation_stats(self, operation_name: str) -> Dict[str, Any]:
        """
        Get performance statistics for an operation.

        Args:
            operation_name: Name of the operation

        Returns:
            Dictionary with performance statistics
        """
        duration_summary = self.metrics_collector.get_metric_summary(
            f"{operation_name}_duration_seconds"
        )
        success_summary = self.metrics_collector.get_metric_summary(f"{operation_name}_success")
        total_summary = self.metrics_collector.get_metric_summary(f"{operation_name}_total")

        stats = {
            "operation": operation_name,
            "total_executions": total_summary.get("count", 0),
            "success_rate": 0.0,
            "avg_duration_seconds": 0.0,
            "min_duration_seconds": 0.0,
            "max_duration_seconds": 0.0,
        }

        if total_summary.get("count", 0) > 0:
            stats["success_rate"] = success_summary.get("sum", 0) / total_summary["count"]

        if duration_summary.get("count", 0) > 0:
            stats["avg_duration_seconds"] = duration_summary["mean"]
            stats["min_duration_seconds"] = duration_summary["min"]
            stats["max_duration_seconds"] = duration_summary["max"]

        return stats


class MonitoringDashboard:
    """
    Creates monitoring dashboards and reports.

    This class generates visual dashboards and reports
    from collected monitoring data.
    """

    def __init__(
        self,
        metrics_collector: MetricsCollector,
        alert_manager: AlertManager,
        health_checker: HealthChecker,
        resource_monitor: ResourceMonitor,
    ):
        self.metrics_collector = metrics_collector
        self.alert_manager = alert_manager
        self.health_checker = health_checker
        self.resource_monitor = resource_monitor
        self.logger = logging.getLogger(__name__)

    def generate_dashboard_data(self) -> Dict[str, Any]:
        """
        Generate dashboard data.

        Returns:
            Dictionary with dashboard data
        """
        return {
            "timestamp": datetime.now().isoformat(),
            "system_health": self.health_checker.get_overall_health().value,
            "active_alerts": len(self.alert_manager.get_active_alerts()),
            "resource_usage": self.resource_monitor.get_current_resources(),
            "metric_summaries": self.metrics_collector.get_all_summaries(),
            "health_checks": {
                name: asdict(check)
                for name, check in self.health_checker.run_all_health_checks().items()
            },
            "recent_alerts": [
                asdict(alert) for alert in self.alert_manager.get_alert_history(hours=1)
            ],
        }

    def save_dashboard_data(self, filepath: str) -> None:
        """
        Save dashboard data to file.

        Args:
            filepath: Path to save the dashboard data
        """
        try:
            data = self.generate_dashboard_data()
            with open(filepath, "w") as f:
                json.dump(data, f, indent=2, default=str)
            self.logger.info(f"Dashboard data saved to {filepath}")
        except Exception as e:
            self.logger.error(f"Failed to save dashboard data: {e}")


class MonitoringSystem:
    """
    Main monitoring system that coordinates all monitoring components.

    This class provides a unified interface to all monitoring
    and observability features.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

        # Initialize components
        self.metrics_collector = MetricsCollector(max_metrics=self.config.get("max_metrics", 10000))
        self.alert_manager = AlertManager(
            alert_retention_hours=self.config.get("alert_retention_hours", 24)
        )
        self.health_checker = HealthChecker()
        self.resource_monitor = ResourceMonitor(
            collection_interval=self.config.get("resource_collection_interval", 5.0)
        )
        self.performance_monitor = PerformanceMonitor()

        self.dashboard = MonitoringDashboard(
            self.metrics_collector, self.alert_manager, self.health_checker, self.resource_monitor
        )

        self.logger = logging.getLogger(__name__)

        # Setup default alert handlers
        self._setup_default_alert_handlers()

        # Setup default health checks
        self._setup_default_health_checks()

    def start(self) -> None:
        """Start the monitoring system."""
        self.resource_monitor.start_monitoring()
        self.logger.info("Monitoring system started")

    def stop(self) -> None:
        """Stop the monitoring system."""
        self.resource_monitor.stop_monitoring()
        self.logger.info("Monitoring system stopped")

    def _setup_default_alert_handlers(self) -> None:
        """Setup default alert handlers."""

        def console_alert_handler(alert: Alert) -> None:
            """Log alerts to console."""
            level_map = {
                AlertLevel.INFO: logging.INFO,
                AlertLevel.WARNING: logging.WARNING,
                AlertLevel.ERROR: logging.ERROR,
                AlertLevel.CRITICAL: logging.CRITICAL,
            }
            self.logger.log(level_map[alert.level], f"ALERT: {alert.name} - {alert.message}")

        self.alert_manager.add_alert_handler(console_alert_handler)

    def _setup_default_health_checks(self) -> None:
        """Setup default health checks."""

        def memory_health_check() -> HealthCheck:
            """Check memory usage health."""
            try:
                memory = psutil.virtual_memory()
                if memory.percent > 90:
                    status = HealthStatus.CRITICAL
                    message = f"Memory usage critical: {memory.percent:.1f}%"
                elif memory.percent > 80:
                    status = HealthStatus.UNHEALTHY
                    message = f"Memory usage high: {memory.percent:.1f}%"
                elif memory.percent > 70:
                    status = HealthStatus.DEGRADED
                    message = f"Memory usage elevated: {memory.percent:.1f}%"
                else:
                    status = HealthStatus.HEALTHY
                    message = f"Memory usage normal: {memory.percent:.1f}%"

                return HealthCheck(
                    name="memory_usage",
                    status=status,
                    message=message,
                    timestamp=datetime.now(),
                    details={"memory_percent": memory.percent},
                )
            except Exception as e:
                return HealthCheck(
                    name="memory_usage",
                    status=HealthStatus.CRITICAL,
                    message=f"Memory check failed: {str(e)}",
                    timestamp=datetime.now(),
                )

        def disk_health_check() -> HealthCheck:
            """Check disk usage health."""
            try:
                disk = psutil.disk_usage("/")
                disk_percent = (disk.used / disk.total) * 100

                if disk_percent > 95:
                    status = HealthStatus.CRITICAL
                    message = f"Disk usage critical: {disk_percent:.1f}%"
                elif disk_percent > 85:
                    status = HealthStatus.UNHEALTHY
                    message = f"Disk usage high: {disk_percent:.1f}%"
                elif disk_percent > 75:
                    status = HealthStatus.DEGRADED
                    message = f"Disk usage elevated: {disk_percent:.1f}%"
                else:
                    status = HealthStatus.HEALTHY
                    message = f"Disk usage normal: {disk_percent:.1f}%"

                return HealthCheck(
                    name="disk_usage",
                    status=status,
                    message=message,
                    timestamp=datetime.now(),
                    details={"disk_percent": disk_percent},
                )
            except Exception as e:
                return HealthCheck(
                    name="disk_usage",
                    status=HealthStatus.CRITICAL,
                    message=f"Disk check failed: {str(e)}",
                    timestamp=datetime.now(),
                )

        self.health_checker.register_health_check("memory_usage", memory_health_check)
        self.health_checker.register_health_check("disk_usage", disk_health_check)


# Global monitoring instance
_global_monitoring_system: Optional[MonitoringSystem] = None


def get_monitoring_system(config: Optional[Dict[str, Any]] = None) -> MonitoringSystem:
    """
    Get the global monitoring system instance.

    Args:
        config: Optional configuration for the monitoring system

    Returns:
        MonitoringSystem instance
    """
    global _global_monitoring_system

    if _global_monitoring_system is None:
        _global_monitoring_system = MonitoringSystem(config)

    return _global_monitoring_system


def setup_monitoring(config: Optional[Dict[str, Any]] = None) -> MonitoringSystem:
    """
    Setup and start the monitoring system.

    Args:
        config: Optional configuration for the monitoring system

    Returns:
        MonitoringSystem instance
    """
    monitoring = get_monitoring_system(config)
    monitoring.start()
    return monitoring
