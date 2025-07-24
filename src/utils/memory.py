"""
Memory monitoring utilities for the feature selection system.

This module provides memory usage tracking, monitoring, and optimization
utilities for performance analysis and memory leak detection.
"""

import gc
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import psutil


@dataclass
class MemorySnapshot:
    """
    Memory usage snapshot at a point in time.

    Attributes:
        timestamp (datetime): When the snapshot was taken.
        process_memory_mb (float): Process memory usage in MB.
        system_memory_mb (float): System memory usage in MB.
        available_memory_mb (float): Available system memory in MB.
        memory_percent (float): Memory usage percentage.
        gc_objects (int): Number of objects tracked by garbage collector.
        operation (str): Operation being monitored.
    """

    timestamp: datetime
    process_memory_mb: float
    system_memory_mb: float
    available_memory_mb: float
    memory_percent: float
    gc_objects: int
    operation: str = ""


class MemoryMonitor:
    """
    Memory monitoring and tracking system.

    This class provides methods to monitor memory usage, track memory
    consumption over time, and detect potential memory leaks.

    Attributes:
        process (psutil.Process): Process information.
        snapshots (List[MemorySnapshot]): List of memory snapshots.
        monitoring_active (bool): Whether monitoring is active.
        monitoring_thread (threading.Thread): Background monitoring thread.
        monitoring_interval (float): Monitoring interval in seconds.
    """

    def __init__(self, monitoring_interval: float = 1.0):
        self.process = psutil.Process()
        self.snapshots: List[MemorySnapshot] = []
        self.monitoring_active = False
        self.monitoring_thread: Optional[threading.Thread] = None
        self.monitoring_interval = monitoring_interval
        self._lock = threading.Lock()

    def get_current_memory_usage(self) -> Dict[str, float]:
        """
        Get current memory usage information.

        Returns:
            Dictionary with memory usage details
        """
        # Process memory info
        process_memory = self.process.memory_info()
        process_memory_mb = process_memory.rss / (1024 * 1024)

        # System memory info
        system_memory = psutil.virtual_memory()
        system_memory_mb = system_memory.used / (1024 * 1024)
        available_memory_mb = system_memory.available / (1024 * 1024)

        # Garbage collector info
        gc_objects = len(gc.get_objects())

        return {
            "process_memory_mb": process_memory_mb,
            "system_memory_mb": system_memory_mb,
            "available_memory_mb": available_memory_mb,
            "memory_percent": system_memory.percent,
            "gc_objects": gc_objects,
        }

    def take_snapshot(self, operation: str = "") -> MemorySnapshot:
        """
        Take a memory usage snapshot.

        Args:
            operation: Name of the operation being monitored

        Returns:
            MemorySnapshot instance
        """
        memory_info = self.get_current_memory_usage()

        snapshot = MemorySnapshot(
            timestamp=datetime.now(),
            process_memory_mb=memory_info["process_memory_mb"],
            system_memory_mb=memory_info["system_memory_mb"],
            available_memory_mb=memory_info["available_memory_mb"],
            memory_percent=memory_info["memory_percent"],
            gc_objects=memory_info["gc_objects"],
            operation=operation,
        )

        with self._lock:
            self.snapshots.append(snapshot)

        return snapshot

    def start_monitoring(self) -> None:
        """Start background memory monitoring."""
        if self.monitoring_active:
            return

        self.monitoring_active = True
        self.monitoring_thread = threading.Thread(target=self._monitoring_loop)
        self.monitoring_thread.daemon = True
        self.monitoring_thread.start()

    def stop_monitoring(self) -> None:
        """Stop background memory monitoring."""
        self.monitoring_active = False
        if self.monitoring_thread:
            self.monitoring_thread.join()

    def _monitoring_loop(self) -> None:
        """Background monitoring loop."""
        while self.monitoring_active:
            self.take_snapshot("background_monitoring")
            time.sleep(self.monitoring_interval)

    def get_memory_stats(self) -> Dict[str, Any]:
        """
        Get memory usage statistics.

        Returns:
            Dictionary with memory statistics
        """
        if not self.snapshots:
            return {}

        with self._lock:
            snapshots = self.snapshots.copy()

        process_memory = [s.process_memory_mb for s in snapshots]
        system_memory = [s.system_memory_mb for s in snapshots]
        gc_objects = [s.gc_objects for s in snapshots]

        return {
            "n_snapshots": len(snapshots),
            "time_span_seconds": (snapshots[-1].timestamp - snapshots[0].timestamp).total_seconds(),
            "process_memory": {
                "current_mb": process_memory[-1],
                "max_mb": max(process_memory),
                "min_mb": min(process_memory),
                "mean_mb": np.mean(process_memory),
                "std_mb": np.std(process_memory),
            },
            "system_memory": {
                "current_mb": system_memory[-1],
                "max_mb": max(system_memory),
                "min_mb": min(system_memory),
                "mean_mb": np.mean(system_memory),
                "std_mb": np.std(system_memory),
            },
            "gc_objects": {
                "current": gc_objects[-1],
                "max": max(gc_objects),
                "min": min(gc_objects),
                "mean": np.mean(gc_objects),
                "std": np.std(gc_objects),
            },
        }

    def detect_memory_leaks(
        self, threshold_mb: float = 100.0, min_snapshots: int = 10
    ) -> Dict[str, Any]:
        """
        Detect potential memory leaks.

        Args:
            threshold_mb: Memory increase threshold in MB
            min_snapshots: Minimum number of snapshots required

        Returns:
            Dictionary with leak detection results
        """
        if len(self.snapshots) < min_snapshots:
            return {"leak_detected": False, "reason": "Insufficient snapshots"}

        with self._lock:
            snapshots = self.snapshots.copy()

        # Calculate memory trend
        process_memory = [s.process_memory_mb for s in snapshots]
        gc_objects = [s.gc_objects for s in snapshots]

        # Linear regression to detect trend
        x = np.arange(len(process_memory))
        memory_slope = np.polyfit(x, process_memory, 1)[0]
        objects_slope = np.polyfit(x, gc_objects, 1)[0]

        # Check for consistent memory increase
        memory_increase = process_memory[-1] - process_memory[0]
        objects_increase = gc_objects[-1] - gc_objects[0]

        leak_detected = memory_slope > 0 and memory_increase > threshold_mb and objects_slope > 0

        return {
            "leak_detected": leak_detected,
            "memory_increase_mb": memory_increase,
            "memory_slope_mb_per_snapshot": memory_slope,
            "objects_increase": objects_increase,
            "objects_slope_per_snapshot": objects_slope,
            "snapshots_analyzed": len(snapshots),
            "time_span_seconds": (snapshots[-1].timestamp - snapshots[0].timestamp).total_seconds(),
        }

    def get_snapshots_df(self) -> pd.DataFrame:
        """
        Get snapshots as a pandas DataFrame.

        Returns:
            DataFrame with snapshot data
        """
        if not self.snapshots:
            return pd.DataFrame()

        with self._lock:
            snapshots = self.snapshots.copy()

        data = []
        for snapshot in snapshots:
            data.append(
                {
                    "timestamp": snapshot.timestamp,
                    "process_memory_mb": snapshot.process_memory_mb,
                    "system_memory_mb": snapshot.system_memory_mb,
                    "available_memory_mb": snapshot.available_memory_mb,
                    "memory_percent": snapshot.memory_percent,
                    "gc_objects": snapshot.gc_objects,
                    "operation": snapshot.operation,
                }
            )

        return pd.DataFrame(data)

    def clear_snapshots(self) -> None:
        """Clear all memory snapshots."""
        with self._lock:
            self.snapshots.clear()

    def profile(self, operation: str) -> "MemoryProfiler":
        """
        Create a memory profiler context manager for an operation.

        Args:
            operation: Name of the operation to profile

        Returns:
            MemoryProfiler context manager
        """
        return MemoryProfiler(operation, self)

    def get_operation_stats(self, operation: str) -> Dict[str, Any]:
        """
        Get memory statistics for a specific operation.

        Args:
            operation: Operation name

        Returns:
            Dictionary with operation-specific memory stats
        """
        with self._lock:
            operation_snapshots = [s for s in self.snapshots if s.operation == operation]

        if not operation_snapshots:
            return {"operation": operation, "snapshots": 0}

        process_memory = [s.process_memory_mb for s in operation_snapshots]

        return {
            "operation": operation,
            "snapshots": len(operation_snapshots),
            "memory_usage": {
                "max_mb": max(process_memory),
                "min_mb": min(process_memory),
                "mean_mb": np.mean(process_memory),
                "std_mb": np.std(process_memory),
            },
        }


class MemoryProfiler:
    """
    Memory profiler for tracking memory usage of specific operations.

    This class provides context manager functionality for profiling
    memory usage of code blocks or functions.
    """

    def __init__(self, operation: str, monitor: Optional[MemoryMonitor] = None):
        self.operation = operation
        self.monitor = monitor or MemoryMonitor()
        self.start_snapshot: Optional[MemorySnapshot] = None
        self.end_snapshot: Optional[MemorySnapshot] = None

    def __enter__(self):
        """Start memory profiling."""
        self.start_snapshot = self.monitor.take_snapshot(f"{self.operation}_start")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """End memory profiling."""
        self.end_snapshot = self.monitor.take_snapshot(f"{self.operation}_end")
        return False

    def get_memory_delta(self) -> Dict[str, float]:
        """
        Get memory usage delta between start and end.

        Returns:
            Dictionary with memory usage changes
        """
        if not self.start_snapshot or not self.end_snapshot:
            return {}

        return {
            "process_memory_delta_mb": (
                self.end_snapshot.process_memory_mb - self.start_snapshot.process_memory_mb
            ),
            "system_memory_delta_mb": (
                self.end_snapshot.system_memory_mb - self.start_snapshot.system_memory_mb
            ),
            "gc_objects_delta": (self.end_snapshot.gc_objects - self.start_snapshot.gc_objects),
            "duration_seconds": (
                self.end_snapshot.timestamp - self.start_snapshot.timestamp
            ).total_seconds(),
        }


def get_memory_usage() -> Dict[str, float]:
    """
    Get current memory usage information.

    Returns:
        Dictionary with memory usage details
    """
    monitor = MemoryMonitor()
    return monitor.get_current_memory_usage()


def get_dataframe_memory_usage(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Get memory usage information for a DataFrame.

    Args:
        df: DataFrame to analyze

    Returns:
        Dictionary with DataFrame memory usage details
    """
    memory_usage = df.memory_usage(deep=True)

    return {
        "total_memory_mb": memory_usage.sum() / (1024 * 1024),
        "index_memory_mb": memory_usage.iloc[0] / (1024 * 1024),
        "columns_memory_mb": memory_usage.iloc[1:].sum() / (1024 * 1024),
        "memory_per_column": {col: memory_usage[col] / (1024 * 1024) for col in df.columns},
        "shape": df.shape,
        "dtypes": df.dtypes.to_dict(),
    }


def optimize_dataframe_memory(df: pd.DataFrame) -> pd.DataFrame:
    """
    Optimize DataFrame memory usage by downcasting numeric types.

    Args:
        df: DataFrame to optimize

    Returns:
        Optimized DataFrame
    """
    df_optimized = df.copy()

    # Optimize numeric columns
    for col in df_optimized.select_dtypes(include=["int64"]).columns:
        df_optimized[col] = pd.to_numeric(df_optimized[col], downcast="integer")

    for col in df_optimized.select_dtypes(include=["float64"]).columns:
        df_optimized[col] = pd.to_numeric(df_optimized[col], downcast="float")

    # Optimize object columns (strings)
    for col in df_optimized.select_dtypes(include=["object"]).columns:
        if df_optimized[col].nunique() / len(df_optimized) < 0.5:
            df_optimized[col] = df_optimized[col].astype("category")

    return df_optimized


def profile_function(func: Callable, *args, **kwargs) -> Dict[str, Any]:
    """
    Profile memory usage of a function call.

    Args:
        func: Function to profile
        *args: Function arguments
        **kwargs: Function keyword arguments

    Returns:
        Dictionary with profiling results
    """
    monitor = MemoryMonitor()

    with MemoryProfiler(func.__name__, monitor) as profiler:
        result = func(*args, **kwargs)

    memory_delta = profiler.get_memory_delta()

    return {
        "function": func.__name__,
        "result": result,
        "memory_delta": memory_delta,
        "memory_stats": monitor.get_memory_stats(),
    }


def force_garbage_collection() -> Dict[str, int]:
    """
    Force garbage collection and return collection statistics.

    Returns:
        Dictionary with garbage collection statistics
    """
    # Get counts before collection
    before_objects = len(gc.get_objects())
    before_stats = gc.get_stats()

    # Force garbage collection
    collected = gc.collect()

    # Get counts after collection
    after_objects = len(gc.get_objects())
    after_stats = gc.get_stats()

    return {
        "objects_collected": collected,
        "objects_before": before_objects,
        "objects_after": after_objects,
        "objects_freed": before_objects - after_objects,
        "gc_stats_before": before_stats,
        "gc_stats_after": after_stats,
    }


# Global memory monitor instance
global_monitor = MemoryMonitor()
