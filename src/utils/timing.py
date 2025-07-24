"""
Timing utilities for the feature selection system.

This module provides timing measurement, timeout management,
and performance tracking utilities.
"""

import functools
import signal
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional


@dataclass
class TimingResult:
    """
    Result of a timing operation.

    Attributes:
        operation (str): Name of the operation timed.
        start_time (datetime): When the operation started.
        end_time (datetime): When the operation ended.
        duration_seconds (float): Duration in seconds.
        success (bool): Whether the operation completed successfully.
        error (str, optional): Error message if operation failed.
        metadata (Dict): Additional metadata about the operation.
    """

    operation: str
    start_time: datetime
    end_time: datetime
    duration_seconds: float
    success: bool
    error: Optional[str] = None
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        """Initialize default values."""
        if self.metadata is None:
            self.metadata = {}


class Timer:
    """
    Timer class for measuring execution time.

    This class provides methods to start, stop, and measure execution time
    of operations with support for nested timing and statistics.

    Attributes:
        timings (Dict[str, List[TimingResult]]): Dictionary of timing results.
        active_timers (Dict[str, datetime]): Currently active timers.
    """

    def __init__(self):
        self.timings: Dict[str, List[TimingResult]] = {}
        self.active_timers: Dict[str, datetime] = {}
        self._lock = threading.Lock()

    def start(self, operation: str) -> None:
        """
        Start timing an operation.

        Args:
            operation: Name of the operation to time
        """
        with self._lock:
            self.active_timers[operation] = datetime.now()

    def stop(self, operation: str, metadata: Optional[Dict[str, Any]] = None) -> TimingResult:
        """
        Stop timing an operation and record the result.

        Args:
            operation: Name of the operation
            metadata: Additional metadata to store

        Returns:
            TimingResult with timing information
        """
        end_time = datetime.now()

        with self._lock:
            if operation not in self.active_timers:
                raise ValueError(f"No active timer found for operation: {operation}")

            start_time = self.active_timers.pop(operation)
            duration = (end_time - start_time).total_seconds()

            result = TimingResult(
                operation=operation,
                start_time=start_time,
                end_time=end_time,
                duration_seconds=duration,
                success=True,
                metadata=metadata or {},
            )

            # Store result
            if operation not in self.timings:
                self.timings[operation] = []
            self.timings[operation].append(result)

            return result

    def time_operation(self, operation: str, func: Callable, *args, **kwargs) -> TimingResult:
        """
        Time a function call.

        Args:
            operation: Name of the operation
            func: Function to time
            *args: Function arguments
            **kwargs: Function keyword arguments

        Returns:
            TimingResult with timing information and function result
        """
        self.start(operation)

        try:
            result = func(*args, **kwargs)
            timing_result = self.stop(operation, metadata={"result": result})
            return timing_result
        except Exception as e:
            # Stop timer and record error
            end_time = datetime.now()
            with self._lock:
                start_time = self.active_timers.pop(operation, datetime.now())
                duration = (end_time - start_time).total_seconds()

                error_result = TimingResult(
                    operation=operation,
                    start_time=start_time,
                    end_time=end_time,
                    duration_seconds=duration,
                    success=False,
                    error=str(e),
                )

                if operation not in self.timings:
                    self.timings[operation] = []
                self.timings[operation].append(error_result)

            raise e

    def get_stats(self, operation: str) -> Dict[str, Any]:
        """
        Get timing statistics for an operation.

        Args:
            operation: Name of the operation

        Returns:
            Dictionary with timing statistics
        """
        with self._lock:
            if operation not in self.timings:
                return {"operation": operation, "count": 0}

            results = self.timings[operation]
            successful_results = [r for r in results if r.success]
            failed_results = [r for r in results if not r.success]

            if not successful_results:
                return {
                    "operation": operation,
                    "count": len(results),
                    "success_count": 0,
                    "failure_count": len(failed_results),
                }

            durations = [r.duration_seconds for r in successful_results]

            return {
                "operation": operation,
                "count": len(results),
                "success_count": len(successful_results),
                "failure_count": len(failed_results),
                "duration_stats": {
                    "min_seconds": min(durations),
                    "max_seconds": max(durations),
                    "mean_seconds": sum(durations) / len(durations),
                    "total_seconds": sum(durations),
                },
                "latest_result": results[-1] if results else None,
            }

    def get_all_stats(self) -> Dict[str, Dict[str, Any]]:
        """
        Get timing statistics for all operations.

        Returns:
            Dictionary with statistics for all operations
        """
        return {op: self.get_stats(op) for op in self.timings.keys()}

    def get_all_results(self) -> Dict[str, List[TimingResult]]:
        """
        Get all timing results for all operations.

        Returns:
            Dictionary with all timing results
        """
        with self._lock:
            return {op: results.copy() for op, results in self.timings.items()}

    def clear(self, operation: Optional[str] = None) -> None:
        """
        Clear timing results.

        Args:
            operation: Specific operation to clear (None for all)
        """
        with self._lock:
            if operation:
                if operation in self.timings:
                    del self.timings[operation]
                if operation in self.active_timers:
                    del self.active_timers[operation]
            else:
                self.timings.clear()
                self.active_timers.clear()

    @contextmanager
    def measure(self, operation: str, metadata: Optional[Dict[str, Any]] = None):
        """
        Context manager for timing operations.

        Args:
            operation: Name of the operation
            metadata: Additional metadata to store

        Yields:
            TimingResult that will be populated when context exits
        """
        self.start(operation)
        result = None

        try:
            yield result
            result = self.stop(operation, metadata)
        except Exception as e:
            # Handle error case
            end_time = datetime.now()
            with self._lock:
                start_time = self.active_timers.pop(operation, datetime.now())
                duration = (end_time - start_time).total_seconds()

                result = TimingResult(
                    operation=operation,
                    start_time=start_time,
                    end_time=end_time,
                    duration_seconds=duration,
                    success=False,
                    error=str(e),
                )

                if operation not in self.timings:
                    self.timings[operation] = []
                self.timings[operation].append(result)

            raise e


class TimeoutManager:
    """
    Manager for handling operation timeouts.

    This class provides methods to set timeouts for operations and
    handle timeout exceptions gracefully.
    """

    def __init__(self, default_timeout: float = 300.0):
        self.default_timeout = default_timeout
        self.active_timeouts: Dict[str, threading.Timer] = {}
        self._lock = threading.Lock()

    @contextmanager
    def timeout(self, seconds: Optional[float] = None, operation: str = "operation"):
        """
        Context manager for operation timeout.

        Args:
            seconds: Timeout in seconds (uses default if None)
            operation: Name of the operation for logging

        Raises:
            TimeoutError: If operation exceeds timeout
        """
        timeout_seconds = seconds or self.default_timeout

        # Set up timeout handler
        def timeout_handler():
            raise TimeoutError(f"Operation '{operation}' timed out after {timeout_seconds} seconds")

        # Start timeout timer
        timer = threading.Timer(timeout_seconds, timeout_handler)
        timer.start()

        with self._lock:
            self.active_timeouts[operation] = timer

        try:
            yield
        finally:
            # Cancel timeout timer
            timer.cancel()
            with self._lock:
                if operation in self.active_timeouts:
                    del self.active_timeouts[operation]

    def cancel_timeout(self, operation: str) -> bool:
        """
        Cancel a timeout for an operation.

        Args:
            operation: Name of the operation

        Returns:
            True if timeout was cancelled, False if not found
        """
        with self._lock:
            if operation in self.active_timeouts:
                self.active_timeouts[operation].cancel()
                del self.active_timeouts[operation]
                return True
            return False

    def cancel_all_timeouts(self) -> int:
        """
        Cancel all active timeouts.

        Returns:
            Number of timeouts cancelled
        """
        with self._lock:
            count = len(self.active_timeouts)
            for timer in self.active_timeouts.values():
                timer.cancel()
            self.active_timeouts.clear()
            return count


def timing_decorator(operation: str = None, timer: Timer = None):
    """
    Decorator for timing function calls.

    Args:
        operation: Name of the operation (uses function name if None)
        timer: Timer instance to use (creates new if None)

    Returns:
        Decorated function
    """

    def decorator(func: Callable) -> Callable:
        nonlocal operation, timer

        if operation is None:
            operation = func.__name__

        if timer is None:
            timer = Timer()

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return timer.time_operation(operation, func, *args, **kwargs)

        # Attach timer to function for access to stats
        wrapper.timer = timer
        wrapper.operation = operation

        return wrapper

    return decorator


def timeout_decorator(seconds: float, operation: str = None):
    """
    Decorator for adding timeout to function calls.

    Args:
        seconds: Timeout in seconds
        operation: Name of the operation (uses function name if None)

    Returns:
        Decorated function
    """

    def decorator(func: Callable) -> Callable:
        nonlocal operation

        if operation is None:
            operation = func.__name__

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            timeout_manager = TimeoutManager()

            with timeout_manager.timeout(seconds, operation):
                return func(*args, **kwargs)

        return wrapper

    return decorator


def benchmark_function(func: Callable, iterations: int = 1, *args, **kwargs) -> Dict[str, Any]:
    """
    Benchmark a function by running it multiple times.

    Args:
        func: Function to benchmark
        iterations: Number of iterations to run
        *args: Function arguments
        **kwargs: Function keyword arguments

    Returns:
        Dictionary with benchmark results
    """
    timer = Timer()
    results = []

    for i in range(iterations):
        operation = f"{func.__name__}_iteration_{i}"
        result = timer.time_operation(operation, func, *args, **kwargs)
        results.append(result)

    # Calculate statistics
    durations = [r.duration_seconds for r in results if r.success]
    successful_runs = len(durations)
    failed_runs = len(results) - successful_runs

    if not durations:
        return {
            "function": func.__name__,
            "iterations": iterations,
            "successful_runs": 0,
            "failed_runs": failed_runs,
            "error": "All runs failed",
        }

    return {
        "function": func.__name__,
        "iterations": iterations,
        "successful_runs": successful_runs,
        "failed_runs": failed_runs,
        "duration_stats": {
            "min_seconds": min(durations),
            "max_seconds": max(durations),
            "mean_seconds": sum(durations) / len(durations),
            "total_seconds": sum(durations),
            "std_seconds": (
                sum((d - sum(durations) / len(durations)) ** 2 for d in durations) / len(durations)
            )
            ** 0.5,
        },
        "results": results,
    }


def measure_execution_time(func: Callable, *args, **kwargs) -> tuple:
    """
    Measure execution time of a function.

    Args:
        func: Function to measure
        *args: Function arguments
        **kwargs: Function keyword arguments

    Returns:
        Tuple of (result, duration_seconds)
    """
    start_time = time.time()
    result = func(*args, **kwargs)
    duration = time.time() - start_time

    return result, duration


class PerformanceTracker:
    """
    Performance tracker for monitoring operation performance over time.

    This class maintains a history of performance metrics and provides
    analysis capabilities for performance monitoring.
    """

    def __init__(self, max_history: int = 1000):
        self.max_history = max_history
        self.performance_history: List[TimingResult] = []
        self._lock = threading.Lock()

    def record_performance(self, result: TimingResult) -> None:
        """
        Record a performance result.

        Args:
            result: TimingResult to record
        """
        with self._lock:
            self.performance_history.append(result)

            # Maintain history size limit
            if len(self.performance_history) > self.max_history:
                self.performance_history = self.performance_history[-self.max_history :]

    def get_performance_trends(
        self, operation: str = None, time_window: Optional[timedelta] = None
    ) -> Dict[str, Any]:
        """
        Get performance trends for operations.

        Args:
            operation: Specific operation to analyze (None for all)
            time_window: Time window to analyze (None for all history)

        Returns:
            Dictionary with performance trend analysis
        """
        with self._lock:
            results = self.performance_history.copy()

        # Filter by operation if specified
        if operation:
            results = [r for r in results if r.operation == operation]

        # Filter by time window if specified
        if time_window:
            cutoff_time = datetime.now() - time_window
            results = [r for r in results if r.start_time >= cutoff_time]

        if not results:
            return {"operation": operation, "results": 0}

        # Calculate trends
        successful_results = [r for r in results if r.success]
        if not successful_results:
            return {"operation": operation, "results": len(results), "all_failed": True}

        durations = [r.duration_seconds for r in successful_results]

        # Calculate moving averages if enough data
        moving_avg = []
        window_size = min(10, len(durations))
        for i in range(window_size - 1, len(durations)):
            avg = sum(durations[i - window_size + 1 : i + 1]) / window_size
            moving_avg.append(avg)

        return {
            "operation": operation or "all_operations",
            "total_results": len(results),
            "successful_results": len(successful_results),
            "success_rate": len(successful_results) / len(results),
            "duration_stats": {
                "min_seconds": min(durations),
                "max_seconds": max(durations),
                "mean_seconds": sum(durations) / len(durations),
                "latest_seconds": durations[-1] if durations else 0,
            },
            "moving_average": moving_avg,
            "trend_direction": (
                "improving"
                if len(moving_avg) > 1 and moving_avg[-1] < moving_avg[0]
                else "degrading"
            ),
        }

    def clear_history(self) -> None:
        """Clear performance history."""
        with self._lock:
            self.performance_history.clear()


# Global instances
global_timer = Timer()
global_timeout_manager = TimeoutManager()
global_performance_tracker = PerformanceTracker()
