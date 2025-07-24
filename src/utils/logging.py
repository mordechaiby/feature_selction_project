"""
Comprehensive logging system for feature selection framework.

This module provides a centralized logging solution that:
- Automatically saves logs to experiment/run folders
- Maintains console output for user feedback
- Supports multiple log levels and formats
- Integrates seamlessly with existing experiment structure
- Replaces print statements throughout the codebase

Usage:
    from src.utils.logging import get_experiment_logger, setup_experiment_logging

    # For pipeline/experiment runs
    logger = setup_experiment_logging("pipeline_12345", "/path/to/experiment/folder")
    logger.info("🚀 Starting feature selection pipeline")
    logger.debug("Processing 1000 features...")
    logger.warning("⚠️ Timeout occurred in step 3")
    logger.error("❌ Pipeline failed: Missing target column")

    # For regular modules
    logger = get_experiment_logger(__name__)
    logger.info("Computing correlations for 500 features...")
"""

import logging
import os
import sys
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


class ExperimentFormatter(logging.Formatter):
    """Custom formatter for experiment logs with emojis and clean formatting."""

    # Define emoji mapping for different log levels
    EMOJI_MAP = {
        logging.DEBUG: "🔧",
        logging.INFO: "📊",
        logging.WARNING: "⚠️",
        logging.ERROR: "❌",
        logging.CRITICAL: "🚨",
    }

    def __init__(self, include_emoji: bool = True, include_timestamp: bool = True):
        self.include_emoji = include_emoji
        self.include_timestamp = include_timestamp

        if include_timestamp:
            fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        else:
            fmt = "%(name)s - %(levelname)s - %(message)s"

        super().__init__(fmt, datefmt="%Y-%m-%d %H:%M:%S")

    def format(self, record):
        # Add emoji if enabled and message doesn't already have one
        if self.include_emoji:
            emoji = self.EMOJI_MAP.get(record.levelno, "📝")
            if not any(char in record.getMessage()[:5] for char in "🚀📊🔧⚠️❌🚨✅📁🎯🔍💾"):
                record.msg = f"{emoji} {record.msg}"

        return super().format(record)


class ExperimentLogManager:
    """Manages logging for experiments with automatic file and console output."""

    def __init__(self):
        self._loggers: Dict[str, logging.Logger] = {}
        self._current_experiment: Optional[str] = None
        self._current_log_dir: Optional[Path] = None
        self._lock = threading.Lock()

    def setup_experiment_logging(
        self,
        experiment_id: str,
        log_directory: str,
        log_level: int = logging.INFO,
        console_level: int = logging.INFO,
        file_level: int = logging.DEBUG,
        enable_console: bool = True,
    ) -> logging.Logger:
        """
        Setup logging for a specific experiment.

        Args:
            experiment_id: Unique identifier for the experiment
            log_directory: Directory where log files will be saved
            log_level: Overall logging level
            console_level: Log level for console output
            file_level: Log level for file output
            enable_console: Whether to enable console logging

        Returns:
            Configured logger for the experiment
        """
        with self._lock:
            self._current_experiment = experiment_id
            self._current_log_dir = Path(log_directory)
            self._current_log_dir.mkdir(parents=True, exist_ok=True)

            # Create main experiment logger
            logger_name = f"experiment.{experiment_id}"
            logger = logging.getLogger(logger_name)

            # Clear existing handlers to avoid duplication
            logger.handlers.clear()
            logger.setLevel(log_level)
            logger.propagate = False

            # File handler - saves to experiment folder
            log_file = self._current_log_dir / f"{experiment_id}.log"
            file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
            file_handler.setLevel(file_level)
            file_formatter = ExperimentFormatter(include_emoji=False, include_timestamp=True)
            file_handler.setFormatter(file_formatter)
            logger.addHandler(file_handler)

            # Console handler - for user feedback
            if enable_console:
                console_handler = logging.StreamHandler(sys.stdout)
                console_handler.setLevel(console_level)
                console_formatter = ExperimentFormatter(include_emoji=True, include_timestamp=False)
                console_handler.setFormatter(console_formatter)
                logger.addHandler(console_handler)

            # Store logger reference
            self._loggers[logger_name] = logger

            # Log the setup
            logger.info(f"🚀 Experiment logging initialized: {experiment_id}")
            logger.debug(f"Log directory: {log_directory}")
            logger.debug(f"Log file: {log_file}")

            return logger

    def get_experiment_logger(self, name: str = None) -> logging.Logger:
        """
        Get logger for current experiment or create a standard logger.

        Args:
            name: Logger name (usually __name__)

        Returns:
            Logger instance
        """
        if self._current_experiment:
            # Return experiment-specific logger
            experiment_logger_name = f"experiment.{self._current_experiment}"
            if experiment_logger_name in self._loggers:
                return self._loggers[experiment_logger_name]

        # Fallback to standard logger with experiment-aware configuration
        logger_name = name or "feature_selection"
        logger = logging.getLogger(logger_name)

        if not logger.handlers:
            # Setup basic logging if no experiment is active
            logger.setLevel(logging.INFO)

            # Console handler only for non-experiment logging
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(logging.INFO)
            console_formatter = ExperimentFormatter(include_emoji=True, include_timestamp=False)
            console_handler.setFormatter(console_formatter)
            logger.addHandler(console_handler)

            logger.propagate = False

        return logger

    def create_step_logger(self, step_name: str) -> logging.Logger:
        """
        Create a logger for a specific pipeline step.

        Args:
            step_name: Name of the pipeline step

        Returns:
            Logger configured for the step
        """
        if not self._current_experiment:
            return self.get_experiment_logger(f"step.{step_name}")

        # Create step-specific log file
        step_log_file = self._current_log_dir / f"{self._current_experiment}_step_{step_name}.log"

        step_logger_name = f"experiment.{self._current_experiment}.step.{step_name}"
        step_logger = logging.getLogger(step_logger_name)

        if step_logger_name not in self._loggers:
            step_logger.handlers.clear()
            step_logger.setLevel(logging.DEBUG)
            step_logger.propagate = False

            # Step-specific file handler
            step_file_handler = logging.FileHandler(step_log_file, mode="w", encoding="utf-8")
            step_file_handler.setLevel(logging.DEBUG)
            step_formatter = ExperimentFormatter(include_emoji=False, include_timestamp=True)
            step_file_handler.setFormatter(step_formatter)
            step_logger.addHandler(step_file_handler)

            # Also log to main experiment log
            if self._current_experiment:
                main_logger = self.get_experiment_logger()
                step_logger.addHandler(main_logger.handlers[0])  # Add file handler

            self._loggers[step_logger_name] = step_logger

        return self._loggers[step_logger_name]

    def finalize_experiment_logging(self) -> Optional[str]:
        """
        Finalize logging for current experiment and return log file path.

        Returns:
            Path to the main log file, or None if no experiment is active
        """
        if self._current_experiment and self._current_log_dir:
            log_file = self._current_log_dir / f"{self._current_experiment}.log"

            # Get the main logger and log completion
            logger = self.get_experiment_logger()
            logger.info(f"✅ Experiment logging completed: {self._current_experiment}")
            logger.info(f"📁 Log saved to: {log_file}")

            # Close handlers
            for handler in logger.handlers[:]:
                handler.close()
                logger.removeHandler(handler)

            # Clear current experiment
            experiment_id = self._current_experiment
            self._current_experiment = None
            log_dir = self._current_log_dir
            self._current_log_dir = None

            # Clean up logger references
            for logger_name in list(self._loggers.keys()):
                if experiment_id in logger_name:
                    del self._loggers[logger_name]

            return str(log_file)

        return None


# Global instance
_log_manager = ExperimentLogManager()


def setup_experiment_logging(
    experiment_id: str,
    log_directory: str,
    log_level: int = logging.INFO,
    console_level: int = logging.INFO,
    file_level: int = logging.DEBUG,
    enable_console: bool = True,
) -> logging.Logger:
    """
    Setup logging for a specific experiment.

    This is the main function to call at the start of any experiment or pipeline run.

    Args:
        experiment_id: Unique identifier for the experiment
        log_directory: Directory where log files will be saved
        log_level: Overall logging level
        console_level: Log level for console output
        file_level: Log level for file output
        enable_console: Whether to enable console logging

    Returns:
        Configured logger for the experiment

    Example:
        logger = setup_experiment_logging("pipeline_12345", "experiments/pipeline_12345/")
        logger.info("Starting feature selection...")
    """
    return _log_manager.setup_experiment_logging(
        experiment_id, log_directory, log_level, console_level, file_level, enable_console
    )


def get_experiment_logger(name: str = None) -> logging.Logger:
    """
    Get logger for current experiment or create a standard logger.

    This is the main function to call from any module that needs logging.

    Args:
        name: Logger name (usually __name__)

    Returns:
        Logger instance

    Example:
        logger = get_experiment_logger(__name__)
        logger.info("Processing correlations...")
    """
    return _log_manager.get_experiment_logger(name)


def create_step_logger(step_name: str) -> logging.Logger:
    """
    Create a logger for a specific pipeline step.

    Args:
        step_name: Name of the pipeline step

    Returns:
        Logger configured for the step

    Example:
        step_logger = create_step_logger("variance_threshold")
        step_logger.debug("Filtering low variance features...")
    """
    return _log_manager.create_step_logger(step_name)


def finalize_experiment_logging() -> Optional[str]:
    """
    Finalize logging for current experiment and return log file path.

    Call this at the end of an experiment to properly close log files.

    Returns:
        Path to the main log file, or None if no experiment is active

    Example:
        log_file = finalize_experiment_logging()
        if log_file:
            print(f"Logs saved to: {log_file}")
    """
    return _log_manager.finalize_experiment_logging()


@contextmanager
def experiment_logging_context(experiment_id: str, log_directory: str, **kwargs):
    """
    Context manager for experiment logging.

    Automatically sets up and finalizes logging for an experiment.

    Args:
        experiment_id: Unique identifier for the experiment
        log_directory: Directory where log files will be saved
        **kwargs: Additional arguments for setup_experiment_logging

    Yields:
        Configured logger for the experiment

    Example:
        with experiment_logging_context("pipeline_12345", "experiments/pipeline_12345/") as logger:
            logger.info("Starting pipeline...")
            # ... do work ...
            logger.info("Pipeline completed")
        # Logs are automatically finalized
    """
    logger = setup_experiment_logging(experiment_id, log_directory, **kwargs)
    try:
        yield logger
    finally:
        finalize_experiment_logging()


# Utility functions for common logging patterns


def log_dataframe_info(logger: logging.Logger, df, name: str = "DataFrame"):
    """Log information about a DataFrame."""
    logger.info(f"📊 {name}: {df.shape[0]} samples × {df.shape[1]} features")

    # Only compute expensive operations for smaller datasets or when debug level is enabled
    if df.shape[1] <= 1000 and logger.isEnabledFor(logging.DEBUG):
        logger.debug(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        logger.debug(f"Columns: {list(df.columns)}")
    elif logger.isEnabledFor(logging.DEBUG):
        # For large datasets, use faster memory estimation
        estimated_mb = df.shape[0] * df.shape[1] * 8 / 1024**2  # Rough estimate for float64
        logger.debug(f"Memory usage (estimated): {estimated_mb:.2f} MB")
        logger.debug(f"Columns: [{df.columns[0]}, ..., {df.columns[-1]}] ({df.shape[1]} total)")


def log_step_start(logger: logging.Logger, step_name: str, **kwargs):
    """Log the start of a pipeline step."""
    logger.info(f"🔧 Starting step: {step_name}")
    for key, value in kwargs.items():
        logger.debug(f"  {key}: {value}")


def log_step_completion(logger: logging.Logger, step_name: str, execution_time: float, **kwargs):
    """Log the completion of a pipeline step."""
    logger.info(f"✅ Completed step: {step_name} ({execution_time:.2f}s)")
    for key, value in kwargs.items():
        logger.info(f"  {key}: {value}")


def log_feature_reduction(logger: logging.Logger, before: int, after: int, step_name: str = ""):
    """Log feature reduction information."""
    reduction = before - after
    percentage = (reduction / before) * 100 if before > 0 else 0
    logger.info(f"📉 Features reduced: {before} → {after} ({reduction} removed, {percentage:.1f}%)")
    if step_name:
        logger.debug(f"Step: {step_name}")


def log_performance_metrics(logger: logging.Logger, metrics: Dict[str, Any]):
    """Log performance metrics."""
    logger.info("📈 Performance metrics:")
    for metric, value in metrics.items():
        if isinstance(value, float):
            logger.info(f"  {metric}: {value:.4f}")
        else:
            logger.info(f"  {metric}: {value}")


def log_experiment_summary(logger: logging.Logger, summary: Dict[str, Any]):
    """Log experiment summary information."""
    logger.info("📋 Experiment Summary:")
    logger.info("=" * 50)
    for key, value in summary.items():
        if isinstance(value, float):
            logger.info(f"  {key}: {value:.4f}")
        elif isinstance(value, dict):
            logger.info(f"  {key}:")
            for subkey, subvalue in value.items():
                logger.info(f"    {subkey}: {subvalue}")
        else:
            logger.info(f"  {key}: {value}")
