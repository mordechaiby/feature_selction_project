"""
Experiment interfaces for the feature selection system.

This module defines interfaces for experiment management and result handling.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Union

import pandas as pd

from .base import BaseExperiment
from .pipeline import PipelineResult


class ExperimentStatus(Enum):
    """Status of an experiment."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class ExperimentResult:
    """Result of running an experiment."""

    experiment_name: str
    status: ExperimentStatus
    start_time: datetime
    end_time: Optional[datetime]
    pipeline_result: Optional[PipelineResult]
    metrics: Dict[str, float]
    artifacts: Dict[str, Any]
    error: Optional[str]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> Optional[float]:
        """Experiment duration in seconds."""
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return None

    @property
    def success(self) -> bool:
        """Whether the experiment was successful."""
        return self.status == ExperimentStatus.COMPLETED


@dataclass
class ExperimentConfig:
    """Configuration for an experiment."""

    name: str
    description: str
    pipeline_config: Dict[str, Any]
    model_config: Dict[str, Any]
    evaluation_config: Dict[str, Any]
    timeout: Optional[float] = None
    retry_count: int = 0
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


class ExperimentRunner(ABC):
    """
    Abstract base class for experiment runners.

    Experiment runners manage the execution of experiments and collection of results.
    """

    def __init__(self, max_concurrent: int = 1, timeout: Optional[float] = None):
        self.max_concurrent = max_concurrent
        self.timeout = timeout
        self.experiments: List[BaseExperiment] = []
        self.results: List[ExperimentResult] = []
        self.metadata: Dict[str, Any] = {}

    @abstractmethod
    def add_experiment(self, experiment: BaseExperiment) -> "ExperimentRunner":
        """
        Add an experiment to the runner.

        Args:
            experiment: Experiment to add

        Returns:
            Self for method chaining
        """
        pass

    @abstractmethod
    def run_experiment(
        self, experiment: BaseExperiment, X: pd.DataFrame, y: pd.Series
    ) -> ExperimentResult:
        """
        Run a single experiment.

        Args:
            experiment: Experiment to run
            X: Feature matrix
            y: Target vector

        Returns:
            ExperimentResult with execution details
        """
        pass

    @abstractmethod
    def run_all(self, X: pd.DataFrame, y: pd.Series) -> List[ExperimentResult]:
        """
        Run all experiments.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            List of ExperimentResult objects
        """
        pass

    @abstractmethod
    def get_summary(self) -> pd.DataFrame:
        """
        Get a summary of all experiment results.

        Returns:
            DataFrame with experiment summaries
        """
        pass

    @abstractmethod
    def save_results(self, path: str, format: str = "csv") -> None:
        """
        Save experiment results to file.

        Args:
            path: Output file path
            format: Output format ('csv', 'json', 'parquet')
        """
        pass


class ExperimentTracker(ABC):
    """
    Abstract base class for experiment tracking.

    Experiment trackers log and monitor experiment execution.
    """

    @abstractmethod
    def log_experiment_start(self, experiment: BaseExperiment) -> None:
        """
        Log the start of an experiment.

        Args:
            experiment: Experiment that started
        """
        pass

    @abstractmethod
    def log_experiment_end(self, experiment: BaseExperiment, result: ExperimentResult) -> None:
        """
        Log the end of an experiment.

        Args:
            experiment: Experiment that ended
            result: Experiment result
        """
        pass

    @abstractmethod
    def log_metric(
        self, experiment_name: str, metric_name: str, value: float, step: Optional[int] = None
    ) -> None:
        """
        Log a metric value.

        Args:
            experiment_name: Name of the experiment
            metric_name: Name of the metric
            value: Metric value
            step: Optional step number
        """
        pass

    @abstractmethod
    def log_artifact(self, experiment_name: str, artifact_name: str, artifact: Any) -> None:
        """
        Log an artifact.

        Args:
            experiment_name: Name of the experiment
            artifact_name: Name of the artifact
            artifact: Artifact data
        """
        pass

    @abstractmethod
    def get_experiment_history(
        self, experiment_name: Optional[str] = None
    ) -> List[ExperimentResult]:
        """
        Get experiment history.

        Args:
            experiment_name: Optional experiment name to filter by

        Returns:
            List of historical experiment results
        """
        pass


class ExperimentComparator(ABC):
    """
    Abstract base class for experiment comparison.

    Experiment comparators analyze and compare experiment results.
    """

    @abstractmethod
    def compare_experiments(
        self, results: List[ExperimentResult], metrics: List[str]
    ) -> pd.DataFrame:
        """
        Compare experiments based on specified metrics.

        Args:
            results: List of experiment results
            metrics: List of metrics to compare

        Returns:
            DataFrame with comparison results
        """
        pass

    @abstractmethod
    def rank_experiments(
        self, results: List[ExperimentResult], metric: str, ascending: bool = False
    ) -> List[ExperimentResult]:
        """
        Rank experiments by a specific metric.

        Args:
            results: List of experiment results
            metric: Metric to rank by
            ascending: Whether to rank in ascending order

        Returns:
            List of ranked experiment results
        """
        pass

    @abstractmethod
    def find_best_experiment(
        self, results: List[ExperimentResult], metric: str, ascending: bool = False
    ) -> Optional[ExperimentResult]:
        """
        Find the best experiment based on a metric.

        Args:
            results: List of experiment results
            metric: Metric to optimize
            ascending: Whether lower values are better

        Returns:
            Best experiment result or None if no valid results
        """
        pass

    @abstractmethod
    def generate_report(self, results: List[ExperimentResult], output_path: str) -> None:
        """
        Generate a comprehensive comparison report.

        Args:
            results: List of experiment results
            output_path: Path to save the report
        """
        pass
