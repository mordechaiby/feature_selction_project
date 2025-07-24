"""
Pipeline interfaces for the feature selection system.

This module defines interfaces for pipeline steps and pipeline execution.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Union

import pandas as pd

from .base import BaseTransformer, TransformationResult


class ExecutionMode(Enum):
    """Pipeline execution modes."""

    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    CONDITIONAL = "conditional"


class StepStatus(Enum):
    """Status of a pipeline step."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    TIMEOUT = "timeout"


@dataclass
class StepResult:
    """Result of executing a pipeline step."""

    step_name: str
    status: StepStatus
    result: Optional[TransformationResult]
    error: Optional[str]
    execution_time: float
    memory_usage: Optional[float]
    metadata: Dict[str, Any]


@dataclass
class PipelineResult:
    """Result of executing a pipeline."""

    final_data: pd.DataFrame
    step_results: List[StepResult]
    total_execution_time: float
    total_memory_usage: Optional[float]
    success: bool
    error: Optional[str]
    metadata: Dict[str, Any]


class PipelineStep(ABC):
    """
    Abstract base class for pipeline steps.

    Pipeline steps wrap transformers with execution logic.
    """

    def __init__(
        self,
        transformer: BaseTransformer,
        name: Optional[str] = None,
        timeout: Optional[float] = None,
        retry_count: int = 0,
        skip_on_error: bool = False,
    ):
        self.transformer = transformer
        self.name = name or transformer.name
        self.timeout = timeout
        self.retry_count = retry_count
        self.skip_on_error = skip_on_error
        self.status = StepStatus.PENDING
        self.metadata: Dict[str, Any] = {}

    @abstractmethod
    def execute(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> StepResult:
        """
        Execute the pipeline step.

        Args:
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            StepResult with execution details
        """
        pass

    @abstractmethod
    def validate(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> bool:
        """
        Validate that the step can be executed with the given data.

        Args:
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            True if valid, False otherwise
        """
        pass

    @abstractmethod
    def estimate_resources(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """
        Estimate resource requirements for execution.

        Args:
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            Dictionary with resource estimates (time, memory, etc.)
        """
        pass


class PipelineRunner(ABC):
    """
    Abstract base class for pipeline runners.

    Pipeline runners execute sequences of steps with different strategies.
    """

    def __init__(
        self,
        execution_mode: ExecutionMode = ExecutionMode.SEQUENTIAL,
        max_workers: Optional[int] = None,
        timeout: Optional[float] = None,
    ):
        self.execution_mode = execution_mode
        self.max_workers = max_workers
        self.timeout = timeout
        self.steps: List[PipelineStep] = []
        self.metadata: Dict[str, Any] = {}

    @abstractmethod
    def add_step(self, step: PipelineStep, **kwargs) -> "PipelineRunner":
        """
        Add a step to the pipeline.

        Args:
            step: Pipeline step to add
            **kwargs: Additional parameters for step execution

        Returns:
            Self for method chaining
        """
        pass

    @abstractmethod
    def run(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> PipelineResult:
        """
        Execute the pipeline.

        Args:
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            PipelineResult with execution details
        """
        pass

    @abstractmethod
    def validate_pipeline(self) -> bool:
        """
        Validate the entire pipeline configuration.

        Returns:
            True if valid, False otherwise
        """
        pass

    @abstractmethod
    def get_execution_plan(self) -> List[Dict[str, Any]]:
        """
        Get the execution plan for the pipeline.

        Returns:
            List of step execution details
        """
        pass


class ConditionalStep(PipelineStep):
    """
    Pipeline step that executes conditionally based on data or previous results.
    """

    def __init__(
        self,
        transformer: BaseTransformer,
        condition: Callable[[pd.DataFrame, Optional[pd.Series]], bool],
        **kwargs,
    ):
        super().__init__(transformer, **kwargs)
        self.condition = condition

    @abstractmethod
    def check_condition(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> bool:
        """
        Check if the condition is met for execution.

        Args:
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            True if condition is met, False otherwise
        """
        pass


class ParallelGroup:
    """
    Group of steps that can be executed in parallel.
    """

    def __init__(self, name: str, steps: List[PipelineStep], combiner: Optional[Callable] = None):
        self.name = name
        self.steps = steps
        self.combiner = combiner or self._default_combiner

    def _default_combiner(self, results: List[TransformationResult]) -> TransformationResult:
        """
        Default combiner that takes intersection of features.

        Args:
            results: List of transformation results

        Returns:
            Combined transformation result
        """
        if not results:
            raise ValueError("No results to combine")

        # Take intersection of features
        common_features = set(results[0].data.columns)
        for result in results[1:]:
            common_features &= set(result.data.columns)

        if not common_features:
            raise ValueError("No common features found in parallel results")

        # Use first result as base and select common features
        base_result = results[0]
        combined_data = base_result.data[sorted(common_features)]

        # Combine metadata
        combined_metadata = {
            "parallel_group": self.name,
            "num_results": len(results),
            "common_features": len(common_features),
            "individual_results": [r.metadata for r in results],
        }

        return TransformationResult(
            data=combined_data,
            metadata=combined_metadata,
            features_removed=list(set(base_result.data.columns) - common_features),
            features_added=[],
            transformation_time=sum(r.transformation_time for r in results),
            memory_usage=sum(r.memory_usage or 0 for r in results) or None,
        )
