"""
Conditional pipeline implementation for feature selection.

This module provides conditional execution of pipeline steps based on
data characteristics, previous results, and dynamic workflow control.
"""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from src.interfaces.base import BaseSelector, TransformationResult
from src.interfaces.pipeline import (
    ExecutionMode,
    PipelineResult,
    PipelineRunner,
    PipelineStep,
    StepResult,
    StepStatus,
)
from src.utils import MemoryMonitor, Timer, get_memory_usage


class ConditionType(Enum):
    """Types of conditions for conditional execution."""

    DATA_SHAPE = "data_shape"
    DATA_QUALITY = "data_quality"
    FEATURE_COUNT = "feature_count"
    PREVIOUS_RESULT = "previous_result"
    PERFORMANCE_METRIC = "performance_metric"
    CUSTOM = "custom"


@dataclass
class Condition:
    """
    Condition for conditional pipeline execution.

    Attributes:
        name (str): Name of the condition.
        condition_type (ConditionType): Type of condition.
        condition_func (Callable): Function that evaluates the condition.
        description (str): Human-readable description of the condition.
        metadata (Dict): Additional metadata for the condition.
    """

    name: str
    condition_type: ConditionType
    condition_func: Callable[[pd.DataFrame, Optional[pd.Series], Dict[str, Any]], bool]
    description: str = ""
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        """Initialize default values."""
        if self.metadata is None:
            self.metadata = {}

    def evaluate(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None, context: Dict[str, Any] = None
    ) -> bool:
        """
        Evaluate the condition.

        Args:
            X: Feature matrix
            y: Target vector (optional)
            context: Execution context with previous results

        Returns:
            True if condition is met, False otherwise
        """
        try:
            return self.condition_func(X, y, context or {})
        except Exception as e:
            logging.getLogger(__name__).error(f"Condition {self.name} evaluation failed: {str(e)}")
            return False


class ConditionalPipelineStep(PipelineStep):
    """
    Pipeline step that executes conditionally based on specified conditions.

    This step evaluates conditions before execution and can be skipped
    if conditions are not met.
    """

    def __init__(
        self,
        selector: BaseSelector,
        conditions: List[Condition],
        name: Optional[str] = None,
        enabled: bool = True,
        require_all_conditions: bool = True,
        fallback_step: Optional["ConditionalPipelineStep"] = None,
    ):
        super().__init__(transformer=selector, name=name)
        self.selector = selector
        self.conditions = conditions
        self.enabled = enabled
        self.require_all_conditions = require_all_conditions
        self.fallback_step = fallback_step
        self.execution_time: float = 0.0
        self.memory_usage: Optional[float] = None
        self.result: Optional[TransformationResult] = None
        self.error: Optional[Exception] = None
        self.condition_results: Dict[str, bool] = {}
        self.conditions_met: bool = False

    def execute(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None, context: Dict[str, Any] = None
    ) -> StepResult:
        """
        Execute the conditional pipeline step.

        Args:
            X: Input feature matrix
            y: Target vector (optional)
            context: Execution context with previous results

        Returns:
            StepResult with execution details
        """
        if not self.enabled:
            return self._create_skipped_result(X, "Step disabled")

        # Evaluate conditions
        self.conditions_met = self._evaluate_conditions(X, y, context or {})

        if not self.conditions_met:
            # Check if we have a fallback step
            if self.fallback_step:
                logging.getLogger(__name__).info(
                    f"Conditions not met for {self.name}, executing fallback"
                )
                return self.fallback_step.execute(X, y, context)
            else:
                return self._create_skipped_result(X, "Conditions not met")

        # Execute the step normally
        return self._execute_step(X, y, context)

    def _evaluate_conditions(
        self, X: pd.DataFrame, y: Optional[pd.Series], context: Dict[str, Any]
    ) -> bool:
        """Evaluate all conditions for this step."""
        if not self.conditions:
            return True

        self.condition_results = {}

        for condition in self.conditions:
            result = condition.evaluate(X, y, context)
            self.condition_results[condition.name] = result

            logging.getLogger(__name__).debug(
                f"Condition {condition.name} for step {self.name}: {result}"
            )

        if self.require_all_conditions:
            return all(self.condition_results.values())
        else:
            return any(self.condition_results.values())

    def _execute_step(
        self, X: pd.DataFrame, y: Optional[pd.Series], context: Dict[str, Any]
    ) -> StepResult:
        """Execute the actual step logic."""
        # Initialize monitoring
        memory_monitor = MemoryMonitor()
        timer = Timer()

        start_time = time.time()
        self.status = StepStatus.RUNNING

        try:
            with timer.measure(f"conditional_step_{self.name}") as timing_context:
                with memory_monitor.profile(f"conditional_step_{self.name}") as profiler:
                    # Execute the selector
                    self.result = self.selector.fit_transform(X, y)

            # Get resource usage
            memory_delta = profiler.get_memory_delta()

            self.execution_time = time.time() - start_time
            self.memory_usage = memory_delta.get("process_memory_delta_mb", 0)

            # Add step metadata
            self.result.metadata.update(
                {
                    "step_name": self.name,
                    "step_type": "conditional",
                    "conditions_met": self.conditions_met,
                    "condition_results": self.condition_results,
                    "require_all_conditions": self.require_all_conditions,
                    "step_execution_time": self.execution_time,
                    "step_memory_usage_mb": self.memory_usage,
                }
            )

            self.status = StepStatus.COMPLETED

            return StepResult(
                step_name=self.name,
                status=StepStatus.COMPLETED,
                result=self.result,
                error=None,
                execution_time=self.execution_time,
                memory_usage=self.memory_usage,
                metadata=self.result.metadata,
            )

        except Exception as e:
            self.error = e
            self.execution_time = time.time() - start_time
            self.status = StepStatus.FAILED

            return StepResult(
                step_name=self.name,
                status=StepStatus.FAILED,
                result=None,
                error=str(e),
                execution_time=self.execution_time,
                memory_usage=self.memory_usage,
                metadata={
                    "error": str(e),
                    "conditions_met": self.conditions_met,
                    "condition_results": self.condition_results,
                },
            )

    def _create_skipped_result(self, X: pd.DataFrame, reason: str) -> StepResult:
        """Create a result for skipped step."""
        transformation_result = TransformationResult(
            data=X,
            metadata={
                "step_name": self.name,
                "step_type": "conditional",
                "skipped": True,
                "skip_reason": reason,
                "conditions_met": self.conditions_met,
                "condition_results": self.condition_results,
                "n_features_in": X.shape[1],
                "n_features_out": X.shape[1],
            },
            features_removed=[],
            features_added=[],
            transformation_time=0.0,
        )

        return StepResult(
            step_name=self.name,
            status=StepStatus.SKIPPED,
            result=transformation_result,
            error=None,
            execution_time=0.0,
            memory_usage=0.0,
            metadata={
                "skipped": True,
                "skip_reason": reason,
                "conditions_met": self.conditions_met,
            },
        )

    def validate(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> bool:
        """Validate that the step can be executed with the given data."""
        try:
            # Basic validation
            if not hasattr(self.selector, "fit_transform"):
                return False

            if X.empty or len(X.columns) == 0:
                return False

            # Validate conditions
            for condition in self.conditions:
                if not callable(condition.condition_func):
                    return False

            return True
        except Exception:
            return False

    def estimate_resources(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """Estimate resource requirements for execution."""
        n_samples, n_features = X.shape

        # Base estimates (similar to parallel step)
        base_time = (n_samples * n_features) / 10000
        base_memory = (n_samples * n_features * 8) / (1024 * 1024)

        # Add overhead for condition evaluation
        condition_overhead = len(self.conditions) * 0.001  # Small overhead per condition

        return {
            "time_seconds": base_time + condition_overhead,
            "memory_mb": base_memory,
            "cpu_cores": 1.0,
            "n_conditions": len(self.conditions),
        }


class ConditionalPipeline(PipelineRunner):
    """
    Conditional pipeline implementation for dynamic feature selection workflows.

    This pipeline executes steps based on conditions and can adapt its
    execution flow based on data characteristics and previous results.
    """

    def __init__(
        self,
        steps: List[ConditionalPipelineStep] = None,
        name: Optional[str] = None,
        global_conditions: List[Condition] = None,
        fail_fast: bool = True,
        max_iterations: int = 10,
    ):
        super().__init__(execution_mode=ExecutionMode.CONDITIONAL)

        self.steps = steps or []
        self.name = name or "ConditionalPipeline"
        self.global_conditions = global_conditions or []
        self.fail_fast = fail_fast
        self.max_iterations = max_iterations
        self.execution_history: List[Dict[str, Any]] = []
        self.logger = logging.getLogger(__name__)

        # Performance monitoring
        self.memory_monitor = MemoryMonitor()
        self.timer = Timer()

    def add_step(self, step: ConditionalPipelineStep, **kwargs) -> "ConditionalPipeline":
        """Add a conditional step to the pipeline."""
        self.steps.append(step)
        self.logger.info(f"Added conditional step: {step.name}")
        return self

    def add_global_condition(self, condition: Condition) -> "ConditionalPipeline":
        """Add a global condition that applies to the entire pipeline."""
        self.global_conditions.append(condition)
        self.logger.info(f"Added global condition: {condition.name}")
        return self

    def run(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> PipelineResult:
        """
        Execute the conditional pipeline.

        Args:
            X: Input feature matrix
            y: Target vector (optional)

        Returns:
            PipelineResult with execution details
        """
        start_time = time.time()
        execution_id = f"conditional_exec_{int(start_time)}"

        self.logger.info(f"Starting conditional pipeline execution: {execution_id}")

        # Start memory monitoring
        self.memory_monitor.start_monitoring()

        try:
            with self.timer.measure(f"conditional_pipeline_{execution_id}"):
                result = self._execute_pipeline(X, y, execution_id)

            return result

        finally:
            # Stop memory monitoring
            self.memory_monitor.stop_monitoring()

    def _execute_pipeline(
        self, X: pd.DataFrame, y: Optional[pd.Series], execution_id: str
    ) -> PipelineResult:
        """Execute the conditional pipeline with dynamic workflow control."""
        current_data = X.copy()
        current_y = y
        all_step_results = []
        execution_context = {
            "execution_id": execution_id,
            "iteration": 0,
            "step_results": [],
            "global_metadata": {},
        }

        execution_record = {
            "execution_id": execution_id,
            "pipeline_name": self.name,
            "start_time": time.time(),
            "input_shape": X.shape,
            "n_steps": len(self.steps),
            "success": False,
        }

        try:
            # Check global conditions
            if not self._evaluate_global_conditions(current_data, current_y, execution_context):
                raise Exception("Global conditions not met for pipeline execution")

            # Execute steps with dynamic control
            for iteration in range(self.max_iterations):
                execution_context["iteration"] = iteration

                self.logger.info(f"Starting iteration {iteration + 1}/{self.max_iterations}")

                iteration_executed_steps = 0

                for step in self.steps:
                    # Update context with current results
                    execution_context["step_results"] = all_step_results
                    execution_context["current_data_shape"] = current_data.shape

                    self.logger.info(f"Evaluating step: {step.name}")

                    # Execute the step
                    step_result = step.execute(current_data, current_y, execution_context)
                    all_step_results.append(step_result)

                    if step_result.status == StepStatus.COMPLETED and step_result.result:
                        # Update current data for next step
                        current_data = step_result.result.data
                        iteration_executed_steps += 1

                        self.logger.info(
                            f"Step {step.name} completed. "
                            f"Shape: {X.shape} -> {current_data.shape}"
                        )

                    elif step_result.status == StepStatus.FAILED:
                        self.logger.error(f"Step {step.name} failed: {step_result.error}")

                        if self.fail_fast:
                            raise Exception(f"Step {step.name} failed: {step_result.error}")

                    elif step_result.status == StepStatus.SKIPPED:
                        self.logger.info(
                            f"Step {step.name} skipped: {step_result.metadata.get('skip_reason', 'Unknown')}"
                        )

                # Check if any steps were executed in this iteration
                if iteration_executed_steps == 0:
                    self.logger.info(f"No steps executed in iteration {iteration + 1}, stopping")
                    break

                # Check if we should continue iterations
                if not self._should_continue_iterations(current_data, current_y, execution_context):
                    self.logger.info(f"Stopping iterations after {iteration + 1} iterations")
                    break

            # Create final result
            total_execution_time = time.time() - execution_record["start_time"]
            memory_stats = self.memory_monitor.get_memory_stats()

            pipeline_result = PipelineResult(
                final_data=current_data,
                step_results=all_step_results,
                total_execution_time=total_execution_time,
                total_memory_usage=memory_stats.get("process_memory", {}).get("max_mb"),
                success=True,
                error=None,
                metadata={
                    "pipeline_name": self.name,
                    "execution_id": execution_id,
                    "pipeline_type": "conditional",
                    "n_steps": len(self.steps),
                    "n_iterations": iteration + 1,
                    "input_shape": X.shape,
                    "output_shape": current_data.shape,
                    "execution_mode": self.execution_mode.value,
                    "memory_stats": memory_stats,
                    "global_conditions": len(self.global_conditions),
                },
            )

            execution_record["success"] = True
            execution_record["final_shape"] = current_data.shape
            execution_record["n_iterations"] = iteration + 1

            self.logger.info(f"Conditional pipeline execution completed: {execution_id}")

            return pipeline_result

        except Exception as e:
            execution_record["success"] = False
            execution_record["error"] = str(e)

            self.logger.error(f"Conditional pipeline execution failed: {execution_id} - {str(e)}")

            return PipelineResult(
                final_data=current_data,
                step_results=all_step_results,
                total_execution_time=time.time() - execution_record["start_time"],
                total_memory_usage=self.memory_monitor.get_memory_stats()
                .get("process_memory", {})
                .get("max_mb"),
                success=False,
                error=str(e),
                metadata={
                    "pipeline_name": self.name,
                    "execution_id": execution_id,
                    "error": str(e),
                },
            )

        finally:
            execution_record["end_time"] = time.time()
            execution_record["total_time"] = (
                execution_record["end_time"] - execution_record["start_time"]
            )
            self.execution_history.append(execution_record)

    def _evaluate_global_conditions(
        self, X: pd.DataFrame, y: Optional[pd.Series], context: Dict[str, Any]
    ) -> bool:
        """Evaluate global conditions for the pipeline."""
        if not self.global_conditions:
            return True

        for condition in self.global_conditions:
            if not condition.evaluate(X, y, context):
                self.logger.warning(f"Global condition {condition.name} not met")
                return False

        return True

    def _should_continue_iterations(
        self, X: pd.DataFrame, y: Optional[pd.Series], context: Dict[str, Any]
    ) -> bool:
        """Determine if iterations should continue based on convergence criteria."""
        # Simple convergence check - can be enhanced
        if context["iteration"] >= self.max_iterations - 1:
            return False

        # Check if data shape has stabilized
        if len(context["step_results"]) >= 2:
            recent_results = context["step_results"][-2:]
            if all(r.result for r in recent_results):
                if recent_results[0].result.data.shape == recent_results[1].result.data.shape:
                    return False

        return True

    def validate_pipeline(self) -> bool:
        """Validate the entire pipeline configuration."""
        if not self.steps:
            return False

        # Check for duplicate step names
        step_names = [step.name for step in self.steps]
        if len(step_names) != len(set(step_names)):
            return False

        # Validate each step
        for step in self.steps:
            if not isinstance(step, ConditionalPipelineStep):
                return False

            # Validate conditions
            for condition in step.conditions:
                if not callable(condition.condition_func):
                    return False

        return True

    def get_execution_plan(self) -> List[Dict[str, Any]]:
        """Get the execution plan for the conditional pipeline."""
        plan = []

        # Add global conditions
        if self.global_conditions:
            plan.append(
                {
                    "type": "global_conditions",
                    "conditions": [
                        {
                            "name": condition.name,
                            "type": condition.condition_type.value,
                            "description": condition.description,
                        }
                        for condition in self.global_conditions
                    ],
                }
            )

        # Add steps
        for step in self.steps:
            plan.append(
                {
                    "type": "conditional_step",
                    "step_name": step.name,
                    "step_type": step.selector.__class__.__name__,
                    "enabled": step.enabled,
                    "conditions": [
                        {
                            "name": condition.name,
                            "type": condition.condition_type.value,
                            "description": condition.description,
                        }
                        for condition in step.conditions
                    ],
                    "require_all_conditions": step.require_all_conditions,
                    "has_fallback": step.fallback_step is not None,
                    "execution_mode": "conditional",
                }
            )

        return plan

    def get_pipeline_metadata(self) -> Dict[str, Any]:
        """Get pipeline metadata."""
        total_conditions = sum(len(step.conditions) for step in self.steps) + len(
            self.global_conditions
        )

        return {
            "pipeline_name": self.name,
            "pipeline_type": "conditional",
            "n_steps": len(self.steps),
            "n_global_conditions": len(self.global_conditions),
            "total_conditions": total_conditions,
            "max_iterations": self.max_iterations,
            "execution_mode": self.execution_mode.value,
            "fail_fast": self.fail_fast,
            "n_executions": len(self.execution_history),
        }

    def __repr__(self) -> str:
        return f"ConditionalPipeline(name='{self.name}', steps={len(self.steps)}, conditions={len(self.global_conditions)})"


# Predefined condition functions
class ConditionFunctions:
    """Collection of predefined condition functions for common use cases."""

    @staticmethod
    def min_features(min_count: int) -> Callable:
        """Condition that requires minimum number of features."""

        def condition_func(
            X: pd.DataFrame, y: Optional[pd.Series], context: Dict[str, Any]
        ) -> bool:
            return X.shape[1] >= min_count

        return condition_func

    @staticmethod
    def max_features(max_count: int) -> Callable:
        """Condition that requires maximum number of features."""

        def condition_func(
            X: pd.DataFrame, y: Optional[pd.Series], context: Dict[str, Any]
        ) -> bool:
            return X.shape[1] <= max_count

        return condition_func

    @staticmethod
    def min_samples(min_count: int) -> Callable:
        """Condition that requires minimum number of samples."""

        def condition_func(
            X: pd.DataFrame, y: Optional[pd.Series], context: Dict[str, Any]
        ) -> bool:
            return X.shape[0] >= min_count

        return condition_func

    @staticmethod
    def missing_values_threshold(threshold: float) -> Callable:
        """Condition based on missing values percentage."""

        def condition_func(
            X: pd.DataFrame, y: Optional[pd.Series], context: Dict[str, Any]
        ) -> bool:
            missing_pct = X.isnull().sum().sum() / (X.shape[0] * X.shape[1])
            return missing_pct <= threshold

        return condition_func

    @staticmethod
    def feature_variance_threshold(threshold: float) -> Callable:
        """Condition based on minimum feature variance."""

        def condition_func(
            X: pd.DataFrame, y: Optional[pd.Series], context: Dict[str, Any]
        ) -> bool:
            numeric_cols = X.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) == 0:
                return False
            min_variance = X[numeric_cols].var().min()
            return min_variance >= threshold

        return condition_func

    @staticmethod
    def previous_step_success(step_name: str) -> Callable:
        """Condition based on previous step success."""

        def condition_func(
            X: pd.DataFrame, y: Optional[pd.Series], context: Dict[str, Any]
        ) -> bool:
            step_results = context.get("step_results", [])
            for result in step_results:
                if result.step_name == step_name:
                    return result.status == StepStatus.COMPLETED
            return False

        return condition_func

    @staticmethod
    def feature_reduction_achieved(min_reduction_pct: float) -> Callable:
        """Condition based on feature reduction percentage."""

        def condition_func(
            X: pd.DataFrame, y: Optional[pd.Series], context: Dict[str, Any]
        ) -> bool:
            step_results = context.get("step_results", [])
            if not step_results:
                return False

            # Find the first successful result to compare against
            for result in step_results:
                if result.status == StepStatus.COMPLETED and result.result:
                    original_features = result.result.metadata.get("n_features_in", X.shape[1])
                    current_features = X.shape[1]
                    reduction_pct = (original_features - current_features) / original_features * 100
                    return reduction_pct >= min_reduction_pct

            return False

        return condition_func
