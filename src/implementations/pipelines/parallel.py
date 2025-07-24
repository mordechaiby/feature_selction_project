"""
Parallel pipeline implementation for feature selection.

This module provides parallel execution of pipeline steps using
thread pools and process pools for improved performance.
"""

import logging
import threading
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Union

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


class ParallelMode(Enum):
    """Parallel execution modes."""

    THREADS = "threads"
    PROCESSES = "processes"
    MIXED = "mixed"


@dataclass
class ParallelGroup:
    """
    Group of pipeline steps that can be executed in parallel.

    Attributes:
        name (str): Name of the parallel group.
        steps (List[PipelineStep]): Steps to execute in parallel.
        combiner (Callable): Function to combine results from parallel steps.
        max_workers (int): Maximum number of workers for this group.
        timeout (float): Timeout for the group execution.
    """

    name: str
    steps: List[PipelineStep]
    combiner: Optional[Callable[[List[TransformationResult]], TransformationResult]] = None
    max_workers: Optional[int] = None
    timeout: Optional[float] = None

    def __post_init__(self):
        """Initialize default combiner if not provided."""
        if self.combiner is None:
            self.combiner = self._default_combiner

    def _default_combiner(self, results: List[TransformationResult]) -> TransformationResult:
        """
        Default combiner that concatenates features from all results.

        Args:
            results: List of transformation results to combine

        Returns:
            Combined transformation result
        """
        if not results:
            raise ValueError("No results to combine")

        if len(results) == 1:
            return results[0]

        # Combine all DataFrames horizontally
        combined_data = pd.concat([r.data for r in results], axis=1)

        # Combine metadata
        combined_metadata = {
            "combiner": "default_horizontal",
            "n_parallel_steps": len(results),
            "combined_shapes": [r.data.shape for r in results],
            "total_features_removed": sum(len(r.features_removed) for r in results),
            "total_features_added": sum(len(r.features_added) for r in results),
            "total_transformation_time": sum(r.transformation_time for r in results),
        }

        # Merge individual metadata
        for i, result in enumerate(results):
            combined_metadata[f"step_{i}_metadata"] = result.metadata

        # Combine feature lists
        all_features_removed = []
        all_features_added = []

        for result in results:
            all_features_removed.extend(result.features_removed)
            all_features_added.extend(result.features_added)

        return TransformationResult(
            data=combined_data,
            metadata=combined_metadata,
            features_removed=all_features_removed,
            features_added=all_features_added,
            transformation_time=max(r.transformation_time for r in results),
        )


class ParallelPipelineStep(PipelineStep):
    """
    Enhanced pipeline step with parallel execution capabilities.

    This step can execute with resource monitoring and parallel-aware features.
    """

    def __init__(
        self,
        selector: BaseSelector,
        name: Optional[str] = None,
        enabled: bool = True,
        priority: int = 0,
        resource_limits: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(transformer=selector, name=name)
        self.selector = selector
        self.enabled = enabled
        self.priority = priority  # Higher priority = execute first
        self.resource_limits = resource_limits or {}
        self.execution_time: float = 0.0
        self.memory_usage: Optional[float] = None
        self.result: Optional[TransformationResult] = None
        self.error: Optional[Exception] = None
        self.worker_id: Optional[str] = None

    def execute(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> StepResult:
        """
        Execute the pipeline step with resource monitoring.

        Args:
            X: Input feature matrix
            y: Target vector (optional)

        Returns:
            StepResult with execution details
        """
        if not self.enabled:
            return self._create_skipped_result(X)

        # Get worker ID for tracking
        self.worker_id = threading.current_thread().name

        # Initialize monitoring
        memory_monitor = MemoryMonitor()
        timer = Timer()

        start_time = time.time()
        start_memory = get_memory_usage()
        self.status = StepStatus.RUNNING

        try:
            with timer.measure(f"parallel_step_{self.name}") as timing_context:
                with memory_monitor.profile(f"parallel_step_{self.name}") as profiler:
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
                    "step_enabled": True,
                    "step_execution_time": self.execution_time,
                    "step_memory_usage_mb": self.memory_usage,
                    "worker_id": self.worker_id,
                    "priority": self.priority,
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
                metadata={"error": str(e), "worker_id": self.worker_id, "priority": self.priority},
            )

    def _create_skipped_result(self, X: pd.DataFrame) -> StepResult:
        """Create a result for skipped step."""
        transformation_result = TransformationResult(
            data=X,
            metadata={
                "step_name": self.name,
                "step_enabled": False,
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
            metadata={"step_enabled": False},
        )

    def validate(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> bool:
        """Validate that the step can be executed with the given data."""
        try:
            # Check resource limits
            if self.resource_limits:
                estimated_resources = self.estimate_resources(X, y)

                if "max_memory_mb" in self.resource_limits:
                    if estimated_resources["memory_mb"] > self.resource_limits["max_memory_mb"]:
                        return False

                if "max_time_seconds" in self.resource_limits:
                    if (
                        estimated_resources["time_seconds"]
                        > self.resource_limits["max_time_seconds"]
                    ):
                        return False

            # Basic validation
            if not hasattr(self.selector, "fit_transform"):
                return False

            if X.empty or len(X.columns) == 0:
                return False

            return True
        except Exception:
            return False

    def estimate_resources(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """Estimate resource requirements for execution."""
        n_samples, n_features = X.shape

        # Enhanced estimation based on selector type
        selector_type = self.selector.__class__.__name__

        # Base estimates
        base_time = (n_samples * n_features) / 10000
        base_memory = (n_samples * n_features * 8) / (1024 * 1024)

        # Adjust based on selector type
        if "PCA" in selector_type or "ICA" in selector_type:
            # Dimensionality reduction is more expensive
            time_multiplier = 3.0
            memory_multiplier = 2.0
        elif "Genetic" in selector_type or "Particle" in selector_type:
            # Evolutionary algorithms are very expensive
            time_multiplier = 10.0
            memory_multiplier = 1.5
        elif "Tree" in selector_type or "Forest" in selector_type:
            # Tree-based methods are moderately expensive
            time_multiplier = 2.0
            memory_multiplier = 1.5
        else:
            # Statistical methods are generally fast
            time_multiplier = 1.0
            memory_multiplier = 1.0

        return {
            "time_seconds": base_time * time_multiplier,
            "memory_mb": base_memory * memory_multiplier,
            "cpu_cores": 1.0,
            "priority": self.priority,
        }


class ParallelPipeline(PipelineRunner):
    """
    Parallel pipeline implementation for concurrent feature selection.

    This pipeline can execute steps in parallel using thread pools or process pools,
    with support for parallel groups and intelligent resource management.
    """

    def __init__(
        self,
        parallel_groups: List[ParallelGroup] = None,
        sequential_steps: List[PipelineStep] = None,
        name: Optional[str] = None,
        max_workers: int = 4,
        parallel_mode: ParallelMode = ParallelMode.THREADS,
        timeout: Optional[float] = None,
        fail_fast: bool = True,
    ):
        super().__init__(
            execution_mode=ExecutionMode.PARALLEL, max_workers=max_workers, timeout=timeout
        )

        self.parallel_groups = parallel_groups or []
        self.sequential_steps = sequential_steps or []
        self.name = name or "ParallelPipeline"
        self.parallel_mode = parallel_mode
        self.fail_fast = fail_fast
        self.execution_history: List[Dict[str, Any]] = []
        self.logger = logging.getLogger(__name__)

        # Performance monitoring
        self.memory_monitor = MemoryMonitor()
        self.timer = Timer()

    def add_parallel_group(self, group: ParallelGroup) -> "ParallelPipeline":
        """Add a parallel group to the pipeline."""
        self.parallel_groups.append(group)
        self.logger.info(f"Added parallel group: {group.name} with {len(group.steps)} steps")
        return self

    def add_step(
        self, step: PipelineStep, parallel_group: Optional[str] = None
    ) -> "ParallelPipeline":
        """
        Add a step to the pipeline.

        Args:
            step: Pipeline step to add
            parallel_group: Name of parallel group to add to (None for sequential)
        """
        if parallel_group:
            # Find the parallel group and add the step
            for group in self.parallel_groups:
                if group.name == parallel_group:
                    group.steps.append(step)
                    self.logger.info(f"Added step {step.name} to parallel group {parallel_group}")
                    return self

            # Create new parallel group if not found
            new_group = ParallelGroup(name=parallel_group, steps=[step])
            self.parallel_groups.append(new_group)
            self.logger.info(f"Created new parallel group {parallel_group} with step {step.name}")
        else:
            # Add as sequential step
            self.sequential_steps.append(step)
            self.logger.info(f"Added sequential step: {step.name}")

        return self

    def run(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> PipelineResult:
        """
        Execute the parallel pipeline.

        Args:
            X: Input feature matrix
            y: Target vector (optional)

        Returns:
            PipelineResult with execution details
        """
        start_time = time.time()
        execution_id = f"parallel_exec_{int(start_time)}"

        self.logger.info(f"Starting parallel pipeline execution: {execution_id}")

        # Start memory monitoring
        self.memory_monitor.start_monitoring()

        try:
            with self.timer.measure(f"parallel_pipeline_{execution_id}"):
                result = self._execute_pipeline(X, y, execution_id)

            return result

        finally:
            # Stop memory monitoring
            self.memory_monitor.stop_monitoring()

    def _execute_pipeline(
        self, X: pd.DataFrame, y: Optional[pd.Series], execution_id: str
    ) -> PipelineResult:
        """Execute the pipeline with parallel and sequential steps."""
        current_data = X.copy()
        current_y = y
        all_step_results = []

        execution_record = {
            "execution_id": execution_id,
            "pipeline_name": self.name,
            "start_time": time.time(),
            "input_shape": X.shape,
            "parallel_groups": len(self.parallel_groups),
            "sequential_steps": len(self.sequential_steps),
            "success": False,
        }

        try:
            # Execute parallel groups first
            for group in self.parallel_groups:
                self.logger.info(f"Executing parallel group: {group.name}")

                group_results = self._execute_parallel_group(group, current_data, current_y)
                all_step_results.extend(group_results)

                # Check for failures
                failed_results = [r for r in group_results if r.status == StepStatus.FAILED]
                if failed_results and self.fail_fast:
                    raise Exception(
                        f"Parallel group {group.name} failed: {failed_results[0].error}"
                    )

                # Combine results from parallel group
                successful_results = [
                    r for r in group_results if r.status == StepStatus.COMPLETED and r.result
                ]
                if successful_results:
                    transformation_results = [r.result for r in successful_results]
                    combined_result = group.combiner(transformation_results)
                    current_data = combined_result.data

                    self.logger.info(
                        f"Parallel group {group.name} completed. "
                        f"Shape: {X.shape} -> {current_data.shape}"
                    )

            # Execute sequential steps
            for step in self.sequential_steps:
                self.logger.info(f"Executing sequential step: {step.name}")

                step_result = step.execute(current_data, current_y)
                all_step_results.append(step_result)

                if step_result.status == StepStatus.COMPLETED and step_result.result:
                    current_data = step_result.result.data
                elif step_result.status == StepStatus.FAILED and self.fail_fast:
                    raise Exception(f"Sequential step {step.name} failed: {step_result.error}")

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
                    "parallel_groups": len(self.parallel_groups),
                    "sequential_steps": len(self.sequential_steps),
                    "total_steps": len(all_step_results),
                    "input_shape": X.shape,
                    "output_shape": current_data.shape,
                    "execution_mode": self.execution_mode.value,
                    "parallel_mode": self.parallel_mode.value,
                    "max_workers": self.max_workers,
                    "memory_stats": memory_stats,
                },
            )

            execution_record["success"] = True
            execution_record["final_shape"] = current_data.shape

            self.logger.info(f"Parallel pipeline execution completed: {execution_id}")

            return pipeline_result

        except Exception as e:
            execution_record["success"] = False
            execution_record["error"] = str(e)

            self.logger.error(f"Parallel pipeline execution failed: {execution_id} - {str(e)}")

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

    def _execute_parallel_group(
        self, group: ParallelGroup, X: pd.DataFrame, y: Optional[pd.Series]
    ) -> List[StepResult]:
        """Execute a parallel group of steps."""
        max_workers = group.max_workers or self.max_workers
        timeout = group.timeout or self.timeout

        # Sort steps by priority (higher priority first)
        sorted_steps = sorted(group.steps, key=lambda s: getattr(s, "priority", 0), reverse=True)

        step_results = []

        if self.parallel_mode == ParallelMode.THREADS:
            executor_class = ThreadPoolExecutor
        elif self.parallel_mode == ParallelMode.PROCESSES:
            executor_class = ProcessPoolExecutor
        else:
            # Mixed mode: use threads for I/O bound, processes for CPU bound
            executor_class = ThreadPoolExecutor  # Default to threads for now

        with executor_class(max_workers=max_workers) as executor:
            # Submit all steps
            future_to_step = {executor.submit(step.execute, X, y): step for step in sorted_steps}

            # Collect results
            for future in as_completed(future_to_step, timeout=timeout):
                step = future_to_step[future]
                try:
                    result = future.result()
                    step_results.append(result)

                    if result.status == StepStatus.COMPLETED:
                        self.logger.info(f"Parallel step {step.name} completed successfully")
                    else:
                        self.logger.warning(f"Parallel step {step.name} failed: {result.error}")

                except Exception as e:
                    # Create error result
                    error_result = StepResult(
                        step_name=step.name,
                        status=StepStatus.FAILED,
                        result=None,
                        error=str(e),
                        execution_time=0.0,
                        memory_usage=None,
                        metadata={"execution_error": str(e)},
                    )
                    step_results.append(error_result)
                    self.logger.error(f"Parallel step {step.name} execution failed: {str(e)}")

        return step_results

    def validate_pipeline(self) -> bool:
        """Validate the entire pipeline configuration."""
        # Check parallel groups
        for group in self.parallel_groups:
            if not group.steps:
                return False

            # Check for duplicate step names within group
            step_names = [step.name for step in group.steps]
            if len(step_names) != len(set(step_names)):
                return False

        # Check sequential steps
        if self.sequential_steps:
            step_names = [step.name for step in self.sequential_steps]
            if len(step_names) != len(set(step_names)):
                return False

        return True

    def get_execution_plan(self) -> List[Dict[str, Any]]:
        """Get the execution plan for the pipeline."""
        plan = []

        # Add parallel groups
        for group in self.parallel_groups:
            plan.append(
                {
                    "type": "parallel_group",
                    "name": group.name,
                    "steps": [
                        {
                            "step_name": step.name,
                            "step_type": step.selector.__class__.__name__,
                            "enabled": getattr(step, "enabled", True),
                            "priority": getattr(step, "priority", 0),
                        }
                        for step in group.steps
                    ],
                    "max_workers": group.max_workers or self.max_workers,
                    "execution_mode": "parallel",
                }
            )

        # Add sequential steps
        for step in self.sequential_steps:
            plan.append(
                {
                    "type": "sequential_step",
                    "step_name": step.name,
                    "step_type": step.selector.__class__.__name__,
                    "enabled": getattr(step, "enabled", True),
                    "execution_mode": "sequential",
                }
            )

        return plan

    def get_pipeline_metadata(self) -> Dict[str, Any]:
        """Get pipeline metadata."""
        total_steps = sum(len(group.steps) for group in self.parallel_groups) + len(
            self.sequential_steps
        )

        return {
            "pipeline_name": self.name,
            "pipeline_type": "parallel",
            "parallel_groups": len(self.parallel_groups),
            "sequential_steps": len(self.sequential_steps),
            "total_steps": total_steps,
            "max_workers": self.max_workers,
            "parallel_mode": self.parallel_mode.value,
            "execution_mode": self.execution_mode.value,
            "timeout": self.timeout,
            "fail_fast": self.fail_fast,
            "n_executions": len(self.execution_history),
        }

    def optimize_execution_order(self) -> None:
        """Optimize execution order based on resource requirements."""
        # Optimize parallel groups by resource requirements
        for group in self.parallel_groups:
            # Sort by priority and estimated resource requirements
            def sort_key(step):
                if hasattr(step, "estimate_resources"):
                    # Dummy data for estimation
                    dummy_data = pd.DataFrame({"col1": [1, 2, 3], "col2": [4, 5, 6]})
                    resources = step.estimate_resources(dummy_data)
                    return (getattr(step, "priority", 0), -resources.get("time_seconds", 0))
                return (getattr(step, "priority", 0), 0)

            group.steps.sort(key=sort_key, reverse=True)

        self.logger.info("Pipeline execution order optimized")

    def __repr__(self) -> str:
        total_steps = sum(len(group.steps) for group in self.parallel_groups) + len(
            self.sequential_steps
        )
        return f"ParallelPipeline(name='{self.name}', groups={len(self.parallel_groups)}, steps={total_steps})"
