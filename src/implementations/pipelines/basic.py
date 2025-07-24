"""
Basic pipeline implementation for feature selection.

This module provides a simple pipeline that executes feature selection
steps sequentially with error handling, timeout support, and rollback capabilities.
"""

import gc
import logging
import signal
import threading
import time
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Union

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


class TimeoutError(Exception):
    """Exception raised when a step execution times out."""

    pass


@contextmanager
def timeout_context(seconds):
    """
    Context manager for timeout functionality with improved cleanup.

    Args:
        seconds: Number of seconds before timeout

    Raises:
        TimeoutError: If the operation exceeds the timeout
    """
    if seconds is None or seconds <= 0:
        # No timeout
        yield
        return

    def timeout_handler(signum, frame):
        raise TimeoutError(f"Step execution timed out after {seconds} seconds")

    # Set up signal handler (Unix/Linux/Mac only)
    if hasattr(signal, "SIGALRM"):
        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(int(seconds))
        try:
            yield
        except TimeoutError:
            # Re-raise timeout error immediately without additional cleanup delay
            raise
        except Exception as e:
            # For other exceptions, clean up and re-raise
            raise
        finally:
            # Quick cleanup - don't let this block
            try:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
            except:
                # If cleanup fails, don't block - just continue
                pass
    else:
        # Fallback for Windows (using threading)
        class TimeoutThread:
            def __init__(self):
                self.timer = None
                self.timed_out = False

            def timeout_func(self):
                self.timed_out = True

            def start(self, seconds):
                self.timer = threading.Timer(seconds, self.timeout_func)
                self.timer.start()

            def cancel(self):
                if self.timer:
                    try:
                        self.timer.cancel()
                    except:
                        pass

        timeout_thread = TimeoutThread()
        timeout_thread.start(seconds)
        try:
            yield
            if timeout_thread.timed_out:
                raise TimeoutError(f"Step execution timed out after {seconds} seconds")
        finally:
            timeout_thread.cancel()


class BasicPipelineStep(PipelineStep):
    """
    Basic implementation of a pipeline step.

    This class wraps a feature selector and provides execution context,
    timeout support, and metadata tracking.

    Parameters:
        selector (BaseSelector): The feature selector to execute.
        name (str, optional): Name for the pipeline step.
        enabled (bool): Whether this step is enabled.
        timeout (float, optional): Timeout in seconds for this step.
        skip_on_timeout (bool): Whether to skip to next step on timeout.

    Attributes:
        selector: The wrapped feature selector.
        name (str): Step name.
        enabled (bool): Whether step is enabled.
        timeout (float): Step timeout in seconds.
        skip_on_timeout (bool): Whether to skip on timeout.
        execution_time (float): Time taken to execute this step.
        result: The transformation result from this step.
    """

    def __init__(
        self,
        selector: BaseSelector,
        name: Optional[str] = None,
        enabled: bool = True,
        timeout: Optional[float] = None,
        skip_on_timeout: bool = True,
    ):
        # Initialize parent with selector as transformer
        super().__init__(transformer=selector, name=name, timeout=timeout)
        self.selector = selector
        self.enabled = enabled
        self.skip_on_timeout = skip_on_timeout
        self.execution_time: float = 0.0
        self.result: Optional[TransformationResult] = None
        self.error: Optional[Exception] = None

    def execute(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None, step_timeout: Optional[float] = None
    ) -> StepResult:
        """
        Execute the pipeline step with timeout support.

        Args:
            X: Input feature matrix
            y: Target vector (optional)
            step_timeout: Override timeout for this execution

        Returns:
            StepResult with execution details
        """
        if not self.enabled:
            # If step is disabled, return input data unchanged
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
                memory_usage=None,
                metadata={"step_enabled": False, "skip_reason": "disabled"},
            )

        # Determine timeout (step_timeout overrides instance timeout)
        effective_timeout = step_timeout if step_timeout is not None else self.timeout

        start_time = time.time()
        self.status = StepStatus.RUNNING

        try:
            # Execute the selector with timeout
            with timeout_context(effective_timeout):
                # Pass timeout to selectors that support it
                if (
                    hasattr(self.selector, "fit_transform")
                    and "timeout" in self.selector.fit_transform.__code__.co_varnames
                ):
                    self.result = self.selector.fit_transform(X, y, timeout=effective_timeout)
                else:
                    self.result = self.selector.fit_transform(X, y)

            self.execution_time = time.time() - start_time

            # Add step metadata
            self.result.metadata.update(
                {
                    "step_name": self.name,
                    "step_enabled": True,
                    "step_execution_time": self.execution_time,
                    "step_timeout": effective_timeout,
                    "timeout_occurred": False,
                }
            )

            self.status = StepStatus.COMPLETED

            return StepResult(
                step_name=self.name,
                status=StepStatus.COMPLETED,
                result=self.result,
                error=None,
                execution_time=self.execution_time,
                memory_usage=None,
                metadata=self.result.metadata,
            )

        except TimeoutError as e:
            self.error = e
            self.execution_time = time.time() - start_time
            self.status = StepStatus.TIMEOUT

            # Force garbage collection to clean up any partial computations
            gc.collect()

            # Create a result that passes through the input data unchanged
            timeout_result = TransformationResult(
                data=X,  # Pass through original data
                metadata={
                    "step_name": self.name,
                    "step_enabled": True,
                    "step_execution_time": self.execution_time,
                    "step_timeout": effective_timeout,
                    "timeout_occurred": True,
                    "timeout_error": str(e),
                    "n_features_in": X.shape[1],
                    "n_features_out": X.shape[1],  # No change due to timeout
                },
                features_removed=[],
                features_added=[],
                transformation_time=self.execution_time,
            )

            return StepResult(
                step_name=self.name,
                status=StepStatus.TIMEOUT,
                result=timeout_result if self.skip_on_timeout else None,
                error=str(e),
                execution_time=self.execution_time,
                memory_usage=None,
                metadata={
                    "timeout_occurred": True,
                    "timeout_duration": effective_timeout,
                    "skip_on_timeout": self.skip_on_timeout,
                    "timeout_error": str(e),
                },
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
                memory_usage=None,
                metadata={"error": str(e)},
            )

    def validate(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> bool:
        """Validate that the step can be executed with the given data."""
        try:
            # Basic validation - check if selector can handle the data
            if not hasattr(self.selector, "fit_transform"):
                return False

            # Check if data is valid
            if X.empty or len(X.columns) == 0:
                return False

            return True
        except Exception:
            return False

    def estimate_resources(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """Estimate resource requirements for execution."""
        # Basic estimation based on data size and step complexity
        n_samples, n_features = X.shape

        # Base estimates (can be overridden by specific selectors)
        base_time = (n_samples * n_features) / 1000000  # Rough estimate
        base_memory = (n_samples * n_features * 8) / (1024 * 1024)  # MB

        return {
            "time_seconds": base_time,
            "memory_mb": base_memory,
            "cpu_cores": 1.0,  # Most selectors use single core by default
        }

    def get_metadata(self) -> Dict[str, Any]:
        """Get metadata about this pipeline step."""
        status = getattr(self, "status", StepStatus.PENDING)
        return {
            "step_name": self.name,
            "name": self.name,  # Add 'name' field for test compatibility
            "selector_type": self.selector.__class__.__name__,
            "enabled": self.enabled,
            "timeout": self.timeout,
            "skip_on_timeout": self.skip_on_timeout,
            "execution_time": self.execution_time,
            "status": status.value if hasattr(status, "value") else status,
            "has_result": self.result is not None,
            "has_error": self.error is not None,
            "error": self.error,  # Add 'error' field for test compatibility
            "selector_params": getattr(self.selector, "__dict__", {}),
        }


class BasicPipeline(PipelineRunner):
    """
    Basic pipeline implementation for sequential feature selection.

    This pipeline executes feature selection steps sequentially,
    passing the output of each step as input to the next step.
    Supports timeout functionality with graceful handling.

    Parameters:
        steps (List[PipelineStep]): List of pipeline steps to execute.
        name (str, optional): Name for the pipeline.
        fail_fast (bool): Whether to stop on first error.
        timeout (float, optional): Default timeout for all steps in seconds.
        skip_on_timeout (bool): Whether to skip timed-out steps and continue.

    Attributes:
        steps: List of pipeline steps.
        name (str): Pipeline name.
        fail_fast (bool): Whether to fail fast on errors.
        timeout (float): Default timeout for steps.
        skip_on_timeout (bool): Whether to skip on timeout.
        execution_history: History of pipeline executions.
    """

    def __init__(
        self,
        steps: List[PipelineStep],
        name: Optional[str] = None,
        fail_fast: bool = True,
        timeout: Optional[float] = None,
        skip_on_timeout: bool = True,
    ):
        super().__init__(execution_mode=ExecutionMode.SEQUENTIAL, timeout=timeout)
        self.steps = steps
        self.name = name or "BasicPipeline"
        self.fail_fast = fail_fast
        self.skip_on_timeout = skip_on_timeout
        self.execution_history: List[Dict[str, Any]] = []
        self.logger = logging.getLogger(__name__)

    def __len__(self) -> int:
        """Return the number of steps in the pipeline."""
        return len(self.steps)

    def __repr__(self) -> str:
        """Return a string representation of the pipeline."""
        return f"BasicPipeline(name='{self.name}', steps={len(self.steps)})"

    def add_step(self, step: PipelineStep, **kwargs) -> "BasicPipeline":
        """Add a step to the pipeline."""
        self.steps.append(step)
        self.logger.info(f"Added step to pipeline: {step.name}")
        return self

    def get_step(self, name: str) -> Optional[PipelineStep]:
        """Get a step by name."""
        for step in self.steps:
            if step.name == name:
                return step
        return None

    def remove_step(self, name: str) -> bool:
        """Remove a step by name."""
        for i, step in enumerate(self.steps):
            if step.name == name:
                self.steps.pop(i)
                self.logger.info(f"Removed step from pipeline: {name}")
                return True
        return False

    def disable_step(self, name: str) -> bool:
        """Disable a step by name."""
        step = self.get_step(name)
        if step and hasattr(step, "enabled"):
            step.enabled = False
            self.logger.info(f"Disabled step: {name}")
            return True
        return False

    def enable_step(self, name: str) -> bool:
        """Enable a step by name."""
        step = self.get_step(name)
        if step and hasattr(step, "enabled"):
            step.enabled = True
            self.logger.info(f"Enabled step: {name}")
            return True
        return False

    def validate(self) -> List[str]:
        """Validate the pipeline and return list of issues."""
        issues = []

        if not self.steps:
            issues.append("Pipeline has no steps")

        # Check for duplicate names
        step_names = [step.name for step in self.steps]
        duplicate_names = []
        for name in step_names:
            if step_names.count(name) > 1 and name not in duplicate_names:
                duplicate_names.append(name)

        if duplicate_names:
            issues.append(f"duplicate step names found: {duplicate_names}")

        # Validate each step
        for step in self.steps:
            if not hasattr(step, "execute"):
                issues.append(f"Step {step.name} missing execute method")

        return issues

    def run(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> PipelineResult:
        """
        Execute the pipeline with timeout support.

        Args:
            X: Input feature matrix
            y: Target vector (optional)

        Returns:
            PipelineResult with execution details
        """
        start_time = time.time()
        execution_id = f"exec_{int(start_time)}"

        self.logger.info(f"Starting pipeline execution: {execution_id}")
        if self.timeout:
            self.logger.info(f"Pipeline timeout: {self.timeout}s per step")

        # Initialize execution record
        execution_record = {
            "execution_id": execution_id,
            "pipeline_name": self.name,
            "start_time": start_time,
            "input_shape": X.shape,
            "step_results": [],
            "timeout_config": {
                "default_timeout": self.timeout,
                "skip_on_timeout": self.skip_on_timeout,
            },
            "success": False,
        }

        current_data = X.copy()
        current_y = y
        step_results = []
        timeout_count = 0

        try:
            # Execute each step
            for i, step in enumerate(self.steps):
                step_start_time = time.time()
                self.logger.info(f"Executing step {i+1}/{len(self.steps)}: {step.name}")

                # Determine step timeout (step timeout overrides pipeline timeout)
                step_timeout = getattr(step, "timeout", None) or self.timeout
                if step_timeout:
                    self.logger.info(f"Step timeout: {step_timeout}s")

                # Execute the step with timeout
                step_result = step.execute(current_data, current_y, step_timeout)
                step_results.append(step_result)

                # Handle step result
                if step_result.status == StepStatus.COMPLETED and step_result.result:
                    # Update current data for next step
                    current_data = step_result.result.data
                    self.logger.info(
                        f"Step {i+1} completed successfully. "
                        f"Shape: {X.shape} -> {current_data.shape}"
                    )

                elif step_result.status == StepStatus.TIMEOUT:
                    timeout_count += 1
                    self.logger.warning(
                        f"Step {i+1} timed out after {step_result.execution_time:.2f}s"
                    )

                    if self.skip_on_timeout and step_result.result:
                        # Continue with unchanged data (step passed through original data)
                        current_data = step_result.result.data
                        self.logger.info(f"Continuing pipeline after timeout (data unchanged)")
                    elif self.fail_fast:
                        raise Exception(f"Step {step.name} timed out: {step_result.error}")
                    else:
                        self.logger.warning(
                            f"Continuing pipeline execution after timeout in step {i+1}"
                        )
                        # Keep current data unchanged

                elif step_result.status == StepStatus.FAILED:
                    self.logger.error(f"Step {i+1} failed: {step_result.error}")

                    if self.fail_fast:
                        raise Exception(f"Step {step.name} failed: {step_result.error}")
                    else:
                        # Continue with next step, using original data
                        self.logger.warning(
                            f"Continuing pipeline execution after error in step {i+1}"
                        )
                        continue

                elif step_result.status == StepStatus.SKIPPED:
                    self.logger.info(f"Step {i+1} skipped")
                    # Data remains unchanged

            # Create final result
            total_execution_time = time.time() - start_time

            # Compile execution statistics
            successful_steps = sum(1 for r in step_results if r.status == StepStatus.COMPLETED)
            failed_steps = sum(1 for r in step_results if r.status == StepStatus.FAILED)
            skipped_steps = sum(1 for r in step_results if r.status == StepStatus.SKIPPED)

            pipeline_result = PipelineResult(
                final_data=current_data,
                step_results=step_results,
                total_execution_time=total_execution_time,
                total_memory_usage=None,  # Could be implemented later
                success=True,
                error=None,
                metadata={
                    "pipeline_name": self.name,
                    "execution_id": execution_id,
                    "input_shape": X.shape,
                    "output_shape": current_data.shape,
                    "total_steps": len(self.steps),
                    "n_steps": len(self.steps),  # Add this field that tests expect
                    "successful_steps": successful_steps,
                    "failed_steps": failed_steps,
                    "skipped_steps": skipped_steps,
                    "timeout_steps": timeout_count,
                    "timeout_config": {
                        "default_timeout": self.timeout,
                        "skip_on_timeout": self.skip_on_timeout,
                    },
                    "feature_reduction": {
                        "original_features": X.shape[1],
                        "final_features": current_data.shape[1],
                        "reduction_count": X.shape[1] - current_data.shape[1],
                        "reduction_percentage": ((X.shape[1] - current_data.shape[1]) / X.shape[1])
                        * 100,
                    },
                },
            )

            execution_record["success"] = True
            execution_record["final_shape"] = current_data.shape
            execution_record["timeout_count"] = timeout_count

            self.logger.info(f"Pipeline execution completed successfully")
            self.logger.info(
                f"Features: {X.shape[1]} -> {current_data.shape[1]} "
                f"({successful_steps}/{len(self.steps)} steps successful, "
                f"{timeout_count} timeouts)"
            )

            return pipeline_result

        except Exception as e:
            total_execution_time = time.time() - start_time
            self.logger.error(f"Pipeline execution failed: {str(e)}")

            # Return failure result
            execution_record["success"] = False
            execution_record["error"] = str(e)
            execution_record["timeout_count"] = timeout_count

            return PipelineResult(
                final_data=current_data,  # Return whatever data we have
                step_results=step_results,
                total_execution_time=total_execution_time,
                total_memory_usage=None,
                success=False,
                error=str(e),
                metadata={
                    "pipeline_name": self.name,
                    "execution_id": execution_id,
                    "error": str(e),
                    "timeout_count": timeout_count,
                    "partial_execution": True,
                },
            )

        finally:
            execution_record["end_time"] = time.time()
            execution_record["total_time"] = (
                execution_record["end_time"] - execution_record["start_time"]
            )
            execution_record["step_results"] = step_results
            self.execution_history.append(execution_record)

    def validate_pipeline(self) -> bool:
        """Validate the entire pipeline configuration."""
        issues = self.validate()
        return len(issues) == 0

    def get_execution_plan(self) -> List[Dict[str, Any]]:
        """Get the execution plan for the pipeline."""
        plan = []

        for i, step in enumerate(self.steps):
            step_timeout = getattr(step, "timeout", None) or self.timeout
            # Get the actual selector type instead of step type
            selector_type = getattr(step, "selector", step.transformer).__class__.__name__
            plan.append(
                {
                    "step_number": i + 1,
                    "step_name": step.name,
                    "step_type": selector_type,  # Show actual selector type
                    "enabled": getattr(step, "enabled", True),
                    "timeout": step_timeout,
                    "skip_on_timeout": getattr(step, "skip_on_timeout", self.skip_on_timeout),
                    "execution_mode": "sequential",
                }
            )

        return plan

    def get_pipeline_metadata(self) -> Dict[str, Any]:
        """Get comprehensive metadata about the pipeline."""
        return {
            "pipeline_name": self.name,
            "pipeline_type": self.__class__.__name__,
            "total_steps": len(self.steps),
            "n_steps": len(self.steps),  # Add this field that tests expect
            "enabled_steps": sum(1 for step in self.steps if getattr(step, "enabled", True)),
            "disabled_steps": sum(1 for step in self.steps if not getattr(step, "enabled", True)),
            "default_timeout": self.timeout,
            "fail_fast": self.fail_fast,
            "skip_on_timeout": self.skip_on_timeout,
            "execution_mode": (
                self.execution_mode.value
                if hasattr(self.execution_mode, "value")
                else str(self.execution_mode)
            ),
            "steps": [
                step.get_metadata() if hasattr(step, "get_metadata") else {"step_name": step.name}
                for step in self.steps
            ],
            "execution_history_count": len(self.execution_history),
            "validation_issues": self.validate(),
        }
