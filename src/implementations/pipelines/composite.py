"""
Composite pipeline implementation for feature selection.

This module provides pipeline composition capabilities including
nested pipelines, reusable components, and complex workflow orchestration.
"""

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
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


class CompositionMode(Enum):
    """Modes for pipeline composition."""

    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    CONDITIONAL = "conditional"
    MIXED = "mixed"


@dataclass
class PipelineComponent:
    """
    Reusable pipeline component that can be used in composition.

    Attributes:
        name (str): Name of the component.
        pipeline (PipelineRunner): The pipeline instance.
        input_mapping (Dict): Mapping for input data transformation.
        output_mapping (Dict): Mapping for output data transformation.
        enabled (bool): Whether the component is enabled.
        metadata (Dict): Additional metadata.
    """

    name: str
    pipeline: PipelineRunner
    input_mapping: Dict[str, Any] = field(default_factory=dict)
    output_mapping: Dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def execute(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> PipelineResult:
        """Execute the pipeline component."""
        if not self.enabled:
            # Return passthrough result
            return PipelineResult(
                final_data=X,
                step_results=[],
                total_execution_time=0.0,
                total_memory_usage=0.0,
                success=True,
                error=None,
                metadata={
                    "component_name": self.name,
                    "component_enabled": False,
                    "passthrough": True,
                },
            )

        # Apply input mapping if specified
        transformed_X = self._apply_input_mapping(X)
        transformed_y = y  # Can be extended for y transformation

        # Execute the pipeline
        result = self.pipeline.run(transformed_X, transformed_y)

        # Apply output mapping if specified
        if result.success and self.output_mapping:
            result.final_data = self._apply_output_mapping(result.final_data)

        # Update metadata
        result.metadata.update(
            {
                "component_name": self.name,
                "component_type": self.pipeline.__class__.__name__,
                "input_mapping_applied": bool(self.input_mapping),
                "output_mapping_applied": bool(self.output_mapping),
            }
        )

        return result

    def _apply_input_mapping(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply input data transformation mapping."""
        if not self.input_mapping:
            return X

        # Example transformations - can be extended
        transformed_X = X.copy()

        # Column filtering
        if "columns" in self.input_mapping:
            columns = self.input_mapping["columns"]
            if isinstance(columns, list):
                transformed_X = transformed_X[columns]
            elif isinstance(columns, dict):
                # Column renaming
                transformed_X = transformed_X.rename(columns=columns)

        # Data type conversions
        if "dtypes" in self.input_mapping:
            for col, dtype in self.input_mapping["dtypes"].items():
                if col in transformed_X.columns:
                    transformed_X[col] = transformed_X[col].astype(dtype)

        return transformed_X

    def _apply_output_mapping(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply output data transformation mapping."""
        if not self.output_mapping:
            return X

        # Similar to input mapping but for output
        transformed_X = X.copy()

        # Column prefix/suffix
        if "column_prefix" in self.output_mapping:
            prefix = self.output_mapping["column_prefix"]
            transformed_X.columns = [f"{prefix}{col}" for col in transformed_X.columns]

        if "column_suffix" in self.output_mapping:
            suffix = self.output_mapping["column_suffix"]
            transformed_X.columns = [f"{col}{suffix}" for col in transformed_X.columns]

        return transformed_X

    def validate(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> bool:
        """Validate the component can be executed."""
        try:
            # Check if pipeline is valid
            if not hasattr(self.pipeline, "run"):
                return False

            # Validate input mapping
            if self.input_mapping:
                transformed_X = self._apply_input_mapping(X)
                if transformed_X.empty:
                    return False

            return True
        except Exception:
            return False


class CompositePipelineStep(PipelineStep):
    """
    Pipeline step that wraps a complete pipeline as a single step.

    This allows for nested pipeline execution within larger workflows.
    """

    def __init__(
        self,
        component: PipelineComponent,
        name: Optional[str] = None,
        enabled: bool = True,
        timeout: Optional[float] = None,
    ):
        # Create a dummy transformer for the parent class
        class DummyTransformer:
            def __init__(self):
                self.name = component.name

            def fit_transform(self, X, y=None):
                return None

        super().__init__(
            transformer=DummyTransformer(), name=name or component.name, timeout=timeout
        )
        self.component = component
        self.enabled = enabled
        self.execution_time: float = 0.0
        self.memory_usage: Optional[float] = None
        self.result: Optional[PipelineResult] = None
        self.error: Optional[Exception] = None

    def execute(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> StepResult:
        """Execute the composite pipeline step."""
        if not self.enabled:
            return self._create_skipped_result(X)

        # Initialize monitoring
        memory_monitor = MemoryMonitor()
        timer = Timer()

        start_time = time.time()
        self.status = StepStatus.RUNNING

        try:
            with timer.measure(f"composite_step_{self.name}"):
                with memory_monitor.profile(f"composite_step_{self.name}") as profiler:
                    # Execute the component
                    self.result = self.component.execute(X, y)

            # Get resource usage
            timing_result = timer.stop(f"composite_step_{self.name}")
            memory_delta = profiler.get_memory_delta()

            self.execution_time = timing_result.duration_seconds
            self.memory_usage = memory_delta.get("process_memory_delta_mb", 0)

            if self.result.success:
                # Create transformation result from pipeline result
                transformation_result = TransformationResult(
                    data=self.result.final_data,
                    metadata={
                        "step_name": self.name,
                        "step_type": "composite",
                        "component_name": self.component.name,
                        "nested_pipeline_type": self.component.pipeline.__class__.__name__,
                        "nested_steps": len(self.result.step_results),
                        "nested_execution_time": self.result.total_execution_time,
                        "step_execution_time": self.execution_time,
                        "step_memory_usage_mb": self.memory_usage,
                    },
                    features_removed=[],  # Would need to aggregate from nested results
                    features_added=[],  # Would need to aggregate from nested results
                    transformation_time=self.execution_time,
                )

                self.status = StepStatus.COMPLETED

                return StepResult(
                    step_name=self.name,
                    status=StepStatus.COMPLETED,
                    result=transformation_result,
                    error=None,
                    execution_time=self.execution_time,
                    memory_usage=self.memory_usage,
                    metadata=transformation_result.metadata,
                )
            else:
                # Handle nested pipeline failure
                self.status = StepStatus.FAILED
                self.error = Exception(self.result.error)

                return StepResult(
                    step_name=self.name,
                    status=StepStatus.FAILED,
                    result=None,
                    error=self.result.error,
                    execution_time=self.execution_time,
                    memory_usage=self.memory_usage,
                    metadata={
                        "component_name": self.component.name,
                        "nested_error": self.result.error,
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
                memory_usage=self.memory_usage,
                metadata={"error": str(e), "component_name": self.component.name},
            )

    def _create_skipped_result(self, X: pd.DataFrame) -> StepResult:
        """Create a result for skipped step."""
        transformation_result = TransformationResult(
            data=X,
            metadata={
                "step_name": self.name,
                "step_type": "composite",
                "component_name": self.component.name,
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
        """Validate that the composite step can be executed."""
        return self.component.validate(X, y)

    def estimate_resources(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """Estimate resource requirements for the composite step."""
        # Base estimation - would need to query nested pipeline
        n_samples, n_features = X.shape

        # Rough estimates for nested pipeline
        base_time = (n_samples * n_features) / 1000  # Assume more complex than single step
        base_memory = (n_samples * n_features * 16) / (1024 * 1024)  # Higher memory usage

        return {
            "time_seconds": base_time,
            "memory_mb": base_memory,
            "cpu_cores": 1.0,
            "nested_pipeline": True,
            "component_name": self.component.name,
        }


class CompositePipeline(PipelineRunner):
    """
    Composite pipeline that orchestrates multiple pipeline components.

    This pipeline supports complex workflows with nested pipelines,
    conditional execution, and sophisticated data flow management.
    """

    def __init__(
        self,
        components: List[PipelineComponent] = None,
        composition_mode: CompositionMode = CompositionMode.SEQUENTIAL,
        name: Optional[str] = None,
        data_flow_strategy: str = "sequential",
        global_timeout: Optional[float] = None,
        fail_fast: bool = True,
    ):
        super().__init__(execution_mode=ExecutionMode.SEQUENTIAL, timeout=global_timeout)

        self.components = components or []
        self.composition_mode = composition_mode
        self.name = name or "CompositePipeline"
        self.data_flow_strategy = data_flow_strategy
        self.fail_fast = fail_fast
        self.execution_history: List[Dict[str, Any]] = []
        self.logger = logging.getLogger(__name__)

        # Performance monitoring
        self.memory_monitor = MemoryMonitor()
        self.timer = Timer()

        # Component registry for reusability
        self.component_registry: Dict[str, PipelineComponent] = {}

    def add_component(self, component: PipelineComponent) -> "CompositePipeline":
        """Add a pipeline component to the composition."""
        self.components.append(component)
        self.component_registry[component.name] = component
        self.logger.info(f"Added component: {component.name}")
        return self

    def add_step(self, step: PipelineStep, **kwargs) -> "CompositePipeline":
        """Add a step by wrapping it in a component."""
        # Create a basic pipeline for the step
        from src.implementations.pipelines.basic import BasicPipeline, BasicPipelineStep

        if isinstance(step, BasicPipelineStep):
            basic_pipeline = BasicPipeline([step])
        else:
            # Convert to BasicPipelineStep
            basic_step = BasicPipelineStep(step.transformer, step.name)
            basic_pipeline = BasicPipeline([basic_step])

        # Create component
        component = PipelineComponent(name=step.name, pipeline=basic_pipeline, **kwargs)

        return self.add_component(component)

    def get_component(self, name: str) -> Optional[PipelineComponent]:
        """Get a component by name."""
        return self.component_registry.get(name)

    def create_nested_pipeline(
        self,
        component_names: List[str],
        nested_mode: CompositionMode = CompositionMode.SEQUENTIAL,
        name: Optional[str] = None,
    ) -> "CompositePipeline":
        """Create a nested pipeline from existing components."""
        nested_components = []

        for comp_name in component_names:
            component = self.get_component(comp_name)
            if component:
                nested_components.append(component)
            else:
                raise ValueError(f"Component {comp_name} not found in registry")

        nested_pipeline = CompositePipeline(
            components=nested_components,
            composition_mode=nested_mode,
            name=name or f"Nested_{len(nested_components)}_Components",
        )

        return nested_pipeline

    def run(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> PipelineResult:
        """
        Execute the composite pipeline.

        Args:
            X: Input feature matrix
            y: Target vector (optional)

        Returns:
            PipelineResult with execution details
        """
        start_time = time.time()
        execution_id = f"composite_exec_{int(start_time)}"

        self.logger.info(f"Starting composite pipeline execution: {execution_id}")

        # Start memory monitoring
        self.memory_monitor.start_monitoring()

        try:
            with self.timer.measure(f"composite_pipeline_{execution_id}"):
                result = self._execute_pipeline(X, y, execution_id)

            return result

        finally:
            # Stop memory monitoring
            self.memory_monitor.stop_monitoring()

    def _execute_pipeline(
        self, X: pd.DataFrame, y: Optional[pd.Series], execution_id: str
    ) -> PipelineResult:
        """Execute the composite pipeline based on composition mode."""
        execution_record = {
            "execution_id": execution_id,
            "pipeline_name": self.name,
            "start_time": time.time(),
            "input_shape": X.shape,
            "n_components": len(self.components),
            "composition_mode": self.composition_mode.value,
            "success": False,
        }

        try:
            if self.composition_mode == CompositionMode.SEQUENTIAL:
                result = self._execute_sequential(X, y, execution_id)
            elif self.composition_mode == CompositionMode.PARALLEL:
                result = self._execute_parallel(X, y, execution_id)
            elif self.composition_mode == CompositionMode.CONDITIONAL:
                result = self._execute_conditional(X, y, execution_id)
            else:  # MIXED
                result = self._execute_mixed(X, y, execution_id)

            execution_record["success"] = result.success
            execution_record["final_shape"] = result.final_data.shape

            return result

        except Exception as e:
            execution_record["success"] = False
            execution_record["error"] = str(e)

            self.logger.error(f"Composite pipeline execution failed: {execution_id} - {str(e)}")

            return PipelineResult(
                final_data=X,
                step_results=[],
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

    def _execute_sequential(
        self, X: pd.DataFrame, y: Optional[pd.Series], execution_id: str
    ) -> PipelineResult:
        """Execute components sequentially."""
        current_data = X.copy()
        current_y = y
        all_results = []

        for component in self.components:
            if not component.enabled:
                continue

            self.logger.info(f"Executing component: {component.name}")

            # Execute component
            component_result = component.execute(current_data, current_y)
            all_results.append(component_result)

            if component_result.success:
                current_data = component_result.final_data
                self.logger.info(
                    f"Component {component.name} completed. "
                    f"Shape: {X.shape} -> {current_data.shape}"
                )
            else:
                self.logger.error(f"Component {component.name} failed: {component_result.error}")

                if self.fail_fast:
                    raise Exception(f"Component {component.name} failed: {component_result.error}")

        # Aggregate results
        total_execution_time = sum(r.total_execution_time for r in all_results)
        memory_stats = self.memory_monitor.get_memory_stats()

        return PipelineResult(
            final_data=current_data,
            step_results=self._flatten_step_results(all_results),
            total_execution_time=total_execution_time,
            total_memory_usage=memory_stats.get("process_memory", {}).get("max_mb"),
            success=True,
            error=None,
            metadata={
                "pipeline_name": self.name,
                "execution_id": execution_id,
                "pipeline_type": "composite",
                "composition_mode": self.composition_mode.value,
                "n_components": len(self.components),
                "input_shape": X.shape,
                "output_shape": current_data.shape,
                "memory_stats": memory_stats,
            },
        )

    def _execute_parallel(
        self, X: pd.DataFrame, y: Optional[pd.Series], execution_id: str
    ) -> PipelineResult:
        """Execute components in parallel and combine results."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        all_results = []

        with ThreadPoolExecutor(max_workers=len(self.components)) as executor:
            # Submit all components
            future_to_component = {
                executor.submit(component.execute, X, y): component
                for component in self.components
                if component.enabled
            }

            # Collect results
            for future in as_completed(future_to_component):
                component = future_to_component[future]
                try:
                    result = future.result()
                    all_results.append(result)

                    if result.success:
                        self.logger.info(f"Component {component.name} completed successfully")
                    else:
                        self.logger.error(f"Component {component.name} failed: {result.error}")

                        if self.fail_fast:
                            raise Exception(f"Component {component.name} failed: {result.error}")

                except Exception as e:
                    self.logger.error(f"Component {component.name} execution failed: {str(e)}")
                    if self.fail_fast:
                        raise e

        # Combine results (horizontal concatenation for parallel execution)
        successful_results = [r for r in all_results if r.success]
        if successful_results:
            combined_data = pd.concat([r.final_data for r in successful_results], axis=1)
        else:
            combined_data = X  # Fallback to original data

        # Aggregate metrics
        total_execution_time = (
            max(r.total_execution_time for r in all_results) if all_results else 0
        )
        memory_stats = self.memory_monitor.get_memory_stats()

        return PipelineResult(
            final_data=combined_data,
            step_results=self._flatten_step_results(all_results),
            total_execution_time=total_execution_time,
            total_memory_usage=memory_stats.get("process_memory", {}).get("max_mb"),
            success=len(successful_results) > 0,
            error=None,
            metadata={
                "pipeline_name": self.name,
                "execution_id": execution_id,
                "pipeline_type": "composite",
                "composition_mode": self.composition_mode.value,
                "n_components": len(self.components),
                "successful_components": len(successful_results),
                "input_shape": X.shape,
                "output_shape": combined_data.shape,
                "memory_stats": memory_stats,
            },
        )

    def _execute_conditional(
        self, X: pd.DataFrame, y: Optional[pd.Series], execution_id: str
    ) -> PipelineResult:
        """Execute components based on conditions (simplified version)."""
        # For now, implement as sequential with basic conditions
        # This can be enhanced with more sophisticated condition evaluation
        return self._execute_sequential(X, y, execution_id)

    def _execute_mixed(
        self, X: pd.DataFrame, y: Optional[pd.Series], execution_id: str
    ) -> PipelineResult:
        """Execute components using mixed strategies."""
        # For now, implement as sequential - can be enhanced
        return self._execute_sequential(X, y, execution_id)

    def _flatten_step_results(self, component_results: List[PipelineResult]) -> List[StepResult]:
        """Flatten step results from nested pipeline executions."""
        flattened_results = []

        for comp_result in component_results:
            # Add component-level result
            if comp_result.step_results:
                flattened_results.extend(comp_result.step_results)
            else:
                # Create a synthetic step result for the component
                synthetic_result = StepResult(
                    step_name=comp_result.metadata.get("component_name", "unknown"),
                    status=StepStatus.COMPLETED if comp_result.success else StepStatus.FAILED,
                    result=None,
                    error=comp_result.error,
                    execution_time=comp_result.total_execution_time,
                    memory_usage=comp_result.total_memory_usage,
                    metadata=comp_result.metadata,
                )
                flattened_results.append(synthetic_result)

        return flattened_results

    def validate_pipeline(self) -> bool:
        """Validate the composite pipeline configuration."""
        if not self.components:
            return False

        # Check for duplicate component names
        component_names = [comp.name for comp in self.components]
        if len(component_names) != len(set(component_names)):
            return False

        # Validate each component
        for component in self.components:
            if not hasattr(component.pipeline, "run"):
                return False

        return True

    def get_execution_plan(self) -> List[Dict[str, Any]]:
        """Get the execution plan for the composite pipeline."""
        plan = []

        for component in self.components:
            component_plan = {
                "type": "pipeline_component",
                "name": component.name,
                "pipeline_type": component.pipeline.__class__.__name__,
                "enabled": component.enabled,
                "composition_mode": self.composition_mode.value,
                "has_input_mapping": bool(component.input_mapping),
                "has_output_mapping": bool(component.output_mapping),
            }

            # Add nested pipeline plan if available
            if hasattr(component.pipeline, "get_execution_plan"):
                component_plan["nested_plan"] = component.pipeline.get_execution_plan()

            plan.append(component_plan)

        return plan

    def get_pipeline_metadata(self) -> Dict[str, Any]:
        """Get composite pipeline metadata."""
        return {
            "pipeline_name": self.name,
            "pipeline_type": "composite",
            "composition_mode": self.composition_mode.value,
            "data_flow_strategy": self.data_flow_strategy,
            "n_components": len(self.components),
            "enabled_components": sum(1 for c in self.components if c.enabled),
            "component_types": [c.pipeline.__class__.__name__ for c in self.components],
            "execution_mode": self.execution_mode.value,
            "fail_fast": self.fail_fast,
            "global_timeout": self.timeout,
            "n_executions": len(self.execution_history),
        }

    def create_component_from_pipeline(
        self,
        pipeline: PipelineRunner,
        name: str,
        input_mapping: Dict[str, Any] = None,
        output_mapping: Dict[str, Any] = None,
    ) -> PipelineComponent:
        """Create a reusable component from an existing pipeline."""
        component = PipelineComponent(
            name=name,
            pipeline=pipeline,
            input_mapping=input_mapping or {},
            output_mapping=output_mapping or {},
        )

        return component

    def __repr__(self) -> str:
        return f"CompositePipeline(name='{self.name}', components={len(self.components)}, mode={self.composition_mode.value})"
