"""
Tests for pipeline implementations.
"""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.implementations.pipelines.basic import BasicPipeline, BasicPipelineStep
from src.implementations.selectors.missing import DropMissingSelector
from src.implementations.selectors.statistical import ANOVASelector
from src.implementations.selectors.variance import VarianceThresholdSelector
from src.interfaces.base import TransformationResult
from src.interfaces.pipeline import PipelineResult, StepResult, StepStatus


class TestBasicPipelineStep:
    """Test BasicPipelineStep."""

    def test_initialization(self):
        """Test step initialization."""
        selector = VarianceThresholdSelector(threshold=0.1)
        step = BasicPipelineStep(selector, name="test_step")

        assert step.selector == selector
        assert step.name == "test_step"
        assert step.enabled == True
        assert step.execution_time == 0.0
        assert step.result is None
        assert step.error is None

    def test_execute_enabled_step(self):
        """Test executing an enabled step."""
        X = pd.DataFrame(
            {"high_var": [1, 2, 3, 4, 5], "low_var": [1, 1, 1, 1, 1], "medium_var": [1, 1, 2, 2, 3]}
        )

        selector = VarianceThresholdSelector(threshold=0.1)
        step = BasicPipelineStep(selector, name="variance_step")

        result = step.execute(X)

        assert isinstance(result, StepResult)
        assert result.status == StepStatus.COMPLETED
        assert result.step_name == "variance_step"
        assert result.result is not None
        assert isinstance(result.result, TransformationResult)
        assert result.error is None
        assert result.execution_time >= 0  # Can be 0 for very fast operations
        assert step.result == result.result
        assert step.execution_time >= 0  # Can be 0 for very fast operations
        assert step.error is None

    def test_execute_disabled_step(self):
        """Test executing a disabled step."""
        X = pd.DataFrame(
            {"high_var": [1, 2, 3, 4, 5], "low_var": [1, 1, 1, 1, 1], "medium_var": [1, 1, 2, 2, 3]}
        )

        selector = VarianceThresholdSelector(threshold=0.1)
        step = BasicPipelineStep(selector, name="variance_step", enabled=False)

        result = step.execute(X)

        assert isinstance(result, StepResult)
        assert result.status == StepStatus.SKIPPED
        assert result.result is not None
        assert result.result.data.equals(X)  # Data should be unchanged
        assert result.result.metadata["step_enabled"] == False
        assert len(result.result.features_removed) == 0
        assert len(result.result.features_added) == 0

    def test_validate(self):
        """Test step validation."""
        selector = VarianceThresholdSelector(threshold=0.1)
        step = BasicPipelineStep(selector, name="test_step")

        # Valid data
        X = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
        assert step.validate(X) == True

        # Empty data
        X_empty = pd.DataFrame()
        assert step.validate(X_empty) == False

        # No columns
        X_no_cols = pd.DataFrame(index=[0, 1, 2])
        assert step.validate(X_no_cols) == False

    def test_estimate_resources(self):
        """Test resource estimation."""
        selector = VarianceThresholdSelector(threshold=0.1)
        step = BasicPipelineStep(selector, name="test_step")

        X = pd.DataFrame(np.random.randn(100, 10))
        resources = step.estimate_resources(X)

        assert "time_seconds" in resources
        assert "memory_mb" in resources
        assert "cpu_cores" in resources
        assert resources["time_seconds"] > 0
        assert resources["memory_mb"] > 0
        assert resources["cpu_cores"] == 1.0

    def test_get_metadata(self):
        """Test getting step metadata."""
        selector = VarianceThresholdSelector(threshold=0.1)
        step = BasicPipelineStep(selector, name="test_step")

        metadata = step.get_metadata()

        assert metadata["step_name"] == "test_step"
        assert metadata["selector_type"] == "VarianceThresholdSelector"
        assert metadata["enabled"] == True
        assert metadata["execution_time"] == 0.0
        assert metadata["status"] == StepStatus.PENDING.value
        assert metadata["error"] is None


class TestBasicPipeline:
    """Test BasicPipeline."""

    def test_initialization(self):
        """Test pipeline initialization."""
        step1 = BasicPipelineStep(VarianceThresholdSelector(threshold=0.1), name="step1")
        step2 = BasicPipelineStep(ANOVASelector(k=2), name="step2")

        pipeline = BasicPipeline([step1, step2], name="test_pipeline")

        assert pipeline.name == "test_pipeline"
        assert len(pipeline.steps) == 2
        assert pipeline.fail_fast == True
        assert len(pipeline.execution_history) == 0

    def test_run_success(self):
        """Test successful pipeline execution."""
        X = pd.DataFrame(
            {
                "high_var": [1, 2, 3, 4, 5],
                "low_var": [1, 1, 1, 1, 1],  # Will be removed by variance selector
                "medium_var1": [1, 1, 2, 2, 3],
                "medium_var2": [2, 3, 1, 4, 2],
            }
        )
        y = pd.Series([0, 1, 0, 1, 0])

        # Create pipeline steps
        step1 = BasicPipelineStep(VarianceThresholdSelector(threshold=0.1), name="variance_step")
        step2 = BasicPipelineStep(ANOVASelector(k=2), name="anova_step")

        pipeline = BasicPipeline([step1, step2], name="test_pipeline")

        result = pipeline.run(X, y)

        assert isinstance(result, PipelineResult)
        assert result.success == True
        assert result.error is None
        assert result.final_data.shape[1] == 2  # Should have 2 features after both steps
        assert len(result.step_results) == 2
        assert result.metadata["pipeline_name"] == "test_pipeline"
        assert result.metadata["n_steps"] == 2
        assert len(pipeline.execution_history) == 1

        # Check step results
        assert result.step_results[0].status == StepStatus.COMPLETED
        assert result.step_results[1].status == StepStatus.COMPLETED

        # Check execution history
        history = pipeline.execution_history[0]
        assert history["success"] == True
        assert len(history["step_results"]) == 2

    def test_run_with_disabled_step(self):
        """Test pipeline execution with disabled step."""
        X = pd.DataFrame(
            {"high_var": [1, 2, 3, 4, 5], "low_var": [1, 1, 1, 1, 1], "medium_var": [1, 1, 2, 2, 3]}
        )
        y = pd.Series([0, 1, 0, 1, 0])

        # Create pipeline with disabled step
        step1 = BasicPipelineStep(VarianceThresholdSelector(threshold=0.1), name="variance_step")
        step2 = BasicPipelineStep(ANOVASelector(k=2), name="anova_step", enabled=False)

        pipeline = BasicPipeline([step1, step2], name="test_pipeline")

        result = pipeline.run(X, y)

        assert isinstance(result, PipelineResult)
        assert result.success == True
        assert result.final_data.shape[1] == 2  # Only variance step should execute
        assert len(result.step_results) == 2
        assert result.step_results[0].status == StepStatus.COMPLETED
        assert result.step_results[1].status == StepStatus.SKIPPED

    def test_add_remove_step(self):
        """Test adding and removing steps."""
        step1 = BasicPipelineStep(VarianceThresholdSelector(threshold=0.1), name="step1")
        pipeline = BasicPipeline([step1], name="test_pipeline")

        assert len(pipeline.steps) == 1

        # Add step
        step2 = BasicPipelineStep(ANOVASelector(k=2), name="step2")
        pipeline.add_step(step2)
        assert len(pipeline.steps) == 2

        # Remove step
        success = pipeline.remove_step("step1")
        assert success == True
        assert len(pipeline.steps) == 1
        assert pipeline.steps[0].name == "step2"

        # Try to remove non-existent step
        success = pipeline.remove_step("non_existent")
        assert success == False

    def test_get_step(self):
        """Test getting step by name."""
        step1 = BasicPipelineStep(VarianceThresholdSelector(threshold=0.1), name="step1")
        step2 = BasicPipelineStep(ANOVASelector(k=2), name="step2")
        pipeline = BasicPipeline([step1, step2], name="test_pipeline")

        retrieved_step = pipeline.get_step("step1")
        assert retrieved_step == step1

        non_existent = pipeline.get_step("non_existent")
        assert non_existent is None

    def test_enable_disable_step(self):
        """Test enabling and disabling steps."""
        step1 = BasicPipelineStep(VarianceThresholdSelector(threshold=0.1), name="step1")
        pipeline = BasicPipeline([step1], name="test_pipeline")

        # Disable step
        success = pipeline.disable_step("step1")
        assert success == True
        assert step1.enabled == False

        # Enable step
        success = pipeline.enable_step("step1")
        assert success == True
        assert step1.enabled == True

        # Try with non-existent step
        success = pipeline.enable_step("non_existent")
        assert success == False

    def test_validate_pipeline(self):
        """Test pipeline validation."""
        step1 = BasicPipelineStep(VarianceThresholdSelector(threshold=0.1), name="step1")
        step2 = BasicPipelineStep(ANOVASelector(k=2), name="step2")
        pipeline = BasicPipeline([step1, step2], name="test_pipeline")

        assert pipeline.validate_pipeline() == True

        # Empty pipeline
        empty_pipeline = BasicPipeline([], name="empty_pipeline")
        assert empty_pipeline.validate_pipeline() == False

        # Duplicate names
        step3 = BasicPipelineStep(
            VarianceThresholdSelector(threshold=0.1), name="step1"
        )  # Same name as step1
        duplicate_pipeline = BasicPipeline([step1, step3], name="duplicate_pipeline")
        assert duplicate_pipeline.validate_pipeline() == False

    def test_get_execution_plan(self):
        """Test getting execution plan."""
        step1 = BasicPipelineStep(VarianceThresholdSelector(threshold=0.1), name="step1")
        step2 = BasicPipelineStep(ANOVASelector(k=2), name="step2")
        pipeline = BasicPipeline([step1, step2], name="test_pipeline")

        plan = pipeline.get_execution_plan()

        assert len(plan) == 2
        assert plan[0]["step_name"] == "step1"
        assert plan[0]["step_type"] == "VarianceThresholdSelector"
        assert plan[0]["enabled"] == True
        assert plan[0]["execution_mode"] == "sequential"
        assert plan[1]["step_name"] == "step2"
        assert plan[1]["step_type"] == "ANOVASelector"

    def test_get_pipeline_metadata(self):
        """Test getting pipeline metadata."""
        step1 = BasicPipelineStep(VarianceThresholdSelector(threshold=0.1), name="step1")
        step2 = BasicPipelineStep(ANOVASelector(k=2), name="step2")
        pipeline = BasicPipeline([step1, step2], name="test_pipeline")

        metadata = pipeline.get_pipeline_metadata()

        assert metadata["pipeline_name"] == "test_pipeline"
        assert metadata["n_steps"] == 2
        assert metadata["fail_fast"] == True
        assert metadata["execution_mode"] == "sequential"
        assert len(metadata["steps"]) == 2
        assert metadata["steps"][0]["name"] == "step1"
        assert metadata["steps"][1]["name"] == "step2"

    def test_validate_method(self):
        """Test validate method (different from validate_pipeline)."""
        step1 = BasicPipelineStep(VarianceThresholdSelector(threshold=0.1), name="step1")
        step2 = BasicPipelineStep(ANOVASelector(k=2), name="step2")
        pipeline = BasicPipeline([step1, step2], name="test_pipeline")

        issues = pipeline.validate()
        assert len(issues) == 0

        # Empty pipeline
        empty_pipeline = BasicPipeline([], name="empty_pipeline")
        issues = empty_pipeline.validate()
        assert len(issues) == 1
        assert "Pipeline has no steps" in issues[0]

        # Duplicate names
        step3 = BasicPipelineStep(
            VarianceThresholdSelector(threshold=0.1), name="step1"
        )  # Same name as step1
        duplicate_pipeline = BasicPipeline([step1, step3], name="duplicate_pipeline")
        issues = duplicate_pipeline.validate()
        assert len(issues) == 1
        assert "duplicate step names" in issues[0]

    def test_len_and_repr(self):
        """Test __len__ and __repr__ methods."""
        step1 = BasicPipelineStep(VarianceThresholdSelector(threshold=0.1), name="step1")
        step2 = BasicPipelineStep(ANOVASelector(k=2), name="step2")
        pipeline = BasicPipeline([step1, step2], name="test_pipeline")

        assert len(pipeline) == 2
        assert repr(pipeline) == "BasicPipeline(name='test_pipeline', steps=2)"
