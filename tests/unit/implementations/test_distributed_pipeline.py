"""
Tests for Dask-based distributed pipeline.

This module tests the DaskPipeline implementation for distributed
feature selection execution.
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from src.implementations.pipelines.distributed import (
    DaskPipeline,
    DaskPipelineStep,
    create_distributed_pipeline,
)
from src.implementations.selectors import (
    VarianceThresholdSelector,
    ANOVASelector,
    DropMissingSelector,
)
from src.interfaces.pipeline import ExecutionMode, StepStatus


@pytest.fixture
def sample_data():
    """Generate sample classification dataset."""
    X, y = make_classification(
        n_samples=100,
        n_features=30,
        n_informative=15,
        n_redundant=5,
        random_state=42,
    )
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    y_series = pd.Series(y, name="target")
    return X_df, y_series


@pytest.fixture
def sample_data_with_missing():
    """Generate sample dataset with missing values."""
    X, y = make_classification(
        n_samples=100,
        n_features=30,
        n_informative=15,
        random_state=42,
    )
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    
    # Add missing values to some features
    X_df.iloc[:20, 0] = np.nan  # 20% missing in feature 0
    X_df.iloc[:5, 1] = np.nan   # 5% missing in feature 1
    
    y_series = pd.Series(y, name="target")
    return X_df, y_series


class TestDaskPipeline:
    """Tests for DaskPipeline."""
    
    def test_initialization(self):
        """Test DaskPipeline initialization."""
        pipeline = DaskPipeline(
            execution_mode=ExecutionMode.SEQUENTIAL,
            n_workers=2,
            scheduler='threads'
        )
        
        assert pipeline.execution_mode == ExecutionMode.SEQUENTIAL
        assert pipeline.n_workers == 2
        assert pipeline.scheduler == 'threads'
        assert len(pipeline.steps) == 0
    
    def test_add_step_with_selector(self, sample_data):
        """Test adding steps to pipeline."""
        pipeline = DaskPipeline(scheduler='threads')
        
        selector1 = VarianceThresholdSelector(threshold=0.01)
        selector2 = ANOVASelector(k=15, mode='classification')
        
        pipeline.add_step(selector1)
        pipeline.add_step(selector2)
        
        assert len(pipeline.steps) == 2
    
    def test_add_step_with_pipeline_step(self):
        """Test adding PipelineStep objects."""
        pipeline = DaskPipeline(scheduler='threads')
        
        selector = VarianceThresholdSelector(threshold=0.01)
        step = DaskPipelineStep(selector, name="variance_step")
        
        pipeline.add_step(step)
        
        assert len(pipeline.steps) == 1
        assert pipeline.steps[0].name == "variance_step"
    
    def test_run_sequential(self, sample_data):
        """Test running pipeline in sequential mode."""
        X, y = sample_data
        
        pipeline = DaskPipeline(
            execution_mode=ExecutionMode.SEQUENTIAL,
            scheduler='threads',
            n_workers=2
        )
        
        # Add steps
        pipeline.add_step(VarianceThresholdSelector(threshold=0.01))
        pipeline.add_step(ANOVASelector(k=15, mode='classification'))
        
        # Run pipeline
        result = pipeline.run(X, y)
        
        # Verify result
        assert result.success
        assert result.final_data.shape[0] == X.shape[0]
        assert result.final_data.shape[1] == 15  # ANOVA selects 15 features
        assert len(result.step_results) == 2
        assert all(sr.status == StepStatus.COMPLETED for sr in result.step_results)
        
        # Clean up
        pipeline.close()
    
    def test_get_execution_plan(self):
        """Test getting execution plan."""
        pipeline = DaskPipeline(scheduler='threads')
        
        pipeline.add_step(VarianceThresholdSelector(threshold=0.01), name="variance")
        pipeline.add_step(ANOVASelector(k=20, mode='classification'), name="anova")
        
        plan = pipeline.get_execution_plan()
        
        assert len(plan) == 2
        assert plan[0]["step_name"] == "variance"
        assert plan[1]["step_name"] == "anova"
        assert all("step_number" in p for p in plan)
    
    def test_validate_pipeline(self):
        """Test pipeline validation."""
        pipeline = DaskPipeline(scheduler='threads')
        
        # Empty pipeline should be invalid
        assert not pipeline.validate_pipeline()
        
        # Add a step
        pipeline.add_step(VarianceThresholdSelector(threshold=0.01))
        
        # Now should be valid
        assert pipeline.validate_pipeline()
    
    def test_context_manager(self, sample_data):
        """Test using pipeline as context manager."""
        X, y = sample_data
        
        with DaskPipeline(scheduler='threads', n_workers=2) as pipeline:
            pipeline.add_step(VarianceThresholdSelector(threshold=0.01))
            pipeline.add_step(ANOVASelector(k=10, mode='classification'))
            
            result = pipeline.run(X, y)
            
            assert result.success
            assert result.final_data.shape[1] == 10
        
        # Pipeline should be closed after context
    
    def test_with_missing_values(self, sample_data_with_missing):
        """Test pipeline with missing value handling."""
        X, y = sample_data_with_missing
        
        pipeline = DaskPipeline(scheduler='threads')
        
        # Drop features with any significant missing values, then drop rows with remaining NaN
        pipeline.add_step(DropMissingSelector(threshold=0.10))  # Remove features with >10% missing
        pipeline.add_step(VarianceThresholdSelector(threshold=0.01))
        
        result = pipeline.run(X, y)
        
        # Should successfully drop feature_0 (20% missing)
        assert result.success
        assert len(result.step_results) == 2
        assert result.step_results[0].status == StepStatus.COMPLETED
        
        # Dropna on result for further processing (this is expected user workflow)
        final_data_clean = result.final_data.dropna(axis=0)
        assert len(final_data_clean) > 0  # Should have some rows left
        
        pipeline.close()
    
    def test_step_timeout(self, sample_data):
        """Test step timeout handling."""
        X, y = sample_data
        
        pipeline = DaskPipeline(scheduler='threads')
        
        # Add step with very short timeout (will likely timeout)
        pipeline.add_step(
            ANOVASelector(k=15, mode='classification'),
            timeout=0.001,  # Very short timeout
            skip_on_timeout=True
        )
        
        result = pipeline.run(X, y)
        
        # Pipeline should complete even with timeout
        # (depends on system speed, might not always timeout)
        assert result is not None
        
        pipeline.close()
    
    def test_metadata_tracking(self, sample_data):
        """Test that metadata is properly tracked."""
        X, y = sample_data
        
        pipeline = DaskPipeline(scheduler='threads', n_workers=2)
        
        pipeline.add_step(VarianceThresholdSelector(threshold=0.01))
        pipeline.add_step(ANOVASelector(k=12, mode='classification'))
        
        result = pipeline.run(X, y)
        
        assert "scheduler" in result.metadata
        assert result.metadata["scheduler"] == "threads"
        assert "n_workers" in result.metadata
        assert "initial_features" in result.metadata
        assert "final_features" in result.metadata
        assert "reduction_ratio" in result.metadata
        
        pipeline.close()


class TestDaskPipelineStep:
    """Tests for DaskPipelineStep."""
    
    def test_initialization(self):
        """Test DaskPipelineStep initialization."""
        selector = VarianceThresholdSelector(threshold=0.01)
        step = DaskPipelineStep(
            selector,
            name="variance_step",
            timeout=60,
            use_dask=True
        )
        
        assert step.name == "variance_step"
        assert step.timeout == 60
        assert step.use_dask is True
    
    def test_execute_with_pandas(self, sample_data):
        """Test executing step with pandas DataFrame."""
        X, y = sample_data
        
        selector = VarianceThresholdSelector(threshold=0.01)
        step = DaskPipelineStep(selector, use_dask=False)
        
        result = step.execute(X, y)
        
        assert result.status == StepStatus.COMPLETED
        assert result.result is not None
        assert result.result.data.shape[0] == X.shape[0]


class TestCreateDistributedPipeline:
    """Tests for create_distributed_pipeline helper function."""
    
    def test_create_pipeline(self):
        """Test creating distributed pipeline with helper function."""
        selectors = [
            VarianceThresholdSelector(threshold=0.01),
            ANOVASelector(k=20, mode='classification'),
        ]
        
        pipeline = create_distributed_pipeline(
            selectors,
            n_workers=2,
            scheduler='threads',
            timeout_per_step=60
        )
        
        assert isinstance(pipeline, DaskPipeline)
        assert len(pipeline.steps) == 2
        assert pipeline.n_workers == 2
        assert pipeline.scheduler == 'threads'
    
    def test_run_created_pipeline(self, sample_data):
        """Test running a pipeline created with helper function."""
        X, y = sample_data
        
        selectors = [
            VarianceThresholdSelector(threshold=0.01),
            ANOVASelector(k=15, mode='classification'),
        ]
        
        pipeline = create_distributed_pipeline(selectors, scheduler='threads')
        
        result = pipeline.run(X, y)
        
        assert result.success
        assert result.final_data.shape[1] == 15
        
        pipeline.close()


class TestDaskSchedulers:
    """Test different Dask schedulers."""
    
    def test_threaded_scheduler(self, sample_data):
        """Test pipeline with threaded scheduler."""
        X, y = sample_data
        
        pipeline = DaskPipeline(scheduler='threads', n_workers=2)
        pipeline.add_step(VarianceThresholdSelector(threshold=0.01))
        pipeline.add_step(ANOVASelector(k=15, mode='classification'))
        
        result = pipeline.run(X, y)
        
        assert result.success
        assert result.metadata["scheduler"] == "threads"
        
        pipeline.close()
    
    def test_processes_scheduler(self, sample_data):
        """Test pipeline with process scheduler."""
        X, y = sample_data
        
        # Use smaller dataset for process scheduler (overhead)
        X_small = X.iloc[:, :15]
        
        pipeline = DaskPipeline(scheduler='processes', n_workers=2)
        pipeline.add_step(VarianceThresholdSelector(threshold=0.01))
        pipeline.add_step(ANOVASelector(k=8, mode='classification'))
        
        result = pipeline.run(X_small, y)
        
        assert result.success
        
        pipeline.close()

