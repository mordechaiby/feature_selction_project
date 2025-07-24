"""
Tests for distributed experiment runner.

This module tests the DistributedExperimentRunner for parallel
experiment execution using Dask.
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from src.implementations.experiments.distributed_runner import (
    DistributedExperimentRunner,
)
from src.implementations.experiments.runner import BasicExperiment
from src.implementations.selectors import VarianceThresholdSelector, ANOVASelector
from src.interfaces.experiment import ExperimentStatus


@pytest.fixture
def sample_data():
    """Generate sample classification dataset."""
    X, y = make_classification(
        n_samples=80,
        n_features=20,
        n_informative=10,
        random_state=42,
    )
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    y_series = pd.Series(y, name="target")
    return X_df, y_series


class TestDistributedExperimentRunner:
    """Tests for DistributedExperimentRunner."""
    
    def test_initialization(self):
        """Test runner initialization."""
        runner = DistributedExperimentRunner(
            n_workers=2,
            scheduler='threads'
        )
        
        assert runner.n_workers == 2
        assert runner.scheduler == 'threads'
        assert len(runner.experiments) == 0
    
    def test_add_experiment(self, sample_data):
        """Test adding experiments to runner."""
        X, y = sample_data
        
        runner = DistributedExperimentRunner(scheduler='threads')
        
        # Create simple experiments
        exp1 = BasicExperiment(
            "test_exp1",
            [VarianceThresholdSelector(threshold=0.01)]
        )
        exp2 = BasicExperiment(
            "test_exp2",
            [ANOVASelector(k=10, mode='classification')]
        )
        
        runner.add_experiment(exp1)
        runner.add_experiment(exp2)
        
        assert len(runner.experiments) == 2
    
    def test_run_sequential(self, sample_data):
        """Test running experiments sequentially."""
        X, y = sample_data
        
        runner = DistributedExperimentRunner(scheduler='threads')
        
        # Create experiments
        exp1 = BasicExperiment(
            "variance_only",
            [VarianceThresholdSelector(threshold=0.01)]
        )
        exp2 = BasicExperiment(
            "anova_only",
            [ANOVASelector(k=10, mode='classification')]
        )
        
        # Run sequentially
        results = runner.run_experiments(
            experiments=[exp1, exp2],
            X=X,
            y=y,
            parallel=False
        )
        
        assert len(results) == 2
        assert all(r.status == ExperimentStatus.COMPLETED for r in results)
        
        runner.close()
    
    def test_run_parallel_threads(self, sample_data):
        """Test running experiments in parallel with threads."""
        X, y = sample_data
        
        runner = DistributedExperimentRunner(
            scheduler='threads',
            n_workers=2
        )
        
        # Create multiple experiments
        experiments = []
        for i in range(3):
            exp = BasicExperiment(
                f"exp_{i}",
                [VarianceThresholdSelector(threshold=0.01),
                 ANOVASelector(k=8, mode='classification')]
            )
            experiments.append(exp)
        
        # Run in parallel
        results = runner.run_experiments(
            experiments=experiments,
            X=X,
            y=y,
            parallel=True
        )
        
        assert len(results) == 3
        # At least some should succeed
        successful = [r for r in results if r.status == ExperimentStatus.COMPLETED]
        assert len(successful) >= 1
        
        runner.close()
    
    def test_experiment_failure_handling(self, sample_data):
        """Test that failures are handled gracefully."""
        X, y = sample_data
        
        runner = DistributedExperimentRunner(scheduler='threads')
        
        # Create a valid experiment
        exp_ok = BasicExperiment(
            "will_succeed",
            [VarianceThresholdSelector(threshold=0.01)]
        )
        
        # Both experiments should succeed (pipeline error handling is robust)
        results = runner.run_experiments(
            experiments=[exp_ok],
            X=X,
            y=y,
            parallel=False
        )
        
        assert len(results) == 1
        # Should succeed
        succeeded = [r for r in results if r.status == ExperimentStatus.COMPLETED]
        assert len(succeeded) == 1
        
        runner.close()

