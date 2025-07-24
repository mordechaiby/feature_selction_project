"""
Tests for Dask-enhanced feature selectors.

This module tests the Dask-compatible selectors that use distributed
processing for improved performance on large datasets.
"""

import pytest
import numpy as np
import pandas as pd
import dask.dataframe as dd
from sklearn.datasets import make_classification

from src.implementations.selectors.dask_selectors import (
    DaskVarianceThresholdSelector,
    DaskDropMissingSelector,
    DaskDropHighCorrelationSelector,
)


@pytest.fixture
def sample_data():
    """Generate sample dataset."""
    X, y = make_classification(
        n_samples=100,
        n_features=20,
        n_informative=10,
        random_state=42,
    )
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    y_series = pd.Series(y, name="target")
    return X_df, y_series


@pytest.fixture
def sample_data_with_missing():
    """Generate dataset with missing values."""
    X, y = make_classification(
        n_samples=100,
        n_features=20,
        random_state=42,
    )
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    
    # Add missing values
    X_df.iloc[:20, 0] = np.nan  # 20% missing
    X_df.iloc[:5, 1] = np.nan   # 5% missing
    
    y_series = pd.Series(y, name="target")
    return X_df, y_series


class TestDaskVarianceThresholdSelector:
    """Tests for DaskVarianceThresholdSelector."""
    
    def test_initialization(self):
        """Test initialization."""
        selector = DaskVarianceThresholdSelector(threshold=0.01, use_dask=True)
        
        assert selector.threshold == 0.01
        assert selector.use_dask is True
        assert not selector.is_fitted
    
    def test_fit_transform_pandas(self, sample_data):
        """Test with pandas DataFrame."""
        X, y = sample_data
        
        selector = DaskVarianceThresholdSelector(threshold=0.01, use_dask=True)
        result = selector.fit_transform(X, y)
        
        assert selector.is_fitted
        assert result.data.shape[0] == X.shape[0]
        assert result.data.shape[1] <= X.shape[1]
    
    def test_fit_transform_dask(self, sample_data):
        """Test with Dask DataFrame."""
        X, y = sample_data
        
        # Convert to Dask
        X_dask = dd.from_pandas(X, npartitions=2)
        
        selector = DaskVarianceThresholdSelector(threshold=0.01, use_dask=True)
        result = selector.fit_transform(X_dask, y)
        
        assert selector.is_fitted
        assert isinstance(result.data, pd.DataFrame)
        assert result.data.shape[0] == X.shape[0]
    
    def test_without_dask(self, sample_data):
        """Test fallback to pandas when use_dask=False."""
        X, y = sample_data
        
        selector = DaskVarianceThresholdSelector(threshold=0.01, use_dask=False)
        result = selector.fit_transform(X, y)
        
        assert selector.is_fitted
        assert result.data.shape[0] == X.shape[0]
    
    def test_get_support(self, sample_data):
        """Test get_support method."""
        X, y = sample_data
        
        selector = DaskVarianceThresholdSelector(threshold=0.01, use_dask=True)
        selector.fit(X, y)
        
        support_mask = selector.get_support(indices=False)
        support_indices = selector.get_support(indices=True)
        
        assert isinstance(support_mask, np.ndarray)
        assert isinstance(support_indices, list)
        assert support_mask.sum() == len(support_indices)


class TestDaskDropMissingSelector:
    """Tests for DaskDropMissingSelector."""
    
    def test_initialization(self):
        """Test initialization."""
        selector = DaskDropMissingSelector(threshold=0.1, use_dask=True)
        
        assert selector.threshold == 0.1
        assert selector.use_dask is True
        assert not selector.is_fitted
    
    def test_fit_transform_pandas(self, sample_data_with_missing):
        """Test with pandas DataFrame."""
        X, y = sample_data_with_missing
        
        selector = DaskDropMissingSelector(threshold=0.15, use_dask=True)
        result = selector.fit_transform(X, y)
        
        assert selector.is_fitted
        # Should keep feature_1 (5% missing) but drop feature_0 (20% missing)
        assert 'feature_0' not in result.data.columns
        assert result.data.shape[1] == 19  # 20 - 1 dropped
    
    def test_fit_transform_dask(self, sample_data_with_missing):
        """Test with Dask DataFrame."""
        X, y = sample_data_with_missing
        
        # Convert to Dask
        X_dask = dd.from_pandas(X, npartitions=2)
        
        selector = DaskDropMissingSelector(threshold=0.15, use_dask=True)
        result = selector.fit_transform(X_dask, y)
        
        assert selector.is_fitted
        assert result.data.shape[1] == 19
    
    def test_missing_ratios_computed(self, sample_data_with_missing):
        """Test that missing ratios are computed correctly."""
        X, y = sample_data_with_missing
        
        selector = DaskDropMissingSelector(threshold=0.15, use_dask=True)
        selector.fit(X, y)
        
        assert selector.missing_ratios_ is not None
        assert selector.missing_ratios_['feature_0'] == 0.20
        assert selector.missing_ratios_['feature_1'] == 0.05


class TestDaskDropHighCorrelationSelector:
    """Tests for DaskDropHighCorrelationSelector."""
    
    def test_initialization(self):
        """Test initialization."""
        selector = DaskDropHighCorrelationSelector(threshold=0.95, use_dask=True)
        
        assert selector.threshold == 0.95
        assert selector.use_dask is True
        assert not selector.is_fitted
    
    def test_fit_transform_pandas(self, sample_data):
        """Test with pandas DataFrame."""
        X, y = sample_data
        
        selector = DaskDropHighCorrelationSelector(threshold=0.95, use_dask=True)
        result = selector.fit_transform(X, y)
        
        assert selector.is_fitted
        assert result.data.shape[0] == X.shape[0]
        assert result.data.shape[1] <= X.shape[1]
    
    def test_fit_transform_dask(self, sample_data):
        """Test with Dask DataFrame."""
        X, y = sample_data
        
        # Convert to Dask
        X_dask = dd.from_pandas(X, npartitions=2)
        
        selector = DaskDropHighCorrelationSelector(threshold=0.95, use_dask=True)
        result = selector.fit_transform(X_dask, y)
        
        assert selector.is_fitted
        assert isinstance(result.data, pd.DataFrame)
    
    def test_correlation_matrix_computed(self, sample_data):
        """Test that correlation matrix is computed."""
        X, y = sample_data
        
        selector = DaskDropHighCorrelationSelector(threshold=0.95, use_dask=True)
        selector.fit(X, y)
        
        assert selector.correlation_matrix_ is not None
        assert selector.correlation_matrix_.shape == (X.shape[1], X.shape[1])


class TestDaskSelectorComparison:
    """Compare Dask selectors with pandas selectors."""
    
    def test_variance_selector_consistency(self, sample_data):
        """Test that Dask selector gives same results as pandas."""
        X, y = sample_data
        
        # Dask version
        dask_selector = DaskVarianceThresholdSelector(threshold=0.5, use_dask=True)
        dask_result = dask_selector.fit_transform(X, y)
        
        # Pandas version (use_dask=False)
        pandas_selector = DaskVarianceThresholdSelector(threshold=0.5, use_dask=False)
        pandas_result = pandas_selector.fit_transform(X, y)
        
        # Results should be identical
        assert dask_result.data.shape == pandas_result.data.shape
        assert set(dask_result.data.columns) == set(pandas_result.data.columns)
    
    def test_missing_selector_consistency(self, sample_data_with_missing):
        """Test that Dask and pandas versions give same results."""
        X, y = sample_data_with_missing
        
        # Dask version
        dask_selector = DaskDropMissingSelector(threshold=0.15, use_dask=True)
        dask_result = dask_selector.fit_transform(X, y)
        
        # Pandas version
        pandas_selector = DaskDropMissingSelector(threshold=0.15, use_dask=False)
        pandas_result = pandas_selector.fit_transform(X, y)
        
        # Results should be identical
        assert dask_result.data.shape == pandas_result.data.shape
        assert list(dask_result.data.columns) == list(pandas_result.data.columns)

