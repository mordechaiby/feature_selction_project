"""
Tests for Dask utilities.

This module tests the Dask utility functions for distributed processing.
"""

import pytest
import numpy as np
import pandas as pd
import dask.dataframe as dd

from src.utils.dask_utils import (
    ensure_pandas,
    ensure_dask,
    compute_variance_dask,
    compute_missing_ratio_dask,
    compute_correlation_dask,
    chunked_correlation_matrix,
)


@pytest.fixture
def sample_dataframe():
    """Generate sample DataFrame for testing."""
    np.random.seed(42)
    data = np.random.randn(100, 10)
    return pd.DataFrame(data, columns=[f"col_{i}" for i in range(10)])


@pytest.fixture
def sample_dataframe_with_missing():
    """Generate DataFrame with missing values."""
    np.random.seed(42)
    data = np.random.randn(100, 10)
    df = pd.DataFrame(data, columns=[f"col_{i}" for i in range(10)])
    
    # Add missing values
    df.iloc[:20, 0] = np.nan  # 20% missing in col_0
    df.iloc[:5, 1] = np.nan   # 5% missing in col_1
    
    return df


class TestDataFrameConversion:
    """Tests for DataFrame conversion utilities."""
    
    def test_ensure_pandas_with_pandas(self, sample_dataframe):
        """Test ensure_pandas with pandas DataFrame."""
        result = ensure_pandas(sample_dataframe)
        
        assert isinstance(result, pd.DataFrame)
        assert result.equals(sample_dataframe)
    
    def test_ensure_pandas_with_dask(self, sample_dataframe):
        """Test ensure_pandas with Dask DataFrame."""
        dask_df = dd.from_pandas(sample_dataframe, npartitions=2)
        result = ensure_pandas(dask_df)
        
        assert isinstance(result, pd.DataFrame)
        pd.testing.assert_frame_equal(result, sample_dataframe)
    
    def test_ensure_dask_with_pandas(self, sample_dataframe):
        """Test ensure_dask with pandas DataFrame."""
        result = ensure_dask(sample_dataframe)
        
        assert isinstance(result, dd.DataFrame)
        pd.testing.assert_frame_equal(result.compute(), sample_dataframe)
    
    def test_ensure_dask_with_dask(self, sample_dataframe):
        """Test ensure_dask with Dask DataFrame."""
        dask_df = dd.from_pandas(sample_dataframe, npartitions=2)
        result = ensure_dask(dask_df)
        
        assert isinstance(result, dd.DataFrame)
        assert result is dask_df  # Should return same object
    
    def test_ensure_dask_custom_partitions(self, sample_dataframe):
        """Test ensure_dask with custom partition count."""
        result = ensure_dask(sample_dataframe, npartitions=4)
        
        assert isinstance(result, dd.DataFrame)
        assert result.npartitions == 4


class TestVarianceComputation:
    """Tests for Dask variance computation."""
    
    def test_compute_variance_pandas(self, sample_dataframe):
        """Test variance computation with pandas DataFrame."""
        result = compute_variance_dask(sample_dataframe)
        
        expected = sample_dataframe.var()
        
        assert isinstance(result, pd.Series)
        pd.testing.assert_series_equal(result, expected)
    
    def test_compute_variance_dask(self, sample_dataframe):
        """Test variance computation with Dask DataFrame."""
        dask_df = dd.from_pandas(sample_dataframe, npartitions=2)
        result = compute_variance_dask(dask_df)
        
        expected = sample_dataframe.var()
        
        assert isinstance(result, pd.Series)
        pd.testing.assert_series_equal(result, expected)
    
    def test_compute_variance_with_sampling(self, sample_dataframe):
        """Test variance computation with sampling."""
        result = compute_variance_dask(sample_dataframe, sample_size=50)
        
        assert isinstance(result, pd.Series)
        assert len(result) == len(sample_dataframe.columns)


class TestMissingRatioComputation:
    """Tests for Dask missing ratio computation."""
    
    def test_compute_missing_ratio(self, sample_dataframe_with_missing):
        """Test missing ratio computation."""
        result = compute_missing_ratio_dask(sample_dataframe_with_missing)
        
        assert isinstance(result, pd.Series)
        assert len(result) == 10
        
        # Check specific ratios
        assert result['col_0'] == 0.20  # 20% missing
        assert result['col_1'] == 0.05  # 5% missing
        assert result['col_2'] == 0.00  # No missing
    
    def test_compute_missing_ratio_dask(self, sample_dataframe_with_missing):
        """Test with Dask DataFrame."""
        dask_df = dd.from_pandas(sample_dataframe_with_missing, npartitions=2)
        result = compute_missing_ratio_dask(dask_df)
        
        assert isinstance(result, pd.Series)
        assert result['col_0'] == 0.20


class TestCorrelationComputation:
    """Tests for Dask correlation computation."""
    
    def test_compute_correlation_pearson(self, sample_dataframe):
        """Test Pearson correlation with Dask."""
        result = compute_correlation_dask(sample_dataframe, method='pearson')
        
        expected = sample_dataframe.corr(method='pearson')
        
        assert isinstance(result, pd.DataFrame)
        assert result.shape == expected.shape
        # Allow small numerical differences
        np.testing.assert_array_almost_equal(result.values, expected.values, decimal=5)
    
    def test_compute_correlation_spearman(self, sample_dataframe):
        """Test Spearman correlation (falls back to pandas)."""
        result = compute_correlation_dask(sample_dataframe, method='spearman')
        
        expected = sample_dataframe.corr(method='spearman')
        
        assert isinstance(result, pd.DataFrame)
        assert result.shape == expected.shape
    
    def test_chunked_correlation(self, sample_dataframe):
        """Test chunked correlation matrix computation."""
        result = chunked_correlation_matrix(sample_dataframe, chunk_size=5)
        
        expected = sample_dataframe.corr(method='pearson')
        
        assert isinstance(result, pd.DataFrame)
        assert result.shape == expected.shape


class TestDaskIntegration:
    """Integration tests for Dask utilities."""
    
    def test_end_to_end_workflow(self, sample_dataframe):
        """Test complete workflow with Dask."""
        # Convert to Dask
        dask_df = ensure_dask(sample_dataframe, npartitions=2)
        
        # Compute various statistics
        variances = compute_variance_dask(dask_df)
        missing_ratios = compute_missing_ratio_dask(dask_df)
        
        # Convert back to pandas
        result = ensure_pandas(dask_df)
        
        assert isinstance(result, pd.DataFrame)
        assert isinstance(variances, pd.Series)
        assert isinstance(missing_ratios, pd.Series)
    
    def test_large_dataset_simulation(self):
        """Test with larger dataset to verify Dask benefits."""
        # Create larger dataset
        np.random.seed(42)
        large_df = pd.DataFrame(
            np.random.randn(1000, 100),
            columns=[f"feature_{i}" for i in range(100)]
        )
        
        # Compute variance with Dask
        result = compute_variance_dask(large_df)
        
        assert len(result) == 100
        assert all(var >= 0 for var in result)

