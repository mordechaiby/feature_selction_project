"""
Pytest configuration and fixtures for the feature selection project.

This module provides common fixtures and configuration for all tests.
"""

import os
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest


# Test data fixtures
@pytest.fixture
def sample_continuous_data() -> pd.DataFrame:
    """Generate sample continuous data for testing."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "feature_1": np.random.normal(0, 1, 100),
            "feature_2": np.random.normal(2, 0.5, 100),
            "feature_3": np.random.exponential(1, 100),
            "feature_4": np.random.uniform(-1, 1, 100),
            "feature_5": np.random.gamma(2, 2, 100),
        }
    )


@pytest.fixture
def sample_categorical_data() -> pd.DataFrame:
    """Generate sample categorical data for testing."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "category_1": np.random.choice(["A", "B", "C"], 100),
            "category_2": np.random.choice(["X", "Y"], 100),
            "category_3": np.random.choice(["low", "medium", "high"], 100),
            "binary_1": np.random.choice([0, 1], 100),
            "binary_2": np.random.choice([True, False], 100),
        }
    )


@pytest.fixture
def sample_mixed_data() -> pd.DataFrame:
    """Generate sample mixed data for testing."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "continuous_1": np.random.normal(0, 1, 100),
            "continuous_2": np.random.normal(2, 0.5, 100),
            "categorical_1": np.random.choice(["A", "B", "C"], 100),
            "categorical_2": np.random.choice(["X", "Y"], 100),
            "binary_1": np.random.choice([0, 1], 100),
            "ordinal_1": np.random.choice([1, 2, 3, 4, 5], 100),
        }
    )


@pytest.fixture
def sample_target_regression() -> pd.Series:
    """Generate sample regression target for testing."""
    np.random.seed(42)
    return pd.Series(np.random.normal(0, 1, 100), name="target")


@pytest.fixture
def sample_target_classification() -> pd.Series:
    """Generate sample classification target for testing."""
    np.random.seed(42)
    return pd.Series(np.random.choice([0, 1], 100), name="target")


@pytest.fixture
def sample_target_multiclass() -> pd.Series:
    """Generate sample multiclass target for testing."""
    np.random.seed(42)
    return pd.Series(np.random.choice([0, 1, 2], 100), name="target")


@pytest.fixture
def sample_temporal_data() -> pd.DataFrame:
    """Generate sample temporal data for testing."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    return pd.DataFrame(
        {
            "timestamp": dates,
            "feature_1": np.random.normal(0, 1, 100),
            "feature_2": np.random.normal(2, 0.5, 100),
            "feature_3": np.random.exponential(1, 100),
            "target": np.random.normal(0, 1, 100),
        }
    )


@pytest.fixture
def sample_high_dimensional_data() -> pd.DataFrame:
    """Generate sample high-dimensional data for testing."""
    np.random.seed(42)
    n_samples, n_features = 50, 1000
    return pd.DataFrame(
        np.random.normal(0, 1, (n_samples, n_features)),
        columns=[f"feature_{i}" for i in range(n_features)],
    )


@pytest.fixture
def sample_data_with_missing() -> pd.DataFrame:
    """Generate sample data with missing values for testing."""
    np.random.seed(42)
    data = pd.DataFrame(
        {
            "feature_1": np.random.normal(0, 1, 100),
            "feature_2": np.random.normal(2, 0.5, 100),
            "feature_3": np.random.exponential(1, 100),
            "feature_4": np.random.uniform(-1, 1, 100),
        }
    )

    # Introduce missing values
    data.loc[0:10, "feature_1"] = np.nan
    data.loc[20:25, "feature_2"] = np.nan
    data.loc[50:55, "feature_3"] = np.nan

    return data


@pytest.fixture
def sample_correlated_data() -> pd.DataFrame:
    """Generate sample data with correlated features for testing."""
    np.random.seed(42)
    base_feature = np.random.normal(0, 1, 100)

    return pd.DataFrame(
        {
            "feature_1": base_feature,
            "feature_2": base_feature + np.random.normal(0, 0.1, 100),  # Highly correlated
            "feature_3": base_feature * 0.8
            + np.random.normal(0, 0.3, 100),  # Moderately correlated
            "feature_4": np.random.normal(0, 1, 100),  # Independent
            "feature_5": np.random.normal(0, 1, 100),  # Independent
        }
    )


@pytest.fixture
def sample_low_variance_data() -> pd.DataFrame:
    """Generate sample data with low variance features for testing."""
    np.random.seed(42)
    return pd.DataFrame(
        {
            "high_variance": np.random.normal(0, 2, 100),
            "medium_variance": np.random.normal(0, 0.5, 100),
            "low_variance": np.random.normal(0, 0.01, 100),
            "constant": np.ones(100),
            "quasi_constant": np.concatenate([np.ones(95), np.zeros(5)]),
        }
    )


# Configuration fixtures
@pytest.fixture
def temp_dir() -> str:
    """Create a temporary directory for testing."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir


@pytest.fixture
def test_config() -> Dict[str, Any]:
    """Provide test configuration."""
    return {
        "random_state": 42,
        "test_size": 0.2,
        "cv_folds": 5,
        "timeout": 30,
        "max_features": 100,
        "cache_size": 1000,
    }


@pytest.fixture
def mock_experiment_config() -> Dict[str, Any]:
    """Provide mock experiment configuration."""
    return {
        "experiments": [
            {
                "name": "test_experiment_1",
                "description": "Test experiment 1",
                "pipeline": [
                    {
                        "class": "src.implementations.selectors.VarianceThresholdSelector",
                        "params": {"threshold": 0.01},
                    },
                    {
                        "class": "src.implementations.selectors.LassoSelector",
                        "params": {"alpha": 0.1},
                    },
                ],
                "model": {
                    "class": "src.implementations.models.LinearRegressionModel",
                    "params": {},
                },
                "validation": {"type": "cross_validation", "n_splits": 5},
            }
        ]
    }


# Mock objects
@pytest.fixture
def mock_transformer():
    """Create a mock transformer for testing."""
    from unittest.mock import Mock

    from src.interfaces.base import BaseTransformer, TransformationResult

    mock = Mock(spec=BaseTransformer)
    mock.name = "MockTransformer"
    mock.is_fitted = False

    def mock_fit(X, y=None):
        mock.is_fitted = True
        return mock

    def mock_transform(X):
        return TransformationResult(
            data=X,
            metadata={"mock": True},
            features_removed=[],
            features_added=[],
            transformation_time=0.1,
            memory_usage=100.0,
        )

    mock.fit = mock_fit
    mock.transform = mock_transform
    mock.fit_transform = lambda X, y=None: mock_transform(X)
    mock.get_feature_names_out = lambda input_features=None: input_features or []

    return mock


@pytest.fixture
def mock_model():
    """Create a mock model for testing."""
    from unittest.mock import Mock

    from src.interfaces.base import BaseModel

    mock = Mock(spec=BaseModel)
    mock.name = "MockModel"
    mock.is_fitted = False
    mock.model_type = "regression"

    def mock_fit(X, y):
        mock.is_fitted = True
        return mock

    def mock_predict(X):
        return np.random.normal(0, 1, len(X))

    def mock_evaluate(X, y):
        return {"r2": 0.8, "mse": 0.2}

    mock.fit = mock_fit
    mock.predict = mock_predict
    mock.evaluate = mock_evaluate

    return mock


# Test utilities
@pytest.fixture
def assert_dataframe_equal():
    """Utility function to assert DataFrame equality."""

    def _assert_equal(df1: pd.DataFrame, df2: pd.DataFrame, check_dtype: bool = True):
        pd.testing.assert_frame_equal(df1, df2, check_dtype=check_dtype)

    return _assert_equal


@pytest.fixture
def assert_series_equal():
    """Utility function to assert Series equality."""

    def _assert_equal(s1: pd.Series, s2: pd.Series, check_dtype: bool = True):
        pd.testing.assert_series_equal(s1, s2, check_dtype=check_dtype)

    return _assert_equal


# Performance testing fixtures
@pytest.fixture
def performance_threshold():
    """Performance thresholds for testing."""
    return {
        "transformation_time": 1.0,  # seconds
        "memory_usage": 100.0,  # MB
        "prediction_time": 0.1,  # seconds
    }


# Hypothesis strategies
@pytest.fixture
def hypothesis_settings():
    """Hypothesis settings for property-based testing."""
    from hypothesis import settings

    return settings(
        max_examples=100,
        deadline=timedelta(seconds=10),
        suppress_health_check=[],
    )


# Logging fixtures
@pytest.fixture
def capture_logs():
    """Capture logs during testing."""
    import logging
    from io import StringIO

    log_capture = StringIO()
    handler = logging.StreamHandler(log_capture)
    handler.setLevel(logging.DEBUG)

    logger = logging.getLogger("src")
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)

    yield log_capture

    logger.removeHandler(handler)


# Database fixtures (if needed)
@pytest.fixture
def mock_cache():
    """Create a mock cache for testing."""
    from unittest.mock import Mock

    from src.interfaces.cache import CacheManager

    mock = Mock(spec=CacheManager)
    mock.cache_data = {}

    def mock_get(key):
        return mock.cache_data.get(key)

    def mock_put(key, value, ttl=None):
        mock.cache_data[key] = value

    def mock_remove(key):
        return mock.cache_data.pop(key, None) is not None

    def mock_clear():
        mock.cache_data.clear()

    def mock_contains(key):
        return key in mock.cache_data

    def mock_keys():
        return list(mock.cache_data.keys())

    mock.get = mock_get
    mock.put = mock_put
    mock.remove = mock_remove
    mock.clear = mock_clear
    mock.contains = mock_contains
    mock.keys = mock_keys

    return mock


# Cleanup fixtures
@pytest.fixture(autouse=True)
def cleanup_after_test():
    """Cleanup after each test."""
    yield
    # Add any cleanup code here
    import gc

    gc.collect()


# Pytest hooks
def pytest_configure(config):
    """Configure pytest."""
    # Create logs directory if it doesn't exist
    log_dir = Path("tests/logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    # Set up any global configuration
    import warnings

    warnings.filterwarnings("ignore", category=DeprecationWarning)


def pytest_collection_modifyitems(config, items):
    """Modify collected test items."""
    for item in items:
        # Add markers based on test location
        if "unit" in str(item.fspath):
            item.add_marker(pytest.mark.unit)
        elif "integration" in str(item.fspath):
            item.add_marker(pytest.mark.integration)
        elif "performance" in str(item.fspath):
            item.add_marker(pytest.mark.performance)
        elif "property" in str(item.fspath):
            item.add_marker(pytest.mark.property)

        # Mark slow tests
        if hasattr(item, "get_closest_marker"):
            slow_marker = item.get_closest_marker("slow")
            if slow_marker:
                item.add_marker(pytest.mark.slow)


def pytest_runtest_setup(item):
    """Setup before each test."""
    # Add any per-test setup here
    pass


def pytest_runtest_teardown(item):
    """Teardown after each test."""
    # Add any per-test teardown here
    pass
