"""
Dask-enhanced feature selectors for distributed processing.

This module provides Dask-compatible wrappers and enhancements for
memory-intensive selectors to improve performance on large datasets.
"""

import time
from typing import List, Optional, Union

import dask.dataframe as dd
import numpy as np
import pandas as pd

from src.interfaces.base import BaseSelector, TransformationResult
from src.utils.dask_utils import (
    compute_correlation_dask,
    compute_missing_ratio_dask,
    compute_variance_dask,
    ensure_pandas,
)


class DaskVarianceThresholdSelector(BaseSelector):
    """
    Dask-enhanced variance threshold selector.
    
    This selector uses Dask for variance computation, allowing efficient
    processing of very large datasets that don't fit in memory.
    
    Parameters:
        threshold (float): Minimum variance threshold. Features below this are removed.
        use_dask (bool): Whether to use Dask for computation. Default is True.
        sample_size (int, optional): Sample size for variance calculation.
        name (str, optional): Name for the selector instance.
    
    Attributes:
        threshold (float): Variance threshold.
        use_dask (bool): Whether Dask is used.
        support_mask (np.ndarray): Boolean mask of selected features.
        variances_ (pd.Series): Computed variances for each feature.
    
    Example:
        >>> selector = DaskVarianceThresholdSelector(threshold=0.01, use_dask=True)
        >>> result = selector.fit_transform(X, y)
    """
    
    def __init__(
        self,
        threshold: float = 0.0,
        use_dask: bool = True,
        sample_size: Optional[int] = None,
        name: Optional[str] = None
    ):
        super().__init__(name)
        self.threshold = threshold
        self.use_dask = use_dask
        self.sample_size = sample_size
        self.support_mask: Optional[np.ndarray] = None
        self.variances_: Optional[pd.Series] = None
    
    def fit(self, X: Union[pd.DataFrame, dd.DataFrame], y: Optional[pd.Series] = None) -> "DaskVarianceThresholdSelector":
        """
        Fit the variance threshold selector.
        
        Args:
            X: Feature matrix (pandas or Dask DataFrame)
            y: Target vector (not used)
        
        Returns:
            Self for method chaining
        """
        start_time = time.time()
        
        # Store feature names
        if isinstance(X, dd.DataFrame):
            feature_names = X.columns.tolist()
        else:
            feature_names = list(X.columns)
        
        self.metadata_["feature_names_in"] = feature_names
        
        # Compute variances using Dask if enabled
        if self.use_dask:
            self.variances_ = compute_variance_dask(X, sample_size=self.sample_size)
        else:
            X_pandas = ensure_pandas(X)
            if self.sample_size and self.sample_size < len(X_pandas):
                X_pandas = X_pandas.sample(n=self.sample_size, random_state=42)
            self.variances_ = X_pandas.var()
        
        # Create support mask
        self.support_mask = (self.variances_ > self.threshold).values
        
        # Store metadata
        self.metadata_["n_features_in"] = len(feature_names)
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(feature_names) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["threshold"] = self.threshold
        self.metadata_["use_dask"] = self.use_dask
        
        self.is_fitted = True
        return self
    
    def transform(self, X: Union[pd.DataFrame, dd.DataFrame]) -> TransformationResult:
        """
        Transform data by removing low-variance features.
        
        Args:
            X: Feature matrix to transform
        
        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("DaskVarianceThresholdSelector must be fitted before transform")
        
        start_time = time.time()
        
        # Convert to pandas if needed
        X_pandas = ensure_pandas(X)
        
        # Select features
        selected_data = X_pandas.loc[:, self.support_mask]
        
        # Get removed features
        features_removed = [col for i, col in enumerate(X_pandas.columns) if not self.support_mask[i]]
        
        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "threshold": self.threshold,
                "use_dask": self.use_dask,
                "n_features_in": len(X_pandas.columns),
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
            },
            features_removed=features_removed,
            features_added=[],
            transformation_time=time.time() - start_time,
        )
        
        return result
    
    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """Get mask or indices of selected features."""
        if not self.is_fitted:
            raise ValueError("DaskVarianceThresholdSelector must be fitted before get_support")
        
        if indices:
            return np.where(self.support_mask)[0].tolist()
        return self.support_mask
    
    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names."""
        if not self.is_fitted:
            raise ValueError("DaskVarianceThresholdSelector must be fitted before get_feature_names_out")
        
        features = input_features or self.feature_names_in_
        return [f for i, f in enumerate(features) if self.support_mask[i]]


class DaskDropMissingSelector(BaseSelector):
    """
    Dask-enhanced missing value selector.
    
    Uses Dask for efficient missing value ratio computation on large datasets.
    
    Parameters:
        threshold (float): Maximum allowed missing ratio (0.0 to 1.0).
        use_dask (bool): Whether to use Dask for computation. Default is True.
        name (str, optional): Name for the selector instance.
    
    Attributes:
        threshold (float): Missing ratio threshold.
        use_dask (bool): Whether Dask is used.
        support_mask (np.ndarray): Boolean mask of selected features.
        missing_ratios_ (pd.Series): Computed missing ratios for each feature.
    
    Example:
        >>> selector = DaskDropMissingSelector(threshold=0.1, use_dask=True)
        >>> result = selector.fit_transform(X, y)
    """
    
    def __init__(
        self,
        threshold: float = 0.1,
        use_dask: bool = True,
        name: Optional[str] = None
    ):
        super().__init__(name)
        self.threshold = threshold
        self.use_dask = use_dask
        self.support_mask: Optional[np.ndarray] = None
        self.missing_ratios_: Optional[pd.Series] = None
    
    def fit(self, X: Union[pd.DataFrame, dd.DataFrame], y: Optional[pd.Series] = None) -> "DaskDropMissingSelector":
        """
        Fit the missing value selector.
        
        Args:
            X: Feature matrix (pandas or Dask DataFrame)
            y: Target vector (not used)
        
        Returns:
            Self for method chaining
        """
        start_time = time.time()
        
        # Store feature names
        if isinstance(X, dd.DataFrame):
            feature_names = X.columns.tolist()
        else:
            feature_names = list(X.columns)
        
        self.metadata_["feature_names_in"] = feature_names
        
        # Compute missing ratios using Dask if enabled
        if self.use_dask:
            self.missing_ratios_ = compute_missing_ratio_dask(X)
        else:
            X_pandas = ensure_pandas(X)
            self.missing_ratios_ = X_pandas.isnull().sum() / len(X_pandas)
        
        # Create support mask
        self.support_mask = (self.missing_ratios_ <= self.threshold).values
        
        # Store metadata
        self.metadata_["n_features_in"] = len(feature_names)
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(feature_names) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["threshold"] = self.threshold
        self.metadata_["use_dask"] = self.use_dask
        
        self.is_fitted = True
        return self
    
    def transform(self, X: Union[pd.DataFrame, dd.DataFrame]) -> TransformationResult:
        """
        Transform data by removing features with high missing ratios.
        
        Args:
            X: Feature matrix to transform
        
        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("DaskDropMissingSelector must be fitted before transform")
        
        start_time = time.time()
        
        # Convert to pandas if needed
        X_pandas = ensure_pandas(X)
        
        # Select features
        selected_data = X_pandas.loc[:, self.support_mask]
        
        # Get removed features
        features_removed = [col for i, col in enumerate(X_pandas.columns) if not self.support_mask[i]]
        
        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "threshold": self.threshold,
                "use_dask": self.use_dask,
                "n_features_in": len(X_pandas.columns),
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
            },
            features_removed=features_removed,
            features_added=[],
            transformation_time=time.time() - start_time,
        )
        
        return result
    
    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """Get mask or indices of selected features."""
        if not self.is_fitted:
            raise ValueError("DaskDropMissingSelector must be fitted before get_support")
        
        if indices:
            return np.where(self.support_mask)[0].tolist()
        return self.support_mask
    
    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names."""
        if not self.is_fitted:
            raise ValueError("DaskDropMissingSelector must be fitted before get_feature_names_out")
        
        features = input_features or self.feature_names_in_
        return [f for i, f in enumerate(features) if self.support_mask[i]]


class DaskDropHighCorrelationSelector(BaseSelector):
    """
    Dask-enhanced correlation-based selector.
    
    Uses Dask for efficient correlation computation on very large feature sets.
    
    Parameters:
        threshold (float): Correlation threshold (0.0 to 1.0). Default is 0.95.
        method (str): Correlation method ('pearson', 'spearman', 'kendall'). Default is 'pearson'.
        use_dask (bool): Whether to use Dask for computation. Default is True.
        name (str, optional): Name for the selector instance.
    
    Attributes:
        threshold (float): Correlation threshold.
        method (str): Correlation method.
        use_dask (bool): Whether Dask is used.
        support_mask (np.ndarray): Boolean mask of selected features.
        correlation_matrix_ (pd.DataFrame): Computed correlation matrix.
    
    Example:
        >>> selector = DaskDropHighCorrelationSelector(threshold=0.95, use_dask=True)
        >>> result = selector.fit_transform(X, y)
    """
    
    def __init__(
        self,
        threshold: float = 0.95,
        method: str = 'pearson',
        use_dask: bool = True,
        name: Optional[str] = None
    ):
        super().__init__(name)
        self.threshold = threshold
        self.method = method
        self.use_dask = use_dask
        self.support_mask: Optional[np.ndarray] = None
        self.correlation_matrix_: Optional[pd.DataFrame] = None
    
    def fit(self, X: Union[pd.DataFrame, dd.DataFrame], y: Optional[pd.Series] = None) -> "DaskDropHighCorrelationSelector":
        """
        Fit the correlation-based selector.
        
        Args:
            X: Feature matrix (pandas or Dask DataFrame)
            y: Target vector (not used)
        
        Returns:
            Self for method chaining
        """
        start_time = time.time()
        
        # Store feature names
        if isinstance(X, dd.DataFrame):
            feature_names = X.columns.tolist()
        else:
            feature_names = list(X.columns)
        
        self.metadata_["feature_names_in"] = feature_names
        
        # Compute correlation matrix using Dask if enabled
        if self.use_dask:
            self.correlation_matrix_ = compute_correlation_dask(X, method=self.method)
        else:
            X_pandas = ensure_pandas(X)
            self.correlation_matrix_ = X_pandas.corr(method=self.method)
        
        # Find highly correlated features
        upper_tri = np.triu(np.abs(self.correlation_matrix_.values), k=1)
        to_drop = set()
        
        for i in range(len(feature_names)):
            if feature_names[i] in to_drop:
                continue
            for j in range(i + 1, len(feature_names)):
                if upper_tri[i, j] > self.threshold:
                    to_drop.add(feature_names[j])
        
        # Create support mask
        self.support_mask = np.array([col not in to_drop for col in feature_names])
        
        # Store metadata
        self.metadata_["n_features_in"] = len(feature_names)
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = list(to_drop)
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["threshold"] = self.threshold
        self.metadata_["method"] = self.method
        self.metadata_["use_dask"] = self.use_dask
        
        self.is_fitted = True
        return self
    
    def transform(self, X: Union[pd.DataFrame, dd.DataFrame]) -> TransformationResult:
        """
        Transform data by removing highly correlated features.
        
        Args:
            X: Feature matrix to transform
        
        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("DaskDropHighCorrelationSelector must be fitted before transform")
        
        start_time = time.time()
        
        # Convert to pandas if needed
        X_pandas = ensure_pandas(X)
        
        # Select features
        selected_data = X_pandas.loc[:, self.support_mask]
        
        # Get removed features
        features_removed = [col for i, col in enumerate(X_pandas.columns) if not self.support_mask[i]]
        
        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "threshold": self.threshold,
                "method": self.method,
                "use_dask": self.use_dask,
                "n_features_in": len(X_pandas.columns),
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
            },
            features_removed=features_removed,
            features_added=[],
            transformation_time=time.time() - start_time,
        )
        
        return result
    
    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """Get mask or indices of selected features."""
        if not self.is_fitted:
            raise ValueError("DaskDropHighCorrelationSelector must be fitted before get_support")
        
        if indices:
            return np.where(self.support_mask)[0].tolist()
        return self.support_mask
    
    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names."""
        if not self.is_fitted:
            raise ValueError("DaskDropHighCorrelationSelector must be fitted before get_feature_names_out")
        
        features = input_features or self.feature_names_in_
        return [f for i, f in enumerate(features) if self.support_mask[i]]

