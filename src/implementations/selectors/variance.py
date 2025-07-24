"""
Variance-based feature selectors.

This module implements selectors that remove features based on their variance.
"""

import time
from typing import List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold

from src.interfaces.base import BaseSelector, TransformationResult
from src.utils.logging import get_experiment_logger


class VarianceThresholdSelector(BaseSelector):
    """
    Removes features with variance below a threshold.

    This selector removes features that have low variance, which are likely
    to be less informative for machine learning models.

    Parameters:
        threshold (float): Features with variance below this threshold will be removed.
                          Default is 0.0 (removes constant features).
        name (str, optional): Name for the selector instance.

    Attributes:
        threshold (float): The variance threshold.
        selector (VarianceThreshold): The underlying sklearn selector.
        support_mask (np.ndarray): Boolean mask of selected features.
    """

    def __init__(
        self,
        threshold: float = 0.0,
        name: Optional[str] = None,
        chunk_size: int = 10,
        sample_size: Optional[int] = None,
    ):
        super().__init__(name)
        self.threshold = threshold
        self.chunk_size = chunk_size  # Process features in chunks
        self.sample_size = sample_size  # Sample rows for variance calculation
        self.selector = VarianceThreshold(threshold=threshold)
        self.support_mask: Optional[np.ndarray] = None
        self.variances_: Optional[np.ndarray] = None
        self.logger = get_experiment_logger(__name__)

    def fit(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None, timeout: Optional[float] = None
    ) -> "VarianceThresholdSelector":
        """
        Fit the variance threshold selector using chunked processing for large datasets.

        Args:
            X: Feature matrix
            y: Target vector (not used, included for interface compatibility)
            timeout: Maximum time allowed in seconds

        Returns:
            Self for method chaining
        """
        start_time = time.time()

        # Calculate deadline for timeout checking
        if timeout is not None:
            deadline = start_time + timeout
        else:
            deadline = None

        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)

        # For large datasets, use chunked approach with deadline checking
        if X.shape[1] > 1000:
            self.logger.info(
                f"Computing variances for {X.shape[1]} features using chunked approach..."
            )
            if timeout:
                self.logger.info(f"Timeout: {timeout}s")
            self.variances_ = self._calculate_chunked_variances(X, deadline, start_time)
            self.support_mask = self.variances_ > self.threshold

            # Create a minimal selector for interface compatibility
            self.selector = VarianceThreshold(threshold=self.threshold)
            self.selector.variances_ = self.variances_
        else:
            # Use sklearn for smaller datasets (more robust)
            self.selector.fit(X)
            self.support_mask = self.selector.get_support()
            self.variances_ = getattr(self.selector, "variances_", None)

        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(X.columns) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["threshold"] = self.threshold
        self.metadata_["chunk_size"] = self.chunk_size
        self.metadata_["sample_size"] = self.sample_size

        self.is_fitted = True
        return self

    def fit_transform(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None, timeout: Optional[float] = None
    ) -> TransformationResult:
        """
        Fit the transformer and transform the data with timeout support.

        Args:
            X: Feature matrix
            y: Target vector (optional)
            timeout: Maximum time allowed in seconds

        Returns:
            TransformationResult with transformed data and metadata
        """
        self.fit(X, y, timeout=timeout)
        return self.transform(X)

    def _calculate_chunked_variances(
        self, X: pd.DataFrame, deadline: Optional[float] = None, start_time: float = None
    ) -> np.ndarray:
        """Calculate variances using chunked processing with deadline checking."""

        # Sample rows if dataset is large
        if self.sample_size and X.shape[0] > self.sample_size:
            X_sample = X.sample(n=self.sample_size, random_state=42)
            self.logger.info(f"Sampling {self.sample_size} rows for variance calculation")
        else:
            X_sample = X

        n_features = X_sample.shape[1]
        variances = np.zeros(n_features)

        self.logger.info(f"Processing {n_features} features in chunks of {self.chunk_size}...")

        # Process features in chunks with deadline checking
        for start_idx in range(0, n_features, self.chunk_size):
            # Check deadline before processing each chunk
            if deadline is not None and time.time() > deadline:
                elapsed = time.time() - start_time if start_time else 0
                raise TimeoutError(f"Variance computation timed out after {elapsed:.1f}s")

            end_idx = min(start_idx + self.chunk_size, n_features)
            chunk = X_sample.iloc[:, start_idx:end_idx]

            # Compute variance for this chunk
            try:
                chunk_variances = chunk.var().values
                variances[start_idx:end_idx] = chunk_variances
            except Exception as e:
                self.logger.warning(
                    f"Error computing variance for chunk {start_idx}:{end_idx}: {e}"
                )
                # Set to zero variance for problematic features
                variances[start_idx:end_idx] = 0.0

            # Log progress for large datasets
            if n_features > 5000 and (start_idx // self.chunk_size) % 100 == 0:
                progress = (end_idx / n_features) * 100
                if deadline:
                    remaining = deadline - time.time()
                    self.logger.debug(
                        f"Variance computation: {progress:.1f}% complete ({end_idx}/{n_features} features), {remaining:.1f}s remaining"
                    )
                else:
                    self.logger.debug(
                        f"Variance computation: {progress:.1f}% complete ({end_idx}/{n_features} features)"
                    )

        self.logger.info(f"Variance calculation complete for {n_features} features")
        return variances

    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by removing low-variance features.

        Args:
            X: Feature matrix to transform

        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before transform")

        start_time = time.time()

        # Apply transformation
        selected_data = X.loc[:, self.support_mask]

        # Calculate transformation time
        transformation_time = time.time() - start_time

        # Get removed and added features
        features_removed = [col for i, col in enumerate(X.columns) if not self.support_mask[i]]
        features_added = []  # This selector doesn't add features

        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "threshold": self.threshold,
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "variance_scores": (
                    self.selector.variances_.tolist()
                    if hasattr(self.selector, "variances_")
                    else None
                ),
            },
            features_removed=features_removed,
            features_added=features_added,
            transformation_time=transformation_time,
        )

        return result

    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """
        Get a mask or indices of selected features.

        Args:
            indices: If True, return indices; if False, return boolean mask

        Returns:
            Boolean mask or indices of selected features
        """
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_support")

        if indices:
            return np.where(self.support_mask)[0].tolist()
        return self.support_mask

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """
        Get output feature names for transformation.

        Args:
            input_features: Input feature names (uses fitted names if None)

        Returns:
            List of output feature names
        """
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_feature_names_out")

        if input_features is None:
            input_features = self.feature_names_in_

        return [f for i, f in enumerate(input_features) if self.support_mask[i]]

    def get_variance_scores(self) -> Optional[np.ndarray]:
        """
        Get variance scores for all features.

        Returns:
            Array of variance scores or None if not fitted
        """
        if not self.is_fitted:
            return None

        return self.variances_

    def get_params(self) -> dict:
        """Get parameters for this selector."""
        return {
            "threshold": self.threshold,
            "chunk_size": self.chunk_size,
            "sample_size": self.sample_size,
            "name": self.name,
        }

    def set_params(self, **params) -> "VarianceThresholdSelector":
        """Set parameters for this selector."""
        for param, value in params.items():
            if hasattr(self, param):
                setattr(self, param, value)
            else:
                raise ValueError(f"Invalid parameter: {param}")

        # Recreate selector with new parameters
        self.selector = VarianceThreshold(threshold=self.threshold)
        # Reset fitted state when parameters change
        self.is_fitted = False
        return self
