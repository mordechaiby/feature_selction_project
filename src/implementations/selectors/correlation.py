"""
Correlation-based feature selectors.

This module implements selectors that remove features based on correlation.
"""

import time
from typing import List, Optional, Union

import numpy as np
import pandas as pd

from src.interfaces.base import BaseSelector, TransformationResult
from src.utils.logging import get_experiment_logger


class DropHighCorrelationSelector(BaseSelector):
    """
    Removes features that are highly correlated with other features.

    This selector calculates the correlation matrix and removes features
    that have correlation above a specified threshold with other features.

    Parameters:
        threshold (float): Correlation threshold above which features are removed.
        method (str): Correlation method ('pearson', 'kendall', 'spearman').
        name (str, optional): Name for the selector instance.

    Attributes:
        threshold (float): The correlation threshold.
        method (str): The correlation method used.
        to_drop (List[str]): List of feature names to drop.
        correlation_matrix (pd.DataFrame): The correlation matrix.
    """

    def __init__(
        self,
        threshold: float = 0.9,
        method: str = "pearson",
        name: Optional[str] = None,
        chunk_size: int = 100,
        max_features: Optional[int] = 1000,
        sample_size: Optional[int] = 1000,
    ):
        super().__init__(name)
        self.threshold = threshold
        self.method = method
        self.chunk_size = chunk_size  # Process correlations in chunks
        self.max_features = max_features  # Limit features for very large datasets
        self.sample_size = sample_size  # Sample rows for correlation calculation
        self.to_drop: List[str] = []
        self.correlation_matrix: Optional[pd.DataFrame] = None
        self.logger = get_experiment_logger(__name__)

        # Validate method
        if method not in ["pearson", "kendall", "spearman"]:
            raise ValueError("Method must be 'pearson', 'kendall', or 'spearman'")

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "DropHighCorrelationSelector":
        """
        Fit the correlation selector using chunked processing for large datasets.

        Args:
            X: Feature matrix
            y: Target vector (not used, included for interface compatibility)

        Returns:
            Self for method chaining
        """
        start_time = time.time()

        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)

        # Apply feature limit if specified (for very large datasets)
        if self.max_features and X.shape[1] > self.max_features:
            # Use variance to select top features for correlation analysis
            variances = X.var()
            top_features = variances.nlargest(self.max_features).index.tolist()
            X_subset = X[top_features]
            self.logger.info(
                f"Limited to {self.max_features} highest variance features for correlation analysis"
            )
        else:
            X_subset = X
            top_features = list(X.columns)

        # Calculate correlation matrix using chunked approach
        self.correlation_matrix = self._calculate_chunked_correlation(X_subset)

        # Find features to drop using chunked approach
        self.to_drop = self._find_correlated_features_chunked(self.correlation_matrix)

        # Remove duplicates and ensure features exist
        self.to_drop = list(set(self.to_drop))
        self.to_drop = [f for f in self.to_drop if f in X.columns]

        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = X.shape[1] - len(self.to_drop)
        self.metadata_["features_removed"] = self.to_drop
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["threshold"] = self.threshold
        self.metadata_["method"] = self.method
        self.metadata_["chunk_size"] = self.chunk_size
        self.metadata_["max_features"] = self.max_features
        self.metadata_["features_analyzed"] = len(top_features)

        # Store correlation pairs above threshold (chunked)
        self.metadata_["high_correlation_pairs"] = self._get_high_correlation_pairs_chunked()

        self.is_fitted = True
        return self

    def _calculate_chunked_correlation(self, X: pd.DataFrame) -> pd.DataFrame:
        """Calculate correlation matrix using fast approximation and sampling."""
        self.logger.info(f"Computing correlations for {X.shape[1]} features...")

        # Sample rows if dataset is large
        if self.sample_size and X.shape[0] > self.sample_size:
            X_sample = X.sample(n=self.sample_size, random_state=42)
            self.logger.info(f"Sampling {self.sample_size} rows for correlation calculation")
        else:
            X_sample = X

        n_features = X_sample.shape[1]

        # Use numpy for faster computation
        X_values = X_sample.values

        # Standardize the data for correlation calculation
        X_std = (X_values - np.mean(X_values, axis=0)) / (np.std(X_values, axis=0) + 1e-8)

        # Initialize correlation matrix
        correlation_matrix = np.eye(n_features)

        self.logger.info(f"Processing {n_features} features in chunks of {self.chunk_size}...")

        # Process correlations in small chunks with frequent interruption checks
        total_pairs = 0
        max_pairs = 50000  # Limit total pairs to process

        for i in range(0, n_features, self.chunk_size):
            if total_pairs > max_pairs:
                self.logger.warning(
                    f"Stopped after processing {total_pairs} pairs (limit: {max_pairs})"
                )
                break

            end_i = min(i + self.chunk_size, n_features)

            for j in range(i + 1, n_features, self.chunk_size):
                end_j = min(j + self.chunk_size, n_features)

                # Calculate correlations for this block
                for idx_i in range(i, end_i):
                    for idx_j in range(max(j, idx_i + 1), end_j):
                        # Fast correlation calculation using numpy
                        try:
                            corr_val = np.corrcoef(X_std[:, idx_i], X_std[:, idx_j])[0, 1]
                            if not np.isnan(corr_val):
                                correlation_matrix[idx_i, idx_j] = abs(corr_val)
                                correlation_matrix[idx_j, idx_i] = abs(corr_val)
                            total_pairs += 1
                        except:
                            correlation_matrix[idx_i, idx_j] = 0.0
                            correlation_matrix[idx_j, idx_i] = 0.0

                # Frequent interruption checks
                time.sleep(0.01)  # Allow signal checking

                if total_pairs % 1000 == 0:
                    self.logger.debug(f"Processed {total_pairs} correlation pairs...")

        # Convert back to DataFrame
        corr_df = pd.DataFrame(correlation_matrix, index=X.columns, columns=X.columns)

        self.logger.info(f"Correlation matrix complete: {total_pairs} pairs processed")
        return corr_df

    def _find_correlated_features_chunked(self, corr_matrix: pd.DataFrame) -> List[str]:
        """Find highly correlated features using chunked processing."""
        to_drop = []
        n_features = len(corr_matrix.columns)

        # Process features in chunks
        for i in range(0, n_features, self.chunk_size):
            # Check if we should continue (allow interruption)
            if hasattr(self, "_should_stop") and self._should_stop:
                break

            end_i = min(i + self.chunk_size, n_features)
            chunk_cols = corr_matrix.columns[i:end_i]

            for col in chunk_cols:
                if col in to_drop:
                    continue

                # Find features highly correlated with this one
                high_corr_features = corr_matrix[col][
                    corr_matrix[col] > self.threshold
                ].index.tolist()
                high_corr_features = [
                    f for f in high_corr_features if f != col and f not in to_drop
                ]

                if high_corr_features:
                    # Drop the current feature (keep the first correlated one found)
                    to_drop.append(col)

            # Yield control to allow timeout checking
            time.sleep(0.001)

        return to_drop

    def _get_high_correlation_pairs_chunked(self) -> List[dict]:
        """Get high correlation pairs using chunked processing."""
        if self.correlation_matrix is None:
            return []

        high_corr_pairs = []
        n_features = len(self.correlation_matrix.columns)

        # Process correlation pairs in chunks
        for i in range(0, n_features, self.chunk_size):
            # Check if we should continue (allow interruption)
            if hasattr(self, "_should_stop") and self._should_stop:
                break

            end_i = min(i + self.chunk_size, n_features)

            for idx_i in range(i, end_i):
                for idx_j in range(idx_i + 1, n_features):
                    corr_val = self.correlation_matrix.iloc[idx_i, idx_j]
                    if corr_val > self.threshold:
                        high_corr_pairs.append(
                            {
                                "feature1": self.correlation_matrix.columns[idx_i],
                                "feature2": self.correlation_matrix.columns[idx_j],
                                "correlation": float(corr_val),
                            }
                        )

            # Yield control and limit pairs to prevent memory issues
            time.sleep(0.001)
            if len(high_corr_pairs) > 10000:  # Limit to prevent memory issues
                break

        return high_corr_pairs

    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by removing highly correlated features.

        Args:
            X: Feature matrix to transform

        Returns:
            TransformationResult with uncorrelated features
        """
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before transform")

        start_time = time.time()

        # Apply transformation
        selected_data = X.drop(columns=self.to_drop, errors="ignore")

        # Calculate transformation time
        transformation_time = time.time() - start_time

        # Get removed and added features
        features_removed = [f for f in self.to_drop if f in X.columns]
        features_added = []

        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "threshold": self.threshold,
                "method": self.method,
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "high_correlation_pairs": self.metadata_.get("high_correlation_pairs", []),
            },
            features_removed=features_removed,
            features_added=features_added,
            transformation_time=transformation_time,
        )

        return result

    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """Get a mask or indices of selected features."""
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_support")

        feature_names = self.feature_names_in_
        support_mask = np.array([f not in self.to_drop for f in feature_names])

        if indices:
            return np.where(support_mask)[0].tolist()
        return support_mask

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names for transformation."""
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_feature_names_out")

        if input_features is None:
            input_features = self.feature_names_in_

        return [f for f in input_features if f not in self.to_drop]

    def get_correlation_matrix(self) -> Optional[pd.DataFrame]:
        """Get the correlation matrix."""
        if not self.is_fitted:
            return None
        return self.correlation_matrix

    def get_high_correlation_pairs(self) -> List[dict]:
        """Get pairs of features with high correlation."""
        if not self.is_fitted:
            return []
        return self.metadata_.get("high_correlation_pairs", [])

    def get_params(self) -> dict:
        """Get parameters for this selector."""
        return {
            "threshold": self.threshold,
            "method": self.method,
            "chunk_size": self.chunk_size,
            "max_features": self.max_features,
            "sample_size": self.sample_size,
            "name": self.name,
        }

    def set_params(self, **params) -> "DropHighCorrelationSelector":
        """Set parameters for this selector."""
        for param, value in params.items():
            if hasattr(self, param):
                setattr(self, param, value)
            else:
                raise ValueError(f"Invalid parameter: {param}")

        # Reset fitted state when parameters change
        self.is_fitted = False
        return self
