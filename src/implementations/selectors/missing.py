"""
Missing value-based feature selectors.

This module implements selectors that handle missing values.
"""

import time
from typing import List, Optional, Union

import numpy as np
import pandas as pd

from src.interfaces.base import BaseSelector, TransformationResult


class DropMissingSelector(BaseSelector):
    """
    Removes features with missing value ratio above a threshold.

    This selector calculates the proportion of missing values in each feature
    and removes features that exceed the specified threshold.

    Parameters:
        threshold (float): Missing value ratio threshold above which features are removed.
        name (str, optional): Name for the selector instance.

    Attributes:
        threshold (float): The missing value threshold.
        missing_ratios (pd.Series): Missing value ratios for each feature.
        keep_columns (List[str]): List of feature names to keep.
    """

    def __init__(self, threshold: float = 0.2, name: Optional[str] = None):
        super().__init__(name)
        self.threshold = threshold
        self.missing_ratios: Optional[pd.Series] = None
        self.keep_columns: List[str] = []

        # Validate threshold
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "DropMissingSelector":
        """
        Fit the missing value selector.

        Args:
            X: Feature matrix
            y: Target vector (not used, included for interface compatibility)

        Returns:
            Self for method chaining
        """
        start_time = time.time()

        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)

        # Calculate missing value ratios
        self.missing_ratios = X.isnull().mean()

        # Find features to keep (missing ratio below threshold)
        self.keep_columns = list(X.columns[self.missing_ratios < self.threshold])

        # Features to drop
        features_to_drop = list(X.columns[self.missing_ratios >= self.threshold])

        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = len(self.keep_columns)
        self.metadata_["features_removed"] = features_to_drop
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["threshold"] = self.threshold

        # Store missing ratios for all features
        self.metadata_["missing_ratios"] = self.missing_ratios.to_dict()

        # Store detailed missing info
        missing_info = []
        for feature in X.columns:
            missing_count = X[feature].isnull().sum()
            missing_ratio = missing_count / len(X)
            missing_info.append(
                {
                    "feature": feature,
                    "missing_count": int(missing_count),
                    "missing_ratio": float(missing_ratio),
                    "kept": missing_ratio < self.threshold,
                }
            )

        self.metadata_["missing_info"] = missing_info

        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by removing features with high missing value ratios.

        Args:
            X: Feature matrix to transform

        Returns:
            TransformationResult with features having acceptable missing ratios
        """
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before transform")

        start_time = time.time()

        # Apply transformation - keep only selected columns
        available_columns = [col for col in self.keep_columns if col in X.columns]
        selected_data = X[available_columns]

        # Calculate transformation time
        transformation_time = time.time() - start_time

        # Get removed and added features
        features_removed = [col for col in X.columns if col not in available_columns]
        features_added = []

        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "threshold": self.threshold,
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "missing_ratios": self.metadata_.get("missing_ratios", {}),
                "missing_info": self.metadata_.get("missing_info", []),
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
        support_mask = np.array([f in self.keep_columns for f in feature_names])

        if indices:
            return np.where(support_mask)[0].tolist()
        return support_mask

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names for transformation."""
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_feature_names_out")

        if input_features is None:
            input_features = self.feature_names_in_

        return [f for f in input_features if f in self.keep_columns]

    def get_missing_ratios(self) -> Optional[pd.Series]:
        """Get missing value ratios for all features."""
        if not self.is_fitted:
            return None
        return self.missing_ratios

    def get_missing_info(self) -> List[dict]:
        """Get detailed missing value information for all features."""
        if not self.is_fitted:
            return []
        return self.metadata_.get("missing_info", [])

    def get_params(self) -> dict:
        """Get parameters for this selector."""
        return {"threshold": self.threshold, "name": self.name}

    def set_params(self, **params) -> "DropMissingSelector":
        """Set parameters for this selector."""
        for param, value in params.items():
            if hasattr(self, param):
                setattr(self, param, value)
            else:
                raise ValueError(f"Invalid parameter: {param}")

        # Validate threshold if changed
        if "threshold" in params:
            if not 0 <= params["threshold"] <= 1:
                raise ValueError("Threshold must be between 0 and 1")

        # Reset fitted state when parameters change
        self.is_fitted = False
        return self
