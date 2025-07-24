"""
Dimensionality reduction-based feature selectors.

This module implements selectors that reduce dimensionality.
"""

import time
from typing import List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.interfaces.base import BaseSelector, TransformationResult


class PCASelector(BaseSelector):
    """
    Principal Component Analysis (PCA) selector for dimensionality reduction.

    This selector reduces the dimensionality of the feature space by projecting
    the data onto the principal components that capture the most variance.

    Parameters:
        n_components (int or float): Number of components to keep. If float,
                                   represents the fraction of variance to retain.
        scale_features (bool): Whether to standardize features before PCA.
        random_state (int, optional): Random state for reproducibility.
        name (str, optional): Name for the selector instance.

    Attributes:
        n_components: Number of components to keep.
        scale_features (bool): Whether features are scaled.
        pca: The PCA transformer.
        scaler: The StandardScaler (if scale_features=True).
        component_names (List[str]): Names of the principal components.
    """

    def __init__(
        self,
        n_components: Union[int, float] = 2,
        scale_features: bool = True,
        random_state: Optional[int] = None,
        name: Optional[str] = None,
    ):
        super().__init__(name)
        self.n_components = n_components
        self.scale_features = scale_features
        self.random_state = random_state

        self.pca = PCA(n_components=n_components, random_state=random_state)
        self.scaler = StandardScaler() if scale_features else None
        self.component_names: List[str] = []

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "PCASelector":
        """
        Fit the PCA selector.

        Args:
            X: Feature matrix
            y: Target vector (not used, included for interface compatibility)

        Returns:
            Self for method chaining
        """
        start_time = time.time()

        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)

        # Prepare data
        X_transformed = X.copy()

        # Scale features if requested
        if self.scale_features:
            X_transformed = pd.DataFrame(
                self.scaler.fit_transform(X_transformed), columns=X.columns, index=X.index
            )

        # Fit PCA
        self.pca.fit(X_transformed)

        # Determine actual number of components
        if isinstance(self.n_components, float):
            # n_components is variance ratio
            actual_components = self.pca.n_components_
        else:
            # n_components is number of components
            actual_components = min(self.n_components, X.shape[1])

        # Generate component names
        self.component_names = [f"PC{i+1}" for i in range(actual_components)]

        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = actual_components
        self.metadata_["features_removed"] = list(
            X.columns
        )  # All original features are transformed
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["n_components"] = self.n_components
        self.metadata_["scale_features"] = self.scale_features
        self.metadata_["explained_variance_ratio"] = self.pca.explained_variance_ratio_.tolist()
        self.metadata_["explained_variance"] = self.pca.explained_variance_.tolist()
        self.metadata_["cumulative_variance_ratio"] = np.cumsum(
            self.pca.explained_variance_ratio_
        ).tolist()

        # Store component loadings (how much each original feature contributes to each component)
        if hasattr(self.pca, "components_"):
            component_loadings = pd.DataFrame(
                self.pca.components_.T, columns=self.component_names, index=X.columns
            )
            self.metadata_["component_loadings"] = component_loadings.to_dict()

        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data using PCA.

        Args:
            X: Feature matrix to transform

        Returns:
            TransformationResult with principal components
        """
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before transform")

        start_time = time.time()

        # Prepare data
        X_transformed = X.copy()

        # Scale features if requested
        if self.scale_features:
            X_transformed = pd.DataFrame(
                self.scaler.transform(X_transformed), columns=X.columns, index=X.index
            )

        # Apply PCA transformation
        components = self.pca.transform(X_transformed)

        # Create DataFrame with component names
        selected_data = pd.DataFrame(components, columns=self.component_names, index=X.index)

        # Calculate transformation time
        transformation_time = time.time() - start_time

        # Get removed and added features
        features_removed = list(X.columns)  # All original features are transformed
        features_added = self.component_names

        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "n_components": self.n_components,
                "scale_features": self.scale_features,
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "features_added_count": len(features_added),
                "explained_variance_ratio": self.metadata_.get("explained_variance_ratio", []),
                "explained_variance": self.metadata_.get("explained_variance", []),
                "cumulative_variance_ratio": self.metadata_.get("cumulative_variance_ratio", []),
                "component_loadings": self.metadata_.get("component_loadings", {}),
            },
            features_removed=features_removed,
            features_added=features_added,
            transformation_time=transformation_time,
        )

        return result

    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """
        Get a mask or indices of selected features.

        Note: PCA transforms all features, so this returns information about components.
        """
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_support")

        # For PCA, we consider all components as "selected"
        n_components = len(self.component_names)
        support_mask = np.ones(n_components, dtype=bool)

        if indices:
            return list(range(n_components))
        return support_mask

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names for transformation."""
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_feature_names_out")

        return self.component_names

    def get_explained_variance_ratio(self) -> Optional[np.ndarray]:
        """Get explained variance ratio for each component."""
        if not self.is_fitted:
            return None
        return self.pca.explained_variance_ratio_

    def get_explained_variance(self) -> Optional[np.ndarray]:
        """Get explained variance for each component."""
        if not self.is_fitted:
            return None
        return self.pca.explained_variance_

    def get_cumulative_variance_ratio(self) -> Optional[np.ndarray]:
        """Get cumulative explained variance ratio."""
        if not self.is_fitted:
            return None
        return np.cumsum(self.pca.explained_variance_ratio_)

    def get_components(self) -> Optional[np.ndarray]:
        """Get the principal components (loadings)."""
        if not self.is_fitted:
            return None
        return self.pca.components_

    def get_component_loadings(self) -> Optional[pd.DataFrame]:
        """Get component loadings as a DataFrame."""
        if not self.is_fitted:
            return None

        if hasattr(self.pca, "components_"):
            return pd.DataFrame(
                self.pca.components_.T, columns=self.component_names, index=self.feature_names_in_
            )
        return None

    def inverse_transform(self, X_transformed: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data back to original space.

        Args:
            X_transformed: Transformed data (principal components)

        Returns:
            Data in original feature space
        """
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before inverse_transform")

        # Apply inverse PCA transformation
        X_inverse = self.pca.inverse_transform(X_transformed)

        # Apply inverse scaling if features were scaled
        if self.scale_features:
            X_inverse = self.scaler.inverse_transform(X_inverse)

        # Create DataFrame with original feature names
        return pd.DataFrame(X_inverse, columns=self.feature_names_in_, index=X_transformed.index)

    def get_params(self) -> dict:
        """Get parameters for this selector."""
        return {
            "n_components": self.n_components,
            "scale_features": self.scale_features,
            "random_state": self.random_state,
            "name": self.name,
        }

    def set_params(self, **params) -> "PCASelector":
        """Set parameters for this selector."""
        for param, value in params.items():
            if hasattr(self, param):
                setattr(self, param, value)
            else:
                raise ValueError(f"Invalid parameter: {param}")

        # Recreate PCA and scaler with new parameters
        self.pca = PCA(n_components=self.n_components, random_state=self.random_state)
        self.scaler = StandardScaler() if self.scale_features else None

        # Reset fitted state when parameters change
        self.is_fitted = False
        return self
