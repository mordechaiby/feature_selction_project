"""
Model-based feature selectors.

This module implements selectors that use machine learning models to select features.
"""

import time
from typing import Any, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.linear_model import Lasso, LogisticRegression

from src.interfaces.base import BaseSelector, TransformationResult


class LassoSelector(BaseSelector):
    """
    Selects features using Lasso regression (L1 regularization).

    This selector uses the coefficients from Lasso regression to select features.
    Features with non-zero coefficients are selected.

    Parameters:
        alpha (float): Regularization strength. Higher values mean more regularization.
        mode (str): 'classification' or 'regression' to determine the Lasso type.
        max_iter (int): Maximum number of iterations for Lasso solver.
        random_state (int, optional): Random state for reproducibility.
        name (str, optional): Name for the selector instance.

    Attributes:
        alpha (float): The regularization strength.
        mode (str): Task mode (classification or regression).
        lasso_model: The underlying Lasso model.
        support_mask (np.ndarray): Boolean mask of selected features.
    """

    def __init__(
        self,
        alpha: float = 0.01,
        mode: str = "regression",
        max_iter: int = 10000,
        random_state: Optional[int] = None,
        name: Optional[str] = None,
    ):
        super().__init__(name)
        self.alpha = alpha
        self.mode = mode
        self.max_iter = max_iter
        self.random_state = random_state

        # Choose Lasso model based on mode
        if mode == "classification":
            self.lasso_model = LogisticRegression(
                penalty="l1",
                C=1 / alpha,
                solver="liblinear",
                max_iter=max_iter,
                random_state=random_state,
            )
        elif mode == "regression":
            self.lasso_model = Lasso(alpha=alpha, max_iter=max_iter, random_state=random_state)
        else:
            raise ValueError("Mode must be 'classification' or 'regression'")

        self.support_mask: Optional[np.ndarray] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LassoSelector":
        """
        Fit the Lasso selector.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            Self for method chaining
        """
        start_time = time.time()

        # Validate target based on mode
        if self.mode == "classification" and not self._is_classification_target(y):
            raise ValueError("LassoSelector in classification mode requires categorical target")
        elif self.mode == "regression" and not self._is_regression_target(y):
            raise ValueError("LassoSelector in regression mode requires continuous target")

        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)

        # Fit the model
        self.lasso_model.fit(X, y)

        # Get feature importance (coefficients)
        if hasattr(self.lasso_model, "coef_"):
            if self.lasso_model.coef_.ndim > 1:
                # For multi-class classification, take max absolute coefficient
                coefficients = np.max(np.abs(self.lasso_model.coef_), axis=0)
            else:
                coefficients = np.abs(self.lasso_model.coef_)
        else:
            raise ValueError("Model does not have coefficients")

        # Create support mask (non-zero coefficients)
        self.support_mask = coefficients != 0

        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(X.columns) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["alpha"] = self.alpha
        self.metadata_["mode"] = self.mode
        self.metadata_["coefficients"] = coefficients.tolist()

        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by selecting features with non-zero coefficients.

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
        features_added = []

        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "alpha": self.alpha,
                "mode": self.mode,
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "coefficients": self.metadata_.get("coefficients", []),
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

        if indices:
            return np.where(self.support_mask)[0].tolist()
        return self.support_mask

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names for transformation."""
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_feature_names_out")

        if input_features is None:
            input_features = self.feature_names_in_

        return [f for i, f in enumerate(input_features) if self.support_mask[i]]

    def get_coefficients(self) -> Optional[np.ndarray]:
        """Get Lasso coefficients for all features."""
        if not self.is_fitted:
            return None
        return np.array(self.metadata_.get("coefficients", []))

    def _is_classification_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for classification."""
        return y.dtype in ["int64", "int32", "category", "object"] or y.nunique() <= 20

    def _is_regression_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for regression."""
        return y.dtype in ["float64", "float32"] or y.nunique() > 20


class RFESelector(BaseSelector):
    """
    Recursive Feature Elimination selector.

    This selector uses recursive feature elimination with a given estimator
    to select features by recursively eliminating the least important features.

    Parameters:
        estimator (BaseEstimator, optional): The base estimator to use for RFE.
        n_features_to_select (int): Number of features to select.
        step (int or float): Number/fraction of features to remove at each iteration.
        name (str, optional): Name for the selector instance.

    Attributes:
        estimator: The base estimator.
        n_features_to_select (int): Number of features to select.
        step: Step size for feature elimination.
        rfe_selector: The underlying RFE selector.
        support_mask (np.ndarray): Boolean mask of selected features.
    """

    def __init__(
        self,
        estimator: Optional[BaseEstimator] = None,
        n_features_to_select: int = 10,
        step: Union[int, float] = 1,
        name: Optional[str] = None,
    ):
        super().__init__(name)
        self.n_features_to_select = n_features_to_select
        self.step = step

        # Use LogisticRegression as default estimator
        if estimator is None:
            estimator = LogisticRegression(max_iter=1000)
        self.estimator = estimator

        self.rfe_selector = RFE(
            estimator=estimator, n_features_to_select=n_features_to_select, step=step
        )
        self.support_mask: Optional[np.ndarray] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RFESelector":
        """
        Fit the RFE selector.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            Self for method chaining
        """
        start_time = time.time()

        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)

        # Fit the selector
        self.rfe_selector.fit(X, y)
        self.support_mask = self.rfe_selector.get_support()

        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(X.columns) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["n_features_to_select"] = self.n_features_to_select
        self.metadata_["step"] = self.step
        self.metadata_["estimator_type"] = type(self.estimator).__name__

        # Store feature rankings if available
        if hasattr(self.rfe_selector, "ranking_"):
            self.metadata_["feature_rankings"] = self.rfe_selector.ranking_.tolist()

        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by selecting features chosen by RFE.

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
        features_added = []

        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "n_features_to_select": self.n_features_to_select,
                "step": self.step,
                "estimator_type": self.metadata_.get("estimator_type", "Unknown"),
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "feature_rankings": self.metadata_.get("feature_rankings", []),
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

        if indices:
            return np.where(self.support_mask)[0].tolist()
        return self.support_mask

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names for transformation."""
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_feature_names_out")

        if input_features is None:
            input_features = self.feature_names_in_

        return [f for i, f in enumerate(input_features) if self.support_mask[i]]

    def get_rankings(self) -> Optional[np.ndarray]:
        """Get feature rankings from RFE."""
        if not self.is_fitted:
            return None
        return getattr(self.rfe_selector, "ranking_", None)


class RandomForestSelector(BaseSelector):
    """
    Random Forest-based feature selector.

    This selector uses Random Forest feature importance to select features.
    Features with importance above a threshold are selected.

    Parameters:
        n_features_to_select (int, optional): Number of features to select.
        threshold (float, optional): Importance threshold for feature selection.
        mode (str): 'classification' or 'regression' to determine RF type.
        n_estimators (int): Number of trees in the forest.
        random_state (int, optional): Random state for reproducibility.
        name (str, optional): Name for the selector instance.

    Attributes:
        n_features_to_select (int): Number of features to select.
        threshold (float): Importance threshold.
        mode (str): Task mode (classification or regression).
        rf_model: The underlying Random Forest model.
        support_mask (np.ndarray): Boolean mask of selected features.
    """

    def __init__(
        self,
        n_features_to_select: Optional[int] = 10,
        threshold: Optional[float] = None,
        mode: str = "classification",
        n_estimators: int = 100,
        random_state: Optional[int] = None,
        name: Optional[str] = None,
    ):
        super().__init__(name)
        self.n_features_to_select = n_features_to_select
        self.threshold = threshold
        self.mode = mode
        self.n_estimators = n_estimators
        self.random_state = random_state

        # Choose Random Forest model based on mode
        if mode == "classification":
            self.rf_model = RandomForestClassifier(
                n_estimators=n_estimators, random_state=random_state
            )
        elif mode == "regression":
            self.rf_model = RandomForestRegressor(
                n_estimators=n_estimators, random_state=random_state
            )
        else:
            raise ValueError("Mode must be 'classification' or 'regression'")

        self.support_mask: Optional[np.ndarray] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestSelector":
        """
        Fit the Random Forest selector.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            Self for method chaining
        """
        start_time = time.time()

        # Validate target based on mode
        if self.mode == "classification" and not self._is_classification_target(y):
            raise ValueError(
                "RandomForestSelector in classification mode requires categorical target"
            )
        elif self.mode == "regression" and not self._is_regression_target(y):
            raise ValueError("RandomForestSelector in regression mode requires continuous target")

        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)

        # Fit the model
        self.rf_model.fit(X, y)

        # Get feature importance
        importances = self.rf_model.feature_importances_

        # Select features based on threshold or top k
        if self.threshold is not None:
            self.support_mask = importances >= self.threshold
        elif self.n_features_to_select is not None:
            # Select top k features
            indices = np.argsort(importances)[::-1][: self.n_features_to_select]
            self.support_mask = np.zeros(len(importances), dtype=bool)
            self.support_mask[indices] = True
        else:
            raise ValueError("Either threshold or n_features_to_select must be specified")

        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(X.columns) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["n_features_to_select"] = self.n_features_to_select
        self.metadata_["threshold"] = self.threshold
        self.metadata_["mode"] = self.mode
        self.metadata_["n_estimators"] = self.n_estimators
        self.metadata_["feature_importances"] = importances.tolist()

        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by selecting important features.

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
        features_added = []

        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "n_features_to_select": self.n_features_to_select,
                "threshold": self.threshold,
                "mode": self.mode,
                "n_estimators": self.n_estimators,
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "feature_importances": self.metadata_.get("feature_importances", []),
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

        if indices:
            return np.where(self.support_mask)[0].tolist()
        return self.support_mask

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names for transformation."""
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_feature_names_out")

        if input_features is None:
            input_features = self.feature_names_in_

        return [f for i, f in enumerate(input_features) if self.support_mask[i]]

    def get_feature_importances(self) -> Optional[np.ndarray]:
        """Get feature importances from Random Forest."""
        if not self.is_fitted:
            return None
        return np.array(self.metadata_.get("feature_importances", []))

    def _is_classification_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for classification."""
        return y.dtype in ["int64", "int32", "category", "object"] or y.nunique() <= 20

    def _is_regression_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for regression."""
        return y.dtype in ["float64", "float32"] or y.nunique() > 20
