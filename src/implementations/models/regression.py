"""
Regression model implementations for the feature selection system.

This module contains concrete implementations of regression models
that implement the BaseModel interface.
"""

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from src.interfaces.base import BaseModel


class LinearRegressionModel(BaseModel):
    """
    Linear regression model implementation.

    This model uses ordinary least squares linear regression for prediction.

    Parameters:
        fit_intercept (bool): Whether to fit an intercept term.
        normalize (bool): Whether to normalize the features before fitting.
        name (str, optional): Name for the model instance.

    Attributes:
        fit_intercept (bool): Whether intercept is fitted.
        normalize (bool): Whether features are normalized.
        model: The underlying sklearn LinearRegression model.
        scaler: StandardScaler for feature normalization.
        feature_names (List[str]): Names of input features.
    """

    def __init__(
        self, fit_intercept: bool = True, normalize: bool = False, name: Optional[str] = None
    ):
        super().__init__(name)
        self.fit_intercept = fit_intercept
        self.normalize = normalize

        self.model = LinearRegression(fit_intercept=fit_intercept)
        self.scaler = StandardScaler() if normalize else None
        self.feature_names: List[str] = []

        # Set model metadata
        self.metadata_["model_type"] = "regression"
        self.metadata_["algorithm"] = "linear_regression"
        self.metadata_["fit_intercept"] = fit_intercept
        self.metadata_["normalize"] = normalize

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LinearRegressionModel":
        """
        Fit the linear regression model.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            Self for method chaining
        """
        start_time = time.time()

        # Store feature names
        self.feature_names = list(X.columns)
        self.metadata_["feature_names"] = self.feature_names
        self.metadata_["n_features"] = X.shape[1]
        self.metadata_["n_samples"] = X.shape[0]

        # Prepare data
        X_processed = X.copy()
        if self.normalize and self.scaler is not None:
            X_processed = pd.DataFrame(
                self.scaler.fit_transform(X_processed), columns=X.columns, index=X.index
            )

        # Fit model
        self.model.fit(X_processed, y)

        # Store training metadata
        self.metadata_["coefficients"] = self.model.coef_.tolist()
        self.metadata_["intercept"] = self.model.intercept_
        self.metadata_["fit_time"] = time.time() - start_time

        # Calculate training metrics
        y_pred = self.model.predict(X_processed)
        self.metadata_["training_r2"] = r2_score(y, y_pred)
        self.metadata_["training_mse"] = mean_squared_error(y, y_pred)
        self.metadata_["training_mae"] = mean_absolute_error(y, y_pred)

        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions on new data.

        Args:
            X: Feature matrix

        Returns:
            Predictions
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        # Prepare data
        X_processed = X.copy()
        if self.normalize and self.scaler is not None:
            X_processed = pd.DataFrame(
                self.scaler.transform(X_processed), columns=X.columns, index=X.index
            )

        return self.model.predict(X_processed)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        Evaluate the model performance.

        Args:
            X: Feature matrix
            y: True target values

        Returns:
            Dictionary of evaluation metrics
        """
        y_pred = self.predict(X)

        return {
            "r2": r2_score(y, y_pred),
            "mse": mean_squared_error(y, y_pred),
            "rmse": np.sqrt(mean_squared_error(y, y_pred)),
            "mae": mean_absolute_error(y, y_pred),
            "explained_variance": r2_score(y, y_pred),
        }

    def get_feature_importance(self) -> pd.Series:
        """
        Get feature importance (coefficients).

        Returns:
            Series with feature importance values
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")

        return pd.Series(
            np.abs(self.model.coef_), index=self.feature_names, name="importance"
        ).sort_values(ascending=False)

    def get_coefficients(self) -> pd.Series:
        """
        Get model coefficients.

        Returns:
            Series with coefficient values
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting coefficients")

        return pd.Series(self.model.coef_, index=self.feature_names, name="coefficient")


class RidgeRegressionModel(BaseModel):
    """
    Ridge regression model with L2 regularization.

    Parameters:
        alpha (float): Regularization strength.
        fit_intercept (bool): Whether to fit an intercept term.
        normalize (bool): Whether to normalize the features before fitting.
        name (str, optional): Name for the model instance.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        normalize: bool = False,
        name: Optional[str] = None,
    ):
        super().__init__(name)
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.normalize = normalize

        self.model = Ridge(alpha=alpha, fit_intercept=fit_intercept)
        self.scaler = StandardScaler() if normalize else None
        self.feature_names: List[str] = []

        # Set model metadata
        self.metadata_["model_type"] = "regression"
        self.metadata_["algorithm"] = "ridge_regression"
        self.metadata_["alpha"] = alpha
        self.metadata_["fit_intercept"] = fit_intercept
        self.metadata_["normalize"] = normalize

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RidgeRegressionModel":
        """Fit the ridge regression model."""
        start_time = time.time()

        # Store feature names
        self.feature_names = list(X.columns)
        self.metadata_["feature_names"] = self.feature_names
        self.metadata_["n_features"] = X.shape[1]
        self.metadata_["n_samples"] = X.shape[0]

        # Prepare data
        X_processed = X.copy()
        if self.normalize and self.scaler is not None:
            X_processed = pd.DataFrame(
                self.scaler.fit_transform(X_processed), columns=X.columns, index=X.index
            )

        # Fit model
        self.model.fit(X_processed, y)

        # Store training metadata
        self.metadata_["coefficients"] = self.model.coef_.tolist()
        self.metadata_["intercept"] = self.model.intercept_
        self.metadata_["fit_time"] = time.time() - start_time

        # Calculate training metrics
        y_pred = self.model.predict(X_processed)
        self.metadata_["training_r2"] = r2_score(y, y_pred)
        self.metadata_["training_mse"] = mean_squared_error(y, y_pred)
        self.metadata_["training_mae"] = mean_absolute_error(y, y_pred)

        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions on new data."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        # Prepare data
        X_processed = X.copy()
        if self.normalize and self.scaler is not None:
            X_processed = pd.DataFrame(
                self.scaler.transform(X_processed), columns=X.columns, index=X.index
            )

        return self.model.predict(X_processed)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Evaluate the model performance."""
        y_pred = self.predict(X)

        return {
            "r2": r2_score(y, y_pred),
            "mse": mean_squared_error(y, y_pred),
            "rmse": np.sqrt(mean_squared_error(y, y_pred)),
            "mae": mean_absolute_error(y, y_pred),
            "explained_variance": r2_score(y, y_pred),
        }

    def get_feature_importance(self) -> pd.Series:
        """Get feature importance (absolute coefficients)."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")

        return pd.Series(
            np.abs(self.model.coef_), index=self.feature_names, name="importance"
        ).sort_values(ascending=False)

    def get_coefficients(self) -> pd.Series:
        """Get model coefficients."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting coefficients")

        return pd.Series(self.model.coef_, index=self.feature_names, name="coefficient")


class RandomForestRegressionModel(BaseModel):
    """
    Random Forest regression model.

    Parameters:
        n_estimators (int): Number of trees in the forest.
        max_depth (int, optional): Maximum depth of the trees.
        min_samples_split (int): Minimum samples required to split a node.
        min_samples_leaf (int): Minimum samples required at a leaf node.
        random_state (int, optional): Random state for reproducibility.
        name (str, optional): Name for the model instance.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: Optional[int] = None,
        name: Optional[str] = None,
    ):
        super().__init__(name)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        self.feature_names: List[str] = []

        # Set model metadata
        self.metadata_["model_type"] = "regression"
        self.metadata_["algorithm"] = "random_forest"
        self.metadata_["n_estimators"] = n_estimators
        self.metadata_["max_depth"] = max_depth
        self.metadata_["min_samples_split"] = min_samples_split
        self.metadata_["min_samples_leaf"] = min_samples_leaf
        self.metadata_["random_state"] = random_state

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestRegressionModel":
        """Fit the random forest model."""
        start_time = time.time()

        # Store feature names
        self.feature_names = list(X.columns)
        self.metadata_["feature_names"] = self.feature_names
        self.metadata_["n_features"] = X.shape[1]
        self.metadata_["n_samples"] = X.shape[0]

        # Fit model
        self.model.fit(X, y)

        # Store training metadata
        self.metadata_["feature_importances"] = self.model.feature_importances_.tolist()
        self.metadata_["fit_time"] = time.time() - start_time

        # Calculate training metrics
        y_pred = self.model.predict(X)
        self.metadata_["training_r2"] = r2_score(y, y_pred)
        self.metadata_["training_mse"] = mean_squared_error(y, y_pred)
        self.metadata_["training_mae"] = mean_absolute_error(y, y_pred)

        # Out-of-bag score if available
        if hasattr(self.model, "oob_score_"):
            self.metadata_["oob_score"] = self.model.oob_score_

        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions on new data."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        return self.model.predict(X)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Evaluate the model performance."""
        y_pred = self.predict(X)

        return {
            "r2": r2_score(y, y_pred),
            "mse": mean_squared_error(y, y_pred),
            "rmse": np.sqrt(mean_squared_error(y, y_pred)),
            "mae": mean_absolute_error(y, y_pred),
            "explained_variance": r2_score(y, y_pred),
        }

    def get_feature_importance(self) -> pd.Series:
        """Get feature importance from the random forest."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")

        return pd.Series(
            self.model.feature_importances_, index=self.feature_names, name="importance"
        ).sort_values(ascending=False)

    def cross_validate(self, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> Dict[str, float]:
        """
        Perform cross-validation.

        Args:
            X: Feature matrix
            y: Target vector
            cv: Number of cross-validation folds

        Returns:
            Dictionary with cross-validation results
        """
        scores = cross_val_score(self.model, X, y, cv=cv, scoring="r2")

        return {
            "cv_r2_mean": scores.mean(),
            "cv_r2_std": scores.std(),
            "cv_r2_scores": scores.tolist(),
        }
