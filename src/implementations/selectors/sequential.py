"""
Sequential feature selectors.

This module implements sequential feature selection algorithms that iteratively
add or remove features based on model performance.
"""

import time
from typing import Any, Callable, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import cross_val_score

from src.interfaces.base import BaseSelector, TransformationResult


class ForwardSelectionSelector(BaseSelector):
    """
    Forward Feature Selection selector.

    This selector starts with no features and iteratively adds features
    that improve the model performance the most.

    Parameters:
        estimator (BaseEstimator, optional): The base estimator to use for evaluation.
        n_features_to_select (int, optional): Number of features to select.
        scoring (str or callable, optional): Scoring method for evaluation.
        cv (int): Number of cross-validation folds.
        direction (str): Selection direction ('forward' only for this class).
        name (str, optional): Name for the selector instance.

    Attributes:
        estimator: The base estimator.
        n_features_to_select (int): Number of features to select.
        scoring: Scoring method.
        cv (int): Cross-validation folds.
        selected_features (List[str]): List of selected feature names.
        scores_history (List[float]): History of scores during selection.
    """

    def __init__(
        self,
        estimator: Optional[BaseEstimator] = None,
        n_features_to_select: Optional[int] = None,
        scoring: Optional[Union[str, Callable]] = None,
        cv: int = 5,
        name: Optional[str] = None,
    ):
        super().__init__(name)
        self.n_features_to_select = n_features_to_select
        self.scoring = scoring
        self.cv = cv

        # Use LogisticRegression as default estimator
        if estimator is None:
            estimator = LogisticRegression(max_iter=1000)
        self.estimator = estimator

        self.selected_features: List[str] = []
        self.scores_history: List[float] = []
        self.feature_scores: dict = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ForwardSelectionSelector":
        """
        Fit the forward selection selector.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            Self for method chaining
        """
        start_time = time.time()

        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)

        # Determine scoring method if not provided
        if self.scoring is None:
            if self._is_classification_target(y):
                self.scoring = "accuracy"
            else:
                self.scoring = "r2"

        # Determine number of features to select
        if self.n_features_to_select is None:
            self.n_features_to_select = min(10, X.shape[1])

        # Initialize
        available_features = list(X.columns)
        self.selected_features = []
        self.scores_history = []
        self.feature_scores = {}

        # Forward selection loop
        for step in range(min(self.n_features_to_select, len(available_features))):
            best_score = -np.inf
            best_feature = None

            # Try adding each remaining feature
            for feature in available_features:
                if feature not in self.selected_features:
                    # Create candidate feature set
                    candidate_features = self.selected_features + [feature]
                    X_candidate = X[candidate_features]

                    # Evaluate with cross-validation
                    try:
                        scores = cross_val_score(
                            clone(self.estimator), X_candidate, y, cv=self.cv, scoring=self.scoring
                        )
                        mean_score = scores.mean()

                        # Track feature score
                        self.feature_scores[feature] = mean_score

                        if mean_score > best_score:
                            best_score = mean_score
                            best_feature = feature
                    except Exception as e:
                        # Skip features that cause errors
                        self.feature_scores[feature] = -np.inf
                        continue

            # Add best feature if found
            if best_feature is not None:
                self.selected_features.append(best_feature)
                self.scores_history.append(best_score)
            else:
                break

        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = len(self.selected_features)
        self.metadata_["features_removed"] = [
            f for f in X.columns if f not in self.selected_features
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["n_features_to_select"] = self.n_features_to_select
        self.metadata_["scoring"] = self.scoring
        self.metadata_["cv"] = self.cv
        self.metadata_["scores_history"] = self.scores_history
        self.metadata_["feature_scores"] = self.feature_scores
        self.metadata_["selection_order"] = self.selected_features.copy()

        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by selecting the chosen features.

        Args:
            X: Feature matrix to transform

        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before transform")

        start_time = time.time()

        # Apply transformation
        available_features = [f for f in self.selected_features if f in X.columns]
        selected_data = X[available_features]

        # Calculate transformation time
        transformation_time = time.time() - start_time

        # Get removed and added features
        features_removed = [f for f in X.columns if f not in available_features]
        features_added = []

        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "n_features_to_select": self.n_features_to_select,
                "scoring": self.scoring,
                "cv": self.cv,
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "scores_history": self.scores_history,
                "feature_scores": self.feature_scores,
                "selection_order": self.selected_features,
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
        support_mask = np.array([f in self.selected_features for f in feature_names])

        if indices:
            return np.where(support_mask)[0].tolist()
        return support_mask

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names for transformation."""
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_feature_names_out")

        if input_features is None:
            input_features = self.feature_names_in_

        return [f for f in input_features if f in self.selected_features]

    def get_scores_history(self) -> List[float]:
        """Get the history of scores during selection."""
        if not self.is_fitted:
            return []
        return self.scores_history.copy()

    def get_feature_scores(self) -> dict:
        """Get scores for all evaluated features."""
        if not self.is_fitted:
            return {}
        return self.feature_scores.copy()

    def get_selection_order(self) -> List[str]:
        """Get the order in which features were selected."""
        if not self.is_fitted:
            return []
        return self.selected_features.copy()

    def _is_classification_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for classification."""
        return y.dtype in ["int64", "int32", "category", "object"] or y.nunique() <= 20


class BackwardEliminationSelector(BaseSelector):
    """
    Backward Feature Elimination selector.

    This selector starts with all features and iteratively removes features
    that hurt the model performance the least.

    Parameters:
        estimator (BaseEstimator, optional): The base estimator to use for evaluation.
        n_features_to_select (int, optional): Number of features to select.
        scoring (str or callable, optional): Scoring method for evaluation.
        cv (int): Number of cross-validation folds.
        name (str, optional): Name for the selector instance.

    Attributes:
        estimator: The base estimator.
        n_features_to_select (int): Number of features to select.
        scoring: Scoring method.
        cv (int): Cross-validation folds.
        selected_features (List[str]): List of selected feature names.
        scores_history (List[float]): History of scores during elimination.
    """

    def __init__(
        self,
        estimator: Optional[BaseEstimator] = None,
        n_features_to_select: Optional[int] = None,
        scoring: Optional[Union[str, Callable]] = None,
        cv: int = 5,
        name: Optional[str] = None,
    ):
        super().__init__(name)
        self.n_features_to_select = n_features_to_select
        self.scoring = scoring
        self.cv = cv

        # Use LogisticRegression as default estimator
        if estimator is None:
            estimator = LogisticRegression(max_iter=1000)
        self.estimator = estimator

        self.selected_features: List[str] = []
        self.scores_history: List[float] = []
        self.elimination_order: List[str] = []
        self.feature_scores: dict = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BackwardEliminationSelector":
        """
        Fit the backward elimination selector.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            Self for method chaining
        """
        start_time = time.time()

        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)

        # Determine scoring method if not provided
        if self.scoring is None:
            if self._is_classification_target(y):
                self.scoring = "accuracy"
            else:
                self.scoring = "r2"

        # Determine number of features to select
        if self.n_features_to_select is None:
            self.n_features_to_select = max(1, X.shape[1] // 2)

        # Initialize with all features
        self.selected_features = list(X.columns)
        self.scores_history = []
        self.elimination_order = []
        self.feature_scores = {}

        # Get initial score
        try:
            initial_scores = cross_val_score(
                clone(self.estimator), X, y, cv=self.cv, scoring=self.scoring
            )
            self.scores_history.append(initial_scores.mean())
        except Exception:
            self.scores_history.append(0.0)

        # Backward elimination loop
        while len(self.selected_features) > self.n_features_to_select:
            worst_score = np.inf
            worst_feature = None

            # Try removing each remaining feature
            for feature in self.selected_features:
                # Create candidate feature set (without this feature)
                candidate_features = [f for f in self.selected_features if f != feature]

                if len(candidate_features) == 0:
                    continue

                X_candidate = X[candidate_features]

                # Evaluate with cross-validation
                try:
                    scores = cross_val_score(
                        clone(self.estimator), X_candidate, y, cv=self.cv, scoring=self.scoring
                    )
                    mean_score = scores.mean()

                    # Track feature impact (lower score means removing this feature hurts more)
                    self.feature_scores[feature] = mean_score

                    # Find feature whose removal hurts performance least
                    if mean_score > worst_score:
                        worst_score = mean_score
                        worst_feature = feature
                except Exception as e:
                    # Skip features that cause errors
                    self.feature_scores[feature] = -np.inf
                    continue

            # Remove worst feature if found
            if worst_feature is not None:
                self.selected_features.remove(worst_feature)
                self.elimination_order.append(worst_feature)
                self.scores_history.append(worst_score)
            else:
                break

        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = len(self.selected_features)
        self.metadata_["features_removed"] = [
            f for f in X.columns if f not in self.selected_features
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["n_features_to_select"] = self.n_features_to_select
        self.metadata_["scoring"] = self.scoring
        self.metadata_["cv"] = self.cv
        self.metadata_["scores_history"] = self.scores_history
        self.metadata_["feature_scores"] = self.feature_scores
        self.metadata_["elimination_order"] = self.elimination_order

        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by selecting the remaining features.

        Args:
            X: Feature matrix to transform

        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before transform")

        start_time = time.time()

        # Apply transformation
        available_features = [f for f in self.selected_features if f in X.columns]
        selected_data = X[available_features]

        # Calculate transformation time
        transformation_time = time.time() - start_time

        # Get removed and added features
        features_removed = [f for f in X.columns if f not in available_features]
        features_added = []

        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "n_features_to_select": self.n_features_to_select,
                "scoring": self.scoring,
                "cv": self.cv,
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "scores_history": self.scores_history,
                "feature_scores": self.feature_scores,
                "elimination_order": self.elimination_order,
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
        support_mask = np.array([f in self.selected_features for f in feature_names])

        if indices:
            return np.where(support_mask)[0].tolist()
        return support_mask

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names for transformation."""
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_feature_names_out")

        if input_features is None:
            input_features = self.feature_names_in_

        return [f for f in input_features if f in self.selected_features]

    def get_scores_history(self) -> List[float]:
        """Get the history of scores during elimination."""
        if not self.is_fitted:
            return []
        return self.scores_history.copy()

    def get_feature_scores(self) -> dict:
        """Get scores for all evaluated features."""
        if not self.is_fitted:
            return {}
        return self.feature_scores.copy()

    def get_elimination_order(self) -> List[str]:
        """Get the order in which features were eliminated."""
        if not self.is_fitted:
            return []
        return self.elimination_order.copy()

    def _is_classification_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for classification."""
        return y.dtype in ["int64", "int32", "category", "object"] or y.nunique() <= 20


class StepwiseSelector(BaseSelector):
    """
    Stepwise Feature Selection selector.

    This selector combines forward selection and backward elimination,
    allowing features to be added and removed in each step.

    Parameters:
        estimator (BaseEstimator, optional): The base estimator to use for evaluation.
        n_features_to_select (int, optional): Number of features to select.
        scoring (str or callable, optional): Scoring method for evaluation.
        cv (int): Number of cross-validation folds.
        forward_threshold (float): Threshold for adding features.
        backward_threshold (float): Threshold for removing features.
        max_iter (int): Maximum number of iterations.
        name (str, optional): Name for the selector instance.
    """

    def __init__(
        self,
        estimator: Optional[BaseEstimator] = None,
        n_features_to_select: Optional[int] = None,
        scoring: Optional[Union[str, Callable]] = None,
        cv: int = 5,
        forward_threshold: float = 0.01,
        backward_threshold: float = 0.01,
        max_iter: int = 100,
        name: Optional[str] = None,
    ):
        super().__init__(name)
        self.n_features_to_select = n_features_to_select
        self.scoring = scoring
        self.cv = cv
        self.forward_threshold = forward_threshold
        self.backward_threshold = backward_threshold
        self.max_iter = max_iter

        # Use LogisticRegression as default estimator
        if estimator is None:
            estimator = LogisticRegression(max_iter=1000)
        self.estimator = estimator

        self.selected_features: List[str] = []
        self.scores_history: List[float] = []
        self.iteration_history: List[dict] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "StepwiseSelector":
        """
        Fit the stepwise selector.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            Self for method chaining
        """
        start_time = time.time()

        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)

        # Determine scoring method if not provided
        if self.scoring is None:
            if self._is_classification_target(y):
                self.scoring = "accuracy"
            else:
                self.scoring = "r2"

        # Determine number of features to select
        if self.n_features_to_select is None:
            self.n_features_to_select = min(10, X.shape[1])

        # Initialize
        self.selected_features = []
        self.scores_history = []
        self.iteration_history = []
        current_score = 0.0

        # Stepwise selection loop
        for iteration in range(self.max_iter):
            changed = False
            iteration_info = {"iteration": iteration, "actions": []}

            # Forward step: try adding features
            if len(self.selected_features) < self.n_features_to_select:
                best_add_score = current_score
                best_add_feature = None

                available_features = [f for f in X.columns if f not in self.selected_features]

                for feature in available_features:
                    candidate_features = self.selected_features + [feature]
                    X_candidate = X[candidate_features]

                    try:
                        scores = cross_val_score(
                            clone(self.estimator), X_candidate, y, cv=self.cv, scoring=self.scoring
                        )
                        mean_score = scores.mean()

                        if mean_score > best_add_score + self.forward_threshold:
                            best_add_score = mean_score
                            best_add_feature = feature
                    except Exception:
                        continue

                # Add best feature if improvement is significant
                if best_add_feature is not None:
                    self.selected_features.append(best_add_feature)
                    current_score = best_add_score
                    changed = True
                    iteration_info["actions"].append(f"Added: {best_add_feature}")

            # Backward step: try removing features
            if len(self.selected_features) > 1:
                best_remove_score = current_score
                best_remove_feature = None

                for feature in self.selected_features:
                    candidate_features = [f for f in self.selected_features if f != feature]
                    X_candidate = X[candidate_features]

                    try:
                        scores = cross_val_score(
                            clone(self.estimator), X_candidate, y, cv=self.cv, scoring=self.scoring
                        )
                        mean_score = scores.mean()

                        # Remove if performance doesn't decrease significantly
                        if mean_score >= current_score - self.backward_threshold:
                            if mean_score > best_remove_score:
                                best_remove_score = mean_score
                                best_remove_feature = feature
                    except Exception:
                        continue

                # Remove feature if it doesn't hurt performance
                if best_remove_feature is not None:
                    self.selected_features.remove(best_remove_feature)
                    current_score = best_remove_score
                    changed = True
                    iteration_info["actions"].append(f"Removed: {best_remove_feature}")

            # Record iteration
            self.scores_history.append(current_score)
            iteration_info["score"] = current_score
            iteration_info["n_features"] = len(self.selected_features)
            self.iteration_history.append(iteration_info)

            # Stop if no changes or target reached
            if not changed or len(self.selected_features) == self.n_features_to_select:
                break

        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = len(self.selected_features)
        self.metadata_["features_removed"] = [
            f for f in X.columns if f not in self.selected_features
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["n_features_to_select"] = self.n_features_to_select
        self.metadata_["scoring"] = self.scoring
        self.metadata_["cv"] = self.cv
        self.metadata_["forward_threshold"] = self.forward_threshold
        self.metadata_["backward_threshold"] = self.backward_threshold
        self.metadata_["max_iter"] = self.max_iter
        self.metadata_["scores_history"] = self.scores_history
        self.metadata_["iteration_history"] = self.iteration_history
        self.metadata_["final_score"] = current_score

        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by selecting the chosen features.

        Args:
            X: Feature matrix to transform

        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before transform")

        start_time = time.time()

        # Apply transformation
        available_features = [f for f in self.selected_features if f in X.columns]
        selected_data = X[available_features]

        # Calculate transformation time
        transformation_time = time.time() - start_time

        # Get removed and added features
        features_removed = [f for f in X.columns if f not in available_features]
        features_added = []

        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "n_features_to_select": self.n_features_to_select,
                "scoring": self.scoring,
                "cv": self.cv,
                "forward_threshold": self.forward_threshold,
                "backward_threshold": self.backward_threshold,
                "max_iter": self.max_iter,
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "scores_history": self.scores_history,
                "iteration_history": self.iteration_history,
                "final_score": self.metadata_.get("final_score", 0.0),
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
        support_mask = np.array([f in self.selected_features for f in feature_names])

        if indices:
            return np.where(support_mask)[0].tolist()
        return support_mask

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names for transformation."""
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_feature_names_out")

        if input_features is None:
            input_features = self.feature_names_in_

        return [f for f in input_features if f in self.selected_features]

    def get_scores_history(self) -> List[float]:
        """Get the history of scores during stepwise selection."""
        if not self.is_fitted:
            return []
        return self.scores_history.copy()

    def get_iteration_history(self) -> List[dict]:
        """Get detailed history of each iteration."""
        if not self.is_fitted:
            return []
        return self.iteration_history.copy()

    def _is_classification_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for classification."""
        return y.dtype in ["int64", "int32", "category", "object"] or y.nunique() <= 20
