"""
Statistical feature selectors.

This module implements selectors that use statistical tests to select features.
"""

import time
from typing import Callable, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    SelectKBest,
    SelectPercentile,
    chi2,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression,
)

from src.interfaces.base import BaseSelector, TransformationResult


class ANOVASelector(BaseSelector):
    """
    Selects features using ANOVA F-test.

    This selector uses the ANOVA F-test to select the k best features
    for classification or regression tasks.

    Parameters:
        k (int): Number of top features to select.
        mode (str): 'classification' or 'regression' to determine the score function.
        name (str, optional): Name for the selector instance.

    Attributes:
        k (int): Number of features to select.
        mode (str): Task mode (classification or regression).
        selector (SelectKBest): The underlying sklearn selector.
        support_mask (np.ndarray): Boolean mask of selected features.
    """

    def __init__(self, k: int = 10, mode: str = "classification", name: Optional[str] = None):
        super().__init__(name)
        self.k = k
        self.mode = mode

        # Choose score function based on mode
        if mode == "classification":
            score_func = f_classif
        elif mode == "regression":
            score_func = f_regression
        else:
            raise ValueError("Mode must be 'classification' or 'regression'")

        self.selector = SelectKBest(score_func=score_func, k=k)
        self.support_mask: Optional[np.ndarray] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ANOVASelector":
        """
        Fit the ANOVA selector.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            Self for method chaining
        """
        start_time = time.time()

        # Validate target based on mode
        if self.mode == "classification" and not self._is_classification_target(y):
            raise ValueError("ANOVASelector in classification mode requires categorical target")
        elif self.mode == "regression" and not self._is_regression_target(y):
            raise ValueError("ANOVASelector in regression mode requires continuous target")

        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)

        # Fit the selector
        self.selector.fit(X, y)
        self.support_mask = self.selector.get_support()

        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(X.columns) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["k"] = self.k
        self.metadata_["mode"] = self.mode

        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by selecting top k features.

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
                "k": self.k,
                "mode": self.mode,
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "f_scores": (
                    self.selector.scores_.tolist() if hasattr(self.selector, "scores_") else None
                ),
                "p_values": (
                    self.selector.pvalues_.tolist() if hasattr(self.selector, "pvalues_") else None
                ),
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

    def get_scores(self) -> Optional[np.ndarray]:
        """Get F-scores for all features."""
        if not self.is_fitted:
            return None
        return getattr(self.selector, "scores_", None)

    def get_pvalues(self) -> Optional[np.ndarray]:
        """Get p-values for all features."""
        if not self.is_fitted:
            return None
        return getattr(self.selector, "pvalues_", None)

    def _is_classification_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for classification."""
        return y.dtype in ["int64", "int32", "category", "object"] or y.nunique() <= 20

    def _is_regression_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for regression."""
        return y.dtype in ["float64", "float32"] or y.nunique() > 20


class MutualInfoSelector(BaseSelector):
    """
    Selects features using mutual information.

    This selector uses mutual information to select the k best features
    for classification or regression tasks.

    Parameters:
        k (int): Number of top features to select.
        mode (str): 'classification' or 'regression' to determine the score function.
        random_state (int, optional): Random state for reproducibility.
        name (str, optional): Name for the selector instance.
    """

    def __init__(
        self,
        k: int = 10,
        mode: str = "classification",
        random_state: Optional[int] = None,
        name: Optional[str] = None,
    ):
        super().__init__(name)
        self.k = k
        self.mode = mode
        self.random_state = random_state

        # Choose score function based on mode
        if mode == "classification":
            score_func = lambda X, y: mutual_info_classif(X, y, random_state=random_state)
        elif mode == "regression":
            score_func = lambda X, y: mutual_info_regression(X, y, random_state=random_state)
        else:
            raise ValueError("Mode must be 'classification' or 'regression'")

        self.selector = SelectKBest(score_func=score_func, k=k)
        self.support_mask: Optional[np.ndarray] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "MutualInfoSelector":
        """Fit the mutual information selector."""
        start_time = time.time()

        # Validate target based on mode
        if self.mode == "classification" and not self._is_classification_target(y):
            raise ValueError(
                "MutualInfoSelector in classification mode requires categorical target"
            )
        elif self.mode == "regression" and not self._is_regression_target(y):
            raise ValueError("MutualInfoSelector in regression mode requires continuous target")

        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)

        # Fit the selector
        self.selector.fit(X, y)
        self.support_mask = self.selector.get_support()

        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(X.columns) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["k"] = self.k
        self.metadata_["mode"] = self.mode

        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """Transform the data by selecting top k features."""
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
                "k": self.k,
                "mode": self.mode,
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "mi_scores": (
                    self.selector.scores_.tolist() if hasattr(self.selector, "scores_") else None
                ),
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

    def get_scores(self) -> Optional[np.ndarray]:
        """Get mutual information scores for all features."""
        if not self.is_fitted:
            return None
        return getattr(self.selector, "scores_", None)

    def _is_classification_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for classification."""
        return y.dtype in ["int64", "int32", "category", "object"] or y.nunique() <= 20

    def _is_regression_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for regression."""
        return y.dtype in ["float64", "float32"] or y.nunique() > 20


class SelectPercentileSelector(BaseSelector):
    """
    Selects top percentile of features using a scoring function.

    This selector selects features based on percentile of the highest scores.

    Parameters:
        percentile (float): Percentile of features to select (0-100).
        score_func (callable): Function to score features.
        mode (str): 'classification' or 'regression' to determine default score function.
        name (str, optional): Name for the selector instance.
    """

    def __init__(
        self,
        percentile: float = 10,
        score_func: Optional[Callable] = None,
        mode: str = "classification",
        name: Optional[str] = None,
    ):
        super().__init__(name)
        self.percentile = percentile
        self.mode = mode

        # Choose score function based on mode if not provided
        if score_func is None:
            if mode == "classification":
                score_func = f_classif
            elif mode == "regression":
                score_func = f_regression
            else:
                raise ValueError("Mode must be 'classification' or 'regression'")

        self.score_func = score_func
        self.selector = SelectPercentile(score_func=score_func, percentile=percentile)
        self.support_mask: Optional[np.ndarray] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SelectPercentileSelector":
        """Fit the percentile selector."""
        start_time = time.time()

        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)

        # Fit the selector
        self.selector.fit(X, y)
        self.support_mask = self.selector.get_support()

        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(X.columns) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["percentile"] = self.percentile
        self.metadata_["mode"] = self.mode

        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """Transform the data by selecting top percentile of features."""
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
                "percentile": self.percentile,
                "mode": self.mode,
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "scores": (
                    self.selector.scores_.tolist() if hasattr(self.selector, "scores_") else None
                ),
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

    def get_scores(self) -> Optional[np.ndarray]:
        """Get scores for all features."""
        if not self.is_fitted:
            return None
        return getattr(self.selector, "scores_", None)


class ChiSquareSelector(BaseSelector):
    """
    Selects features using Chi-square test for categorical features.
    
    Chi-square test measures the dependence between features and the target.
    Works best when features and target are categorical or can be discretized.
    Note: Requires non-negative feature values.
    
    Parameters:
        k (int): Number of top features to select. If 'all', select all features.
        name (str, optional): Name for the selector instance.
    
    Attributes:
        k (int or str): Number of features to select.
        selector (SelectKBest): The underlying sklearn selector.
        support_mask (np.ndarray): Boolean mask of selected features.
        scores_ (np.ndarray): Chi-square scores for each feature.
        p_values_ (np.ndarray): P-values for each feature.
    
    Example:
        >>> selector = ChiSquareSelector(k=20)
        >>> result = selector.fit_transform(X, y)
        >>> print(f"Selected {result.data.shape[1]} features")
    """
    
    def __init__(self, k: Union[int, str] = 10, name: Optional[str] = None):
        super().__init__(name)
        self.k = k
        self.selector = SelectKBest(score_func=chi2, k=k)
        self.support_mask: Optional[np.ndarray] = None
        self.scores_: Optional[np.ndarray] = None
        self.p_values_: Optional[np.ndarray] = None
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ChiSquareSelector":
        """
        Fit the Chi-square selector.
        
        Args:
            X: Feature matrix (must be non-negative)
            y: Target vector (categorical)
        
        Returns:
            Self for method chaining
        """
        start_time = time.time()
        
        # Validate that X is non-negative (required for chi2)
        if (X < 0).any().any():
            raise ValueError(
                "Chi-square test requires non-negative features. "
                "Consider using MinMaxScaler or adding a constant to make features non-negative."
            )
        
        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)
        
        # Fit the selector
        self.selector.fit(X, y)
        self.support_mask = self.selector.get_support()
        self.scores_ = self.selector.scores_
        self.p_values_ = self.selector.pvalues_
        
        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(X.columns) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["k"] = self.k
        self.metadata_["method"] = "chi_square"
        
        self.is_fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by selecting features based on Chi-square scores.
        
        Args:
            X: Feature matrix to transform
        
        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("ChiSquareSelector must be fitted before transform")
        
        start_time = time.time()
        
        # Select features
        selected_data = X.loc[:, self.support_mask]
        
        # Get removed features
        features_removed = [col for i, col in enumerate(X.columns) if not self.support_mask[i]]
        
        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "k": self.k,
                "method": "chi_square",
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "chi2_scores": self.scores_.tolist() if self.scores_ is not None else None,
                "p_values": self.p_values_.tolist() if self.p_values_ is not None else None,
            },
            features_removed=features_removed,
            features_added=[],
            transformation_time=time.time() - start_time,
        )
        
        return result
    
    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """Get mask or indices of selected features."""
        if not self.is_fitted:
            raise ValueError("ChiSquareSelector must be fitted before get_support")
        
        if indices:
            return np.where(self.support_mask)[0].tolist()
        return self.support_mask
    
    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names."""
        if not self.is_fitted:
            raise ValueError("ChiSquareSelector must be fitted before get_feature_names_out")
        
        features = input_features or self.feature_names_in_
        return [f for i, f in enumerate(features) if self.support_mask[i]]
    
    def get_scores(self) -> Optional[np.ndarray]:
        """Get Chi-square scores for all features."""
        return self.scores_


class InformationGainSelector(BaseSelector):
    """
    Selects features using Information Gain (mutual information).
    
    Information gain measures the reduction in entropy (uncertainty) about the target
    when we know the feature value. Higher information gain indicates more informative features.
    
    This is essentially a wrapper around mutual information with clearer naming
    for users familiar with decision tree terminology.
    
    Parameters:
        k (int): Number of top features to select.
        mode (str): 'classification' or 'regression'.
        random_state (int, optional): Random state for reproducibility.
        name (str, optional): Name for the selector instance.
    
    Attributes:
        k (int): Number of features to select.
        mode (str): Task mode.
        selector (SelectKBest): The underlying sklearn selector.
        support_mask (np.ndarray): Boolean mask of selected features.
        scores_ (np.ndarray): Information gain scores for each feature.
    
    Example:
        >>> selector = InformationGainSelector(k=30, mode="classification")
        >>> result = selector.fit_transform(X, y)
        >>> print(f"Top features by information gain: {result.data.columns.tolist()}")
    """
    
    def __init__(
        self,
        k: int = 10,
        mode: str = "classification",
        random_state: Optional[int] = None,
        name: Optional[str] = None
    ):
        super().__init__(name)
        self.k = k
        self.mode = mode
        self.random_state = random_state
        
        # Choose score function based on mode
        if mode == "classification":
            score_func = lambda X, y: mutual_info_classif(X, y, random_state=random_state)
        elif mode == "regression":
            score_func = lambda X, y: mutual_info_regression(X, y, random_state=random_state)
        else:
            raise ValueError("Mode must be 'classification' or 'regression'")
        
        self.selector = SelectKBest(score_func=score_func, k=k)
        self.support_mask: Optional[np.ndarray] = None
        self.scores_: Optional[np.ndarray] = None
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "InformationGainSelector":
        """
        Fit the Information Gain selector.
        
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
        self.selector.fit(X, y)
        self.support_mask = self.selector.get_support()
        self.scores_ = self.selector.scores_
        
        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(X.columns) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["k"] = self.k
        self.metadata_["mode"] = self.mode
        self.metadata_["method"] = "information_gain"
        
        self.is_fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by selecting features based on information gain.
        
        Args:
            X: Feature matrix to transform
        
        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("InformationGainSelector must be fitted before transform")
        
        start_time = time.time()
        
        # Select features
        selected_data = X.loc[:, self.support_mask]
        
        # Get removed features
        features_removed = [col for i, col in enumerate(X.columns) if not self.support_mask[i]]
        
        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "k": self.k,
                "mode": self.mode,
                "method": "information_gain",
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "information_gain_scores": self.scores_.tolist() if self.scores_ is not None else None,
            },
            features_removed=features_removed,
            features_added=[],
            transformation_time=time.time() - start_time,
        )
        
        return result
    
    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """Get mask or indices of selected features."""
        if not self.is_fitted:
            raise ValueError("InformationGainSelector must be fitted before get_support")
        
        if indices:
            return np.where(self.support_mask)[0].tolist()
        return self.support_mask
    
    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names."""
        if not self.is_fitted:
            raise ValueError("InformationGainSelector must be fitted before get_feature_names_out")
        
        features = input_features or self.feature_names_in_
        return [f for i, f in enumerate(features) if self.support_mask[i]]
    
    def get_scores(self) -> Optional[np.ndarray]:
        """Get information gain scores for all features."""
        return self.scores_


class ReliefFSelector(BaseSelector):
    """
    Selects features using the ReliefF algorithm.
    
    ReliefF is a feature weighting algorithm that evaluates features based on their
    ability to distinguish between nearby instances of the same and different classes.
    It's particularly effective for problems with strong feature interactions.
    
    Note: This implementation uses a simplified version suitable for both
    classification and regression tasks.
    
    Parameters:
        k (int): Number of top features to select.
        n_neighbors (int): Number of neighbors to consider. Default is 10.
        n_samples (int): Number of samples to use for scoring. If None, use all samples.
        random_state (int, optional): Random state for reproducibility.
        name (str, optional): Name for the selector instance.
    
    Attributes:
        k (int): Number of features to select.
        n_neighbors (int): Number of neighbors used.
        scores_ (np.ndarray): ReliefF scores for each feature.
        support_mask (np.ndarray): Boolean mask of selected features.
    
    Example:
        >>> selector = ReliefFSelector(k=25, n_neighbors=10)
        >>> result = selector.fit_transform(X, y)
        >>> scores = selector.get_scores()
    """
    
    def __init__(
        self,
        k: int = 10,
        n_neighbors: int = 10,
        n_samples: Optional[int] = None,
        random_state: Optional[int] = None,
        name: Optional[str] = None
    ):
        super().__init__(name)
        self.k = k
        self.n_neighbors = n_neighbors
        self.n_samples = n_samples
        self.random_state = random_state
        self.support_mask: Optional[np.ndarray] = None
        self.scores_: Optional[np.ndarray] = None
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ReliefFSelector":
        """
        Fit the ReliefF selector.
        
        Args:
            X: Feature matrix
            y: Target vector
        
        Returns:
            Self for method chaining
        """
        start_time = time.time()
        
        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)
        
        # Calculate ReliefF scores
        self.scores_ = self._calculate_relieff_scores(X.values, y.values)
        
        # Select top k features
        if self.k == "all" or self.k >= len(self.scores_):
            self.support_mask = np.ones(len(self.scores_), dtype=bool)
        else:
            top_k_indices = np.argsort(self.scores_)[-self.k:]
            self.support_mask = np.zeros(len(self.scores_), dtype=bool)
            self.support_mask[top_k_indices] = True
        
        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(X.columns) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["k"] = self.k
        self.metadata_["n_neighbors"] = self.n_neighbors
        self.metadata_["method"] = "relieff"
        
        self.is_fitted = True
        return self
    
    def _calculate_relieff_scores(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Calculate ReliefF scores for all features.
        
        This is a simplified implementation that works for both classification
        and regression tasks.
        
        Args:
            X: Feature matrix (numpy array)
            y: Target vector (numpy array)
        
        Returns:
            Array of ReliefF scores for each feature
        """
        from sklearn.neighbors import NearestNeighbors
        from sklearn.preprocessing import StandardScaler
        
        n_samples, n_features = X.shape
        
        # Determine number of samples to use
        if self.n_samples is None or self.n_samples > n_samples:
            sample_size = n_samples
        else:
            sample_size = self.n_samples
        
        # Sample instances if needed
        if sample_size < n_samples:
            rng = np.random.RandomState(self.random_state)
            sample_indices = rng.choice(n_samples, size=sample_size, replace=False)
            X_sample = X[sample_indices]
            y_sample = y[sample_indices]
        else:
            X_sample = X
            y_sample = y
            sample_indices = np.arange(n_samples)
        
        # Standardize features for distance calculation
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_sample)
        
        # Find nearest neighbors
        knn = NearestNeighbors(n_neighbors=self.n_neighbors + 1)  # +1 because includes self
        knn.fit(X_scaled)
        distances, indices = knn.kneighbors(X_scaled)
        
        # Initialize feature weights
        weights = np.zeros(n_features)
        
        # For each sampled instance
        for i in range(len(X_sample)):
            # Get neighbors (excluding self)
            neighbor_indices = indices[i, 1:]
            
            # Determine if neighbors are from same or different class
            if np.unique(y_sample).size > 10:  # Treat as regression
                # For regression: weight by target difference
                target_diffs = np.abs(y_sample[neighbor_indices] - y_sample[i])
                target_diffs_normalized = target_diffs / (np.max(target_diffs) + 1e-10)
            else:  # Treat as classification
                # For classification: binary same/different class
                target_diffs_normalized = (y_sample[neighbor_indices] != y_sample[i]).astype(float)
            
            # Update weights for each feature
            for j in range(n_features):
                feature_diffs = np.abs(X_sample[neighbor_indices, j] - X_sample[i, j])
                feature_diffs_normalized = feature_diffs / (np.max(feature_diffs) + 1e-10)
                
                # ReliefF: reward features that separate different classes,
                # penalize features that separate same class
                weights[j] += np.mean(feature_diffs_normalized * target_diffs_normalized)
        
        # Normalize weights
        weights = weights / len(X_sample)
        
        # Handle any NaN or inf values
        weights = np.nan_to_num(weights, nan=0.0, posinf=1.0, neginf=0.0)
        
        return weights
    
    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by selecting features based on ReliefF scores.
        
        Args:
            X: Feature matrix to transform
        
        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("ReliefFSelector must be fitted before transform")
        
        start_time = time.time()
        
        # Select features
        selected_data = X.loc[:, self.support_mask]
        
        # Get removed features
        features_removed = [col for i, col in enumerate(X.columns) if not self.support_mask[i]]
        
        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "k": self.k,
                "n_neighbors": self.n_neighbors,
                "method": "relieff",
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "relieff_scores": self.scores_.tolist() if self.scores_ is not None else None,
            },
            features_removed=features_removed,
            features_added=[],
            transformation_time=time.time() - start_time,
        )
        
        return result
    
    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """Get mask or indices of selected features."""
        if not self.is_fitted:
            raise ValueError("ReliefFSelector must be fitted before get_support")
        
        if indices:
            return np.where(self.support_mask)[0].tolist()
        return self.support_mask
    
    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names."""
        if not self.is_fitted:
            raise ValueError("ReliefFSelector must be fitted before get_feature_names_out")
        
        features = input_features or self.feature_names_in_
        return [f for i, f in enumerate(features) if self.support_mask[i]]
    
    def get_scores(self) -> Optional[np.ndarray]:
        """Get ReliefF scores for all features."""
        return self.scores_
