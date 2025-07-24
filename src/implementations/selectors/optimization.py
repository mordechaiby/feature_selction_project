"""
Optimization-based feature selectors.

This module implements feature selectors that use optimization algorithms
to find optimal feature subsets. These methods are memory-efficient and
suitable for large datasets.
"""

import time
from typing import List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge

from src.interfaces.base import BaseSelector, TransformationResult


class SimulatedAnnealingSelector(BaseSelector):
    """
    Selects features using Simulated Annealing optimization.
    
    Simulated Annealing is a probabilistic optimization algorithm that explores
    the feature space by accepting both improving and (occasionally) worsening
    solutions to escape local optima. It's memory-efficient as it only maintains
    the current solution and the best solution found.
    
    Parameters:
        n_features_to_select (int): Target number of features to select.
        max_iterations (int): Maximum number of iterations. Default is 100.
        initial_temp (float): Initial temperature for annealing. Default is 1.0.
        cooling_rate (float): Rate at which temperature decreases (0-1). Default is 0.95.
        cv (int): Number of cross-validation folds for scoring. Default is 3.
        random_state (int, optional): Random state for reproducibility.
        scoring (str): Scoring metric ('accuracy' for classification, 'r2' for regression).
        name (str, optional): Name for the selector instance.
    
    Attributes:
        n_features_to_select (int): Target number of features.
        support_mask (np.ndarray): Boolean mask of selected features.
        best_score_ (float): Best cross-validation score achieved.
        scores_history_ (list): History of scores during optimization.
    
    Example:
        >>> selector = SimulatedAnnealingSelector(
        ...     n_features_to_select=15,
        ...     max_iterations=50,
        ...     random_state=42
        ... )
        >>> result = selector.fit_transform(X, y)
        >>> print(f"Best CV score: {selector.best_score_:.3f}")
    """
    
    def __init__(
        self,
        n_features_to_select: int = 10,
        max_iterations: int = 100,
        initial_temp: float = 1.0,
        cooling_rate: float = 0.95,
        cv: int = 3,
        random_state: Optional[int] = None,
        scoring: str = "accuracy",
        name: Optional[str] = None
    ):
        super().__init__(name)
        self.n_features_to_select = n_features_to_select
        self.max_iterations = max_iterations
        self.initial_temp = initial_temp
        self.cooling_rate = cooling_rate
        self.cv = cv
        self.random_state = random_state
        self.scoring = scoring
        self.support_mask: Optional[np.ndarray] = None
        self.best_score_: Optional[float] = None
        self.scores_history_: List[float] = []
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "SimulatedAnnealingSelector":
        """
        Fit the Simulated Annealing selector.
        
        Args:
            X: Feature matrix
            y: Target vector
        
        Returns:
            Self for method chaining
        """
        start_time = time.time()
        
        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)
        n_features = X.shape[1]
        
        # Limit n_features_to_select if it exceeds available features
        n_to_select = min(self.n_features_to_select, n_features)
        
        # Initialize random state
        rng = np.random.RandomState(self.random_state)
        
        # Create initial solution: randomly select features
        current_solution = np.zeros(n_features, dtype=bool)
        selected_indices = rng.choice(n_features, size=n_to_select, replace=False)
        current_solution[selected_indices] = True
        
        # Score initial solution
        current_score = self._evaluate_solution(X, y, current_solution)
        
        # Initialize best solution
        best_solution = current_solution.copy()
        best_score = current_score
        
        # Simulated Annealing
        temperature = self.initial_temp
        self.scores_history_ = [current_score]
        
        for iteration in range(self.max_iterations):
            # Generate neighbor solution by flipping one feature
            neighbor_solution = self._generate_neighbor(
                current_solution, n_to_select, rng
            )
            
            # Evaluate neighbor
            neighbor_score = self._evaluate_solution(X, y, neighbor_solution)
            self.scores_history_.append(neighbor_score)
            
            # Calculate acceptance probability
            score_diff = neighbor_score - current_score
            if score_diff > 0:
                # Accept improving solution
                accept = True
            else:
                # Accept worsening solution with probability based on temperature
                accept_prob = np.exp(score_diff / (temperature + 1e-10))
                accept = rng.rand() < accept_prob
            
            if accept:
                current_solution = neighbor_solution
                current_score = neighbor_score
                
                # Update best solution if needed
                if current_score > best_score:
                    best_solution = current_solution.copy()
                    best_score = current_score
            
            # Cool down
            temperature *= self.cooling_rate
            
            # Early stopping if temperature is very low
            if temperature < 1e-6:
                break
        
        # Store results
        self.support_mask = best_solution
        self.best_score_ = best_score
        
        # Store metadata
        self.metadata_["n_features_in"] = n_features
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(X.columns) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["n_features_to_select"] = n_to_select
        self.metadata_["best_score"] = best_score
        self.metadata_["n_iterations"] = len(self.scores_history_)
        self.metadata_["method"] = "simulated_annealing"
        
        self.is_fitted = True
        return self
    
    def _is_classification_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for classification."""
        return y.dtype in ["int64", "int32", "category", "object"] or y.nunique() <= 20
    
    def _is_regression_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for regression."""
        return y.dtype in ["float64", "float32"] or y.nunique() > 20
    
    def _evaluate_solution(
        self, X: pd.DataFrame, y: pd.Series, feature_mask: np.ndarray
    ) -> float:
        """
        Evaluate a feature subset using cross-validation.
        
        Args:
            X: Feature matrix
            y: Target vector
            feature_mask: Boolean mask of features to evaluate
        
        Returns:
            Cross-validation score
        """
        # Handle case where no features are selected
        if not feature_mask.any():
            return 0.0
        
        # Select features
        X_subset = X.iloc[:, feature_mask]
        
        # Choose model based on task type
        if self._is_classification_target(y):
            model = LogisticRegression(max_iter=100, random_state=self.random_state)
        else:
            model = Ridge(random_state=self.random_state)
        
        # Evaluate with cross-validation
        try:
            scores = cross_val_score(
                model, X_subset, y, cv=self.cv, scoring=self.scoring, n_jobs=1
            )
            return scores.mean()
        except Exception:
            # Return poor score if evaluation fails
            return 0.0
    
    def _generate_neighbor(
        self,
        current_solution: np.ndarray,
        target_n_features: int,
        rng: np.random.RandomState
    ) -> np.ndarray:
        """
        Generate a neighboring solution by swapping one feature.
        
        Args:
            current_solution: Current feature mask
            target_n_features: Target number of features
            rng: Random number generator
        
        Returns:
            New feature mask (neighbor solution)
        """
        neighbor = current_solution.copy()
        
        # Get indices of selected and unselected features
        selected_indices = np.where(neighbor)[0]
        unselected_indices = np.where(~neighbor)[0]
        
        if len(unselected_indices) == 0 or len(selected_indices) == 0:
            return neighbor
        
        # Swap one feature: remove one selected, add one unselected
        remove_idx = rng.choice(selected_indices)
        add_idx = rng.choice(unselected_indices)
        
        neighbor[remove_idx] = False
        neighbor[add_idx] = True
        
        return neighbor
    
    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by selecting optimized features.
        
        Args:
            X: Feature matrix to transform
        
        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("SimulatedAnnealingSelector must be fitted before transform")
        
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
                "n_features_to_select": self.n_features_to_select,
                "method": "simulated_annealing",
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "best_score": self.best_score_,
                "n_iterations": len(self.scores_history_),
            },
            features_removed=features_removed,
            features_added=[],
            transformation_time=time.time() - start_time,
        )
        
        return result
    
    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """Get mask or indices of selected features."""
        if not self.is_fitted:
            raise ValueError("SimulatedAnnealingSelector must be fitted before get_support")
        
        if indices:
            return np.where(self.support_mask)[0].tolist()
        return self.support_mask
    
    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names."""
        if not self.is_fitted:
            raise ValueError("SimulatedAnnealingSelector must be fitted before get_feature_names_out")
        
        features = input_features or self.feature_names_in_
        return [f for i, f in enumerate(features) if self.support_mask[i]]


class GreedySelector(BaseSelector):
    """
    Selects features using a greedy forward selection approach with early stopping.
    
    This selector iteratively adds features that provide the best improvement
    in cross-validation score until no improvement is seen or the target number
    of features is reached. Memory-efficient as it only stores the current feature set.
    
    Parameters:
        n_features_to_select (int): Maximum number of features to select.
        min_improvement (float): Minimum score improvement to continue. Default is 0.001.
        max_no_improvement (int): Stop after this many iterations with no improvement. Default is 5.
        cv (int): Number of cross-validation folds. Default is 3.
        random_state (int, optional): Random state for reproducibility.
        scoring (str): Scoring metric. Default is 'accuracy'.
        name (str, optional): Name for the selector instance.
    
    Attributes:
        support_mask (np.ndarray): Boolean mask of selected features.
        best_score_ (float): Best cross-validation score achieved.
        scores_history_ (list): History of scores during feature addition.
        n_features_selected_ (int): Actual number of features selected (may be less than target).
    
    Example:
        >>> selector = GreedySelector(
        ...     n_features_to_select=20,
        ...     min_improvement=0.001,
        ...     random_state=42
        ... )
        >>> result = selector.fit_transform(X, y)
        >>> print(f"Selected {selector.n_features_selected_} features")
        >>> print(f"Best score: {selector.best_score_:.3f}")
    """
    
    def __init__(
        self,
        n_features_to_select: int = 10,
        min_improvement: float = 0.001,
        max_no_improvement: int = 5,
        cv: int = 3,
        random_state: Optional[int] = None,
        scoring: str = "accuracy",
        name: Optional[str] = None
    ):
        super().__init__(name)
        self.n_features_to_select = n_features_to_select
        self.min_improvement = min_improvement
        self.max_no_improvement = max_no_improvement
        self.cv = cv
        self.random_state = random_state
        self.scoring = scoring
        self.support_mask: Optional[np.ndarray] = None
        self.best_score_: Optional[float] = None
        self.scores_history_: List[float] = []
        self.n_features_selected_: Optional[int] = None
    
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GreedySelector":
        """
        Fit the Greedy selector.
        
        Args:
            X: Feature matrix
            y: Target vector
        
        Returns:
            Self for method chaining
        """
        start_time = time.time()
        
        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)
        n_features = X.shape[1]
        
        # Initialize
        selected_features = []
        remaining_features = list(range(n_features))
        current_score = 0.0
        no_improvement_count = 0
        
        self.scores_history_ = [0.0]
        
        # Greedy forward selection
        while (
            len(selected_features) < self.n_features_to_select
            and len(remaining_features) > 0
            and no_improvement_count < self.max_no_improvement
        ):
            best_feature = None
            best_score_improvement = 0.0
            best_new_score = current_score
            
            # Try adding each remaining feature
            for feature_idx in remaining_features:
                # Create candidate feature set
                candidate_features = selected_features + [feature_idx]
                
                # Evaluate
                candidate_score = self._evaluate_features(X, y, candidate_features)
                
                # Check if this is the best improvement
                score_improvement = candidate_score - current_score
                if score_improvement > best_score_improvement:
                    best_score_improvement = score_improvement
                    best_feature = feature_idx
                    best_new_score = candidate_score
            
            # Check if we found an improvement
            if best_feature is not None and best_score_improvement >= self.min_improvement:
                # Add best feature
                selected_features.append(best_feature)
                remaining_features.remove(best_feature)
                current_score = best_new_score
                self.scores_history_.append(current_score)
                no_improvement_count = 0
            else:
                # No improvement found
                no_improvement_count += 1
                if no_improvement_count >= self.max_no_improvement:
                    break
        
        # Create support mask
        self.support_mask = np.zeros(n_features, dtype=bool)
        if selected_features:
            self.support_mask[selected_features] = True
        else:
            # If no features selected, select top feature by univariate test
            from sklearn.feature_selection import f_classif, f_regression
            if self._is_classification_target(y):
                scores, _ = f_classif(X, y)
            else:
                scores, _ = f_regression(X, y)
            best_idx = np.argmax(scores)
            self.support_mask[best_idx] = True
        
        self.best_score_ = current_score
        self.n_features_selected_ = self.support_mask.sum()
        
        # Store metadata
        self.metadata_["n_features_in"] = n_features
        self.metadata_["n_features_out"] = self.n_features_selected_
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(X.columns) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["n_features_to_select"] = self.n_features_to_select
        self.metadata_["best_score"] = self.best_score_
        self.metadata_["n_iterations"] = len(selected_features)
        self.metadata_["early_stopped"] = len(selected_features) < self.n_features_to_select
        self.metadata_["method"] = "greedy_forward"
        
        self.is_fitted = True
        return self
    
    def _is_classification_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for classification."""
        return y.dtype in ["int64", "int32", "category", "object"] or y.nunique() <= 20
    
    def _is_regression_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for regression."""
        return y.dtype in ["float64", "float32"] or y.nunique() > 20
    
    def _evaluate_features(
        self, X: pd.DataFrame, y: pd.Series, feature_indices: List[int]
    ) -> float:
        """
        Evaluate a feature subset using cross-validation.
        
        Args:
            X: Feature matrix
            y: Target vector
            feature_indices: Indices of features to evaluate
        
        Returns:
            Cross-validation score
        """
        if not feature_indices:
            return 0.0
        
        # Select features
        X_subset = X.iloc[:, feature_indices]
        
        # Choose model based on task type
        if self._is_classification_target(y):
            model = LogisticRegression(max_iter=100, random_state=self.random_state)
        else:
            model = Ridge(random_state=self.random_state)
        
        # Evaluate with cross-validation
        try:
            scores = cross_val_score(
                model, X_subset, y, cv=self.cv, scoring=self.scoring, n_jobs=1
            )
            return scores.mean()
        except Exception:
            return 0.0
    
    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by selecting greedily chosen features.
        
        Args:
            X: Feature matrix to transform
        
        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("GreedySelector must be fitted before transform")
        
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
                "n_features_to_select": self.n_features_to_select,
                "method": "greedy_forward",
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "best_score": self.best_score_,
                "n_iterations": len(self.scores_history_) - 1,
                "early_stopped": self.metadata_.get("early_stopped", False),
            },
            features_removed=features_removed,
            features_added=[],
            transformation_time=time.time() - start_time,
        )
        
        return result
    
    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """Get mask or indices of selected features."""
        if not self.is_fitted:
            raise ValueError("GreedySelector must be fitted before get_support")
        
        if indices:
            return np.where(self.support_mask)[0].tolist()
        return self.support_mask
    
    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names."""
        if not self.is_fitted:
            raise ValueError("GreedySelector must be fitted before get_feature_names_out")
        
        features = input_features or self.feature_names_in_
        return [f for i, f in enumerate(features) if self.support_mask[i]]

