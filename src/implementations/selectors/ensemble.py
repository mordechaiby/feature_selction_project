"""
Ensemble-based feature selectors.

This module implements selectors that combine multiple feature selection methods
to create more robust feature sets through voting, stacking, union, and intersection.
"""

import time
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from src.interfaces.base import BaseSelector, TransformationResult


class VotingSelector(BaseSelector):
    """
    Combines multiple selectors via voting mechanism.
    
    Features are selected if they receive votes from at least a threshold
    proportion of the base selectors.
    
    Parameters:
        selectors (List[BaseSelector]): List of fitted or unfitted selectors to combine.
        voting_threshold (float): Proportion of selectors that must select a feature
            (0.0 to 1.0). Default is 0.5 (majority vote).
        fit_selectors (bool): If True, fit the selectors during fit(). If False,
            assumes selectors are already fitted. Default is True.
        name (str, optional): Name for the selector instance.
    
    Attributes:
        selectors (List[BaseSelector]): The base selectors.
        voting_threshold (float): Voting threshold.
        support_mask (np.ndarray): Boolean mask of selected features.
        vote_counts (np.ndarray): Number of votes each feature received.
    
    Example:
        >>> from src.implementations.selectors import ANOVASelector, LassoSelector
        >>> selector1 = ANOVASelector(k=50)
        >>> selector2 = LassoSelector(alpha=0.01)
        >>> voting = VotingSelector([selector1, selector2], voting_threshold=0.5)
        >>> result = voting.fit_transform(X, y)
    """
    
    def __init__(
        self,
        selectors: List[BaseSelector],
        voting_threshold: float = 0.5,
        fit_selectors: bool = True,
        name: Optional[str] = None
    ):
        super().__init__(name)
        
        if not selectors:
            raise ValueError("Must provide at least one selector")
        
        if not 0.0 <= voting_threshold <= 1.0:
            raise ValueError("voting_threshold must be between 0.0 and 1.0")
        
        self.selectors = selectors
        self.voting_threshold = voting_threshold
        self.fit_selectors = fit_selectors
        self.support_mask: Optional[np.ndarray] = None
        self.vote_counts: Optional[np.ndarray] = None
    
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "VotingSelector":
        """
        Fit the voting selector.
        
        Args:
            X: Feature matrix
            y: Target vector (required if fit_selectors=True)
        
        Returns:
            Self for method chaining
        """
        start_time = time.time()
        
        if self.fit_selectors and y is None:
            raise ValueError("y is required when fit_selectors=True")
        
        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)
        n_features = len(X.columns)
        
        # Fit selectors if needed
        if self.fit_selectors:
            for selector in self.selectors:
                if not selector.is_fitted:
                    selector.fit(X, y)
        
        # Collect votes from all selectors
        votes = np.zeros(n_features, dtype=int)
        
        for selector in self.selectors:
            if not selector.is_fitted:
                raise ValueError("All selectors must be fitted. Set fit_selectors=True or fit them manually.")
            
            # Get support from this selector
            support = selector.get_support(indices=False)
            votes += support.astype(int)
        
        # Store vote counts
        self.vote_counts = votes
        
        # Calculate voting threshold
        min_votes = int(np.ceil(len(self.selectors) * self.voting_threshold))
        
        # Select features that meet threshold
        self.support_mask = votes >= min_votes
        
        # Store metadata
        self.metadata_["n_features_in"] = n_features
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(X.columns) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["voting_threshold"] = self.voting_threshold
        self.metadata_["n_selectors"] = len(self.selectors)
        self.metadata_["min_votes_required"] = min_votes
        self.metadata_["vote_distribution"] = {
            f"{votes}_votes": int(np.sum(self.vote_counts == votes))
            for votes in range(len(self.selectors) + 1)
        }
        
        self.is_fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform data by selecting voted features.
        
        Args:
            X: Feature matrix to transform
        
        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("VotingSelector must be fitted before transform")
        
        start_time = time.time()
        
        # Select features
        selected_features = [col for i, col in enumerate(X.columns) if self.support_mask[i]]
        X_selected = X[selected_features].copy()
        
        # Create result
        result = TransformationResult(
            data=X_selected,
            metadata={
                "selector_type": "voting",
                "n_features_in": len(X.columns),
                "n_features_out": len(selected_features),
                "voting_threshold": self.voting_threshold,
                "n_selectors": len(self.selectors),
            },
            features_removed=[col for col in X.columns if col not in selected_features],
            features_added=[],
            transformation_time=time.time() - start_time,
        )
        
        return result
    
    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """
        Get mask or indices of selected features.
        
        Args:
            indices: If True, return indices; if False, return boolean mask
        
        Returns:
            Boolean mask or indices of selected features
        """
        if not self.is_fitted:
            raise ValueError("VotingSelector must be fitted before get_support")
        
        if indices:
            return np.where(self.support_mask)[0].tolist()
        return self.support_mask
    
    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """
        Get output feature names.
        
        Args:
            input_features: Input feature names (uses fitted names if None)
        
        Returns:
            List of selected feature names
        """
        if not self.is_fitted:
            raise ValueError("VotingSelector must be fitted before get_feature_names_out")
        
        features = input_features or self.feature_names_in_
        return [feat for i, feat in enumerate(features) if self.support_mask[i]]
    
    def get_vote_counts(self) -> Dict[str, int]:
        """
        Get vote counts for each feature.
        
        Returns:
            Dictionary mapping feature names to vote counts
        """
        if not self.is_fitted:
            raise ValueError("VotingSelector must be fitted before get_vote_counts")
        
        return {
            feat: int(self.vote_counts[i])
            for i, feat in enumerate(self.feature_names_in_)
        }


class UnionSelector(BaseSelector):
    """
    Takes union of features selected by multiple methods.
    
    Selects any feature that is selected by at least one base selector.
    
    Parameters:
        selectors (List[BaseSelector]): List of fitted or unfitted selectors.
        fit_selectors (bool): If True, fit the selectors during fit(). Default is True.
        name (str, optional): Name for the selector instance.
    
    Attributes:
        selectors (List[BaseSelector]): The base selectors.
        support_mask (np.ndarray): Boolean mask of selected features.
    
    Example:
        >>> selector1 = ANOVASelector(k=20)
        >>> selector2 = LassoSelector(alpha=0.1)
        >>> union = UnionSelector([selector1, selector2])
        >>> result = union.fit_transform(X, y)
    """
    
    def __init__(
        self,
        selectors: List[BaseSelector],
        fit_selectors: bool = True,
        name: Optional[str] = None
    ):
        super().__init__(name)
        
        if not selectors:
            raise ValueError("Must provide at least one selector")
        
        self.selectors = selectors
        self.fit_selectors = fit_selectors
        self.support_mask: Optional[np.ndarray] = None
    
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "UnionSelector":
        """
        Fit the union selector.
        
        Args:
            X: Feature matrix
            y: Target vector (required if fit_selectors=True)
        
        Returns:
            Self for method chaining
        """
        start_time = time.time()
        
        if self.fit_selectors and y is None:
            raise ValueError("y is required when fit_selectors=True")
        
        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)
        n_features = len(X.columns)
        
        # Fit selectors if needed
        if self.fit_selectors:
            for selector in self.selectors:
                if not selector.is_fitted:
                    selector.fit(X, y)
        
        # Take union of all selected features
        union_mask = np.zeros(n_features, dtype=bool)
        
        for selector in self.selectors:
            if not selector.is_fitted:
                raise ValueError("All selectors must be fitted")
            
            support = selector.get_support(indices=False)
            union_mask = np.logical_or(union_mask, support)
        
        self.support_mask = union_mask
        
        # Store metadata
        self.metadata_["n_features_in"] = n_features
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(X.columns) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["n_selectors"] = len(self.selectors)
        
        # Store individual selector contributions
        individual_counts = [selector.get_support().sum() for selector in self.selectors]
        self.metadata_["individual_feature_counts"] = individual_counts
        
        self.is_fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform data by selecting union of features.
        
        Args:
            X: Feature matrix to transform
        
        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("UnionSelector must be fitted before transform")
        
        start_time = time.time()
        
        # Select features
        selected_features = [col for i, col in enumerate(X.columns) if self.support_mask[i]]
        X_selected = X[selected_features].copy()
        
        result = TransformationResult(
            data=X_selected,
            metadata={
                "selector_type": "union",
                "n_features_in": len(X.columns),
                "n_features_out": len(selected_features),
                "n_selectors": len(self.selectors),
            },
            features_removed=[col for col in X.columns if col not in selected_features],
            features_added=[],
            transformation_time=time.time() - start_time,
        )
        
        return result
    
    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """Get mask or indices of selected features."""
        if not self.is_fitted:
            raise ValueError("UnionSelector must be fitted before get_support")
        
        if indices:
            return np.where(self.support_mask)[0].tolist()
        return self.support_mask
    
    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names."""
        if not self.is_fitted:
            raise ValueError("UnionSelector must be fitted before get_feature_names_out")
        
        features = input_features or self.feature_names_in_
        return [feat for i, feat in enumerate(features) if self.support_mask[i]]


class IntersectionSelector(BaseSelector):
    """
    Takes intersection (consensus) of features from multiple methods.
    
    Selects only features that are selected by ALL base selectors.
    
    Parameters:
        selectors (List[BaseSelector]): List of fitted or unfitted selectors.
        fit_selectors (bool): If True, fit the selectors during fit(). Default is True.
        name (str, optional): Name for the selector instance.
    
    Attributes:
        selectors (List[BaseSelector]): The base selectors.
        support_mask (np.ndarray): Boolean mask of selected features.
    
    Example:
        >>> selector1 = ANOVASelector(k=50)
        >>> selector2 = LassoSelector(alpha=0.01)
        >>> intersection = IntersectionSelector([selector1, selector2])
        >>> result = intersection.fit_transform(X, y)
    """
    
    def __init__(
        self,
        selectors: List[BaseSelector],
        fit_selectors: bool = True,
        name: Optional[str] = None
    ):
        super().__init__(name)
        
        if not selectors:
            raise ValueError("Must provide at least one selector")
        
        self.selectors = selectors
        self.fit_selectors = fit_selectors
        self.support_mask: Optional[np.ndarray] = None
    
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "IntersectionSelector":
        """
        Fit the intersection selector.
        
        Args:
            X: Feature matrix
            y: Target vector (required if fit_selectors=True)
        
        Returns:
            Self for method chaining
        """
        start_time = time.time()
        
        if self.fit_selectors and y is None:
            raise ValueError("y is required when fit_selectors=True")
        
        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)
        n_features = len(X.columns)
        
        # Fit selectors if needed
        if self.fit_selectors:
            for selector in self.selectors:
                if not selector.is_fitted:
                    selector.fit(X, y)
        
        # Take intersection of all selected features
        intersection_mask = np.ones(n_features, dtype=bool)
        
        for selector in self.selectors:
            if not selector.is_fitted:
                raise ValueError("All selectors must be fitted")
            
            support = selector.get_support(indices=False)
            intersection_mask = np.logical_and(intersection_mask, support)
        
        self.support_mask = intersection_mask
        
        # Store metadata
        self.metadata_["n_features_in"] = n_features
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(X.columns) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["n_selectors"] = len(self.selectors)
        
        # Store individual selector contributions
        individual_counts = [selector.get_support().sum() for selector in self.selectors]
        self.metadata_["individual_feature_counts"] = individual_counts
        
        self.is_fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform data by selecting intersection of features.
        
        Args:
            X: Feature matrix to transform
        
        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("IntersectionSelector must be fitted before transform")
        
        start_time = time.time()
        
        # Select features
        selected_features = [col for i, col in enumerate(X.columns) if self.support_mask[i]]
        X_selected = X[selected_features].copy()
        
        result = TransformationResult(
            data=X_selected,
            metadata={
                "selector_type": "intersection",
                "n_features_in": len(X.columns),
                "n_features_out": len(selected_features),
                "n_selectors": len(self.selectors),
            },
            features_removed=[col for col in X.columns if col not in selected_features],
            features_added=[],
            transformation_time=time.time() - start_time,
        )
        
        return result
    
    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """Get mask or indices of selected features."""
        if not self.is_fitted:
            raise ValueError("IntersectionSelector must be fitted before get_support")
        
        if indices:
            return np.where(self.support_mask)[0].tolist()
        return self.support_mask
    
    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names."""
        if not self.is_fitted:
            raise ValueError("IntersectionSelector must be fitted before get_feature_names_out")
        
        features = input_features or self.feature_names_in_
        return [feat for i, feat in enumerate(features) if self.support_mask[i]]


class StackingSelector(BaseSelector):
    """
    Uses predictions from multiple selectors as meta-features.
    
    This selector first applies multiple base selectors, then uses a meta-selector
    to make the final feature selection based on the intermediate results.
    
    Parameters:
        base_selectors (List[BaseSelector]): List of base selectors to apply first.
        meta_selector (BaseSelector): Meta-selector to apply on combined results.
        fit_selectors (bool): If True, fit base selectors during fit(). Default is True.
        name (str, optional): Name for the selector instance.
    
    Attributes:
        base_selectors (List[BaseSelector]): The base selectors.
        meta_selector (BaseSelector): The meta-selector.
        support_mask (np.ndarray): Boolean mask of selected features.
    
    Example:
        >>> from src.implementations.selectors import ANOVASelector, MutualInfoSelector, LassoSelector
        >>> base1 = ANOVASelector(k=100)
        >>> base2 = MutualInfoSelector(k=100)
        >>> meta = LassoSelector(alpha=0.05)
        >>> stacking = StackingSelector([base1, base2], meta)
        >>> result = stacking.fit_transform(X, y)
    """
    
    def __init__(
        self,
        base_selectors: List[BaseSelector],
        meta_selector: BaseSelector,
        fit_selectors: bool = True,
        name: Optional[str] = None
    ):
        super().__init__(name)
        
        if not base_selectors:
            raise ValueError("Must provide at least one base selector")
        
        self.base_selectors = base_selectors
        self.meta_selector = meta_selector
        self.fit_selectors = fit_selectors
        self.support_mask: Optional[np.ndarray] = None
        self.intermediate_features_: Optional[List[str]] = None
    
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "StackingSelector":
        """
        Fit the stacking selector.
        
        Args:
            X: Feature matrix
            y: Target vector
        
        Returns:
            Self for method chaining
        """
        start_time = time.time()
        
        if y is None:
            raise ValueError("y is required for StackingSelector")
        
        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)
        n_features = len(X.columns)
        
        # Fit base selectors if needed
        if self.fit_selectors:
            for selector in self.base_selectors:
                if not selector.is_fitted:
                    selector.fit(X, y)
        
        # Collect all features selected by base selectors (union)
        union_mask = np.zeros(n_features, dtype=bool)
        
        for selector in self.base_selectors:
            if not selector.is_fitted:
                raise ValueError("All base selectors must be fitted")
            
            support = selector.get_support(indices=False)
            union_mask = np.logical_or(union_mask, support)
        
        # Get intermediate feature set
        intermediate_features = [col for i, col in enumerate(X.columns) if union_mask[i]]
        self.intermediate_features_ = intermediate_features
        
        # Apply meta-selector on intermediate features
        X_intermediate = X[intermediate_features]
        self.meta_selector.fit(X_intermediate, y)
        
        # Get final support mask (relative to intermediate features)
        meta_support = self.meta_selector.get_support(indices=False)
        
        # Map back to original features
        final_features = [feat for i, feat in enumerate(intermediate_features) if meta_support[i]]
        
        # Create support mask for original features
        self.support_mask = np.array([col in final_features for col in X.columns])
        
        # Store metadata
        self.metadata_["n_features_in"] = n_features
        self.metadata_["n_features_intermediate"] = len(intermediate_features)
        self.metadata_["n_features_out"] = self.support_mask.sum()
        self.metadata_["features_removed"] = [
            col for i, col in enumerate(X.columns) if not self.support_mask[i]
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["n_base_selectors"] = len(self.base_selectors)
        
        self.is_fitted = True
        return self
    
    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform data by selecting stacked features.
        
        Args:
            X: Feature matrix to transform
        
        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("StackingSelector must be fitted before transform")
        
        start_time = time.time()
        
        # Select features
        selected_features = [col for i, col in enumerate(X.columns) if self.support_mask[i]]
        X_selected = X[selected_features].copy()
        
        result = TransformationResult(
            data=X_selected,
            metadata={
                "selector_type": "stacking",
                "n_features_in": len(X.columns),
                "n_features_intermediate": len(self.intermediate_features_),
                "n_features_out": len(selected_features),
                "n_base_selectors": len(self.base_selectors),
            },
            features_removed=[col for col in X.columns if col not in selected_features],
            features_added=[],
            transformation_time=time.time() - start_time,
        )
        
        return result
    
    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """Get mask or indices of selected features."""
        if not self.is_fitted:
            raise ValueError("StackingSelector must be fitted before get_support")
        
        if indices:
            return np.where(self.support_mask)[0].tolist()
        return self.support_mask
    
    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names."""
        if not self.is_fitted:
            raise ValueError("StackingSelector must be fitted before get_feature_names_out")
        
        features = input_features or self.feature_names_in_
        return [feat for i, feat in enumerate(features) if self.support_mask[i]]

