"""
Tests for ensemble-based feature selectors.

This module tests the ensemble selectors that combine multiple
feature selection methods.
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression

from src.implementations.selectors.ensemble import (
    VotingSelector,
    UnionSelector,
    IntersectionSelector,
    StackingSelector,
)
from src.implementations.selectors.statistical import ANOVASelector, MutualInfoSelector
from src.implementations.selectors.model_based import LassoSelector
from src.implementations.selectors.variance import VarianceThresholdSelector


@pytest.fixture
def classification_data():
    """Generate classification dataset."""
    X, y = make_classification(
        n_samples=100,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        n_repeated=0,
        random_state=42,
    )
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    y_series = pd.Series(y, name="target")
    return X_df, y_series


@pytest.fixture
def regression_data():
    """Generate regression dataset."""
    X, y = make_regression(
        n_samples=100,
        n_features=20,
        n_informative=10,
        random_state=42,
    )
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    y_series = pd.Series(y, name="target")
    return X_df, y_series


class TestVotingSelector:
    """Tests for VotingSelector."""
    
    def test_initialization(self):
        """Test VotingSelector initialization."""
        selector1 = ANOVASelector(k=10)
        selector2 = MutualInfoSelector(k=10)
        
        voting = VotingSelector([selector1, selector2], voting_threshold=0.5)
        
        assert len(voting.selectors) == 2
        assert voting.voting_threshold == 0.5
        assert voting.fit_selectors is True
    
    def test_invalid_threshold(self):
        """Test that invalid threshold raises error."""
        selector1 = ANOVASelector(k=10)
        
        with pytest.raises(ValueError, match="voting_threshold must be between"):
            VotingSelector([selector1], voting_threshold=1.5)
    
    def test_empty_selectors(self):
        """Test that empty selector list raises error."""
        with pytest.raises(ValueError, match="Must provide at least one selector"):
            VotingSelector([])
    
    def test_fit_transform(self, classification_data):
        """Test VotingSelector fit and transform."""
        X, y = classification_data
        
        selector1 = ANOVASelector(k=10, mode="classification")
        selector2 = MutualInfoSelector(k=10, mode="classification")
        
        voting = VotingSelector([selector1, selector2], voting_threshold=0.5)
        result = voting.fit_transform(X, y)
        
        assert voting.is_fitted
        assert result.data.shape[0] == X.shape[0]
        assert result.data.shape[1] <= X.shape[1]
        assert len(result.features_removed) > 0
    
    def test_majority_vote(self, classification_data):
        """Test that majority voting works correctly."""
        X, y = classification_data
        
        # Create selectors with different k values
        selector1 = ANOVASelector(k=15, mode="classification")
        selector2 = MutualInfoSelector(k=10, mode="classification")
        selector3 = VarianceThresholdSelector(threshold=0.0)  # Selects all
        
        # With threshold=0.5, features need 2/3 votes
        voting = VotingSelector(
            [selector1, selector2, selector3],
            voting_threshold=0.5
        )
        voting.fit(X, y)
        
        # Number of selected features should be reasonable
        n_selected = voting.support_mask.sum()
        assert n_selected > 0
        assert n_selected <= 20
    
    def test_get_vote_counts(self, classification_data):
        """Test getting vote counts."""
        X, y = classification_data
        
        selector1 = ANOVASelector(k=10, mode="classification")
        selector2 = MutualInfoSelector(k=10, mode="classification")
        
        voting = VotingSelector([selector1, selector2])
        voting.fit(X, y)
        
        vote_counts = voting.get_vote_counts()
        
        assert len(vote_counts) == X.shape[1]
        assert all(0 <= count <= 2 for count in vote_counts.values())
    
    def test_with_prefitted_selectors(self, classification_data):
        """Test VotingSelector with pre-fitted selectors."""
        X, y = classification_data
        
        # Pre-fit selectors
        selector1 = ANOVASelector(k=10, mode="classification")
        selector1.fit(X, y)
        
        selector2 = MutualInfoSelector(k=10, mode="classification")
        selector2.fit(X, y)
        
        # Use pre-fitted selectors
        voting = VotingSelector(
            [selector1, selector2],
            fit_selectors=False
        )
        voting.fit(X)  # No y needed since selectors are pre-fitted
        
        assert voting.is_fitted
        assert voting.support_mask.sum() > 0
    
    def test_get_support(self, classification_data):
        """Test get_support method."""
        X, y = classification_data
        
        selector1 = ANOVASelector(k=10, mode="classification")
        selector2 = MutualInfoSelector(k=10, mode="classification")
        
        voting = VotingSelector([selector1, selector2])
        voting.fit(X, y)
        
        # Test boolean mask
        mask = voting.get_support(indices=False)
        assert isinstance(mask, np.ndarray)
        assert mask.dtype == bool
        assert len(mask) == X.shape[1]
        
        # Test indices
        indices = voting.get_support(indices=True)
        assert isinstance(indices, list)
        assert all(isinstance(i, (int, np.integer)) for i in indices)


class TestUnionSelector:
    """Tests for UnionSelector."""
    
    def test_initialization(self):
        """Test UnionSelector initialization."""
        selector1 = ANOVASelector(k=10)
        selector2 = LassoSelector(alpha=0.1)
        
        union = UnionSelector([selector1, selector2])
        
        assert len(union.selectors) == 2
        assert union.fit_selectors is True
    
    def test_fit_transform(self, classification_data):
        """Test UnionSelector fit and transform."""
        X, y = classification_data
        
        selector1 = ANOVASelector(k=5, mode="classification")
        selector2 = MutualInfoSelector(k=5, mode="classification")
        
        union = UnionSelector([selector1, selector2])
        result = union.fit_transform(X, y)
        
        assert union.is_fitted
        assert result.data.shape[0] == X.shape[0]
        # Union should have at least 5 features (max from either selector)
        assert result.data.shape[1] >= 5
        assert result.data.shape[1] <= X.shape[1]
    
    def test_union_size(self, classification_data):
        """Test that union contains at least as many features as any single selector."""
        X, y = classification_data
        
        selector1 = ANOVASelector(k=8, mode="classification")
        selector2 = MutualInfoSelector(k=6, mode="classification")
        
        selector1.fit(X, y)
        selector2.fit(X, y)
        
        union = UnionSelector([selector1, selector2], fit_selectors=False)
        union.fit(X)
        
        n_union = union.support_mask.sum()
        n_selector1 = selector1.get_support().sum()
        n_selector2 = selector2.get_support().sum()
        
        # Union should be >= max of individual selectors
        assert n_union >= max(n_selector1, n_selector2)
    
    def test_metadata(self, classification_data):
        """Test that metadata is properly stored."""
        X, y = classification_data
        
        selector1 = ANOVASelector(k=10, mode="classification")
        selector2 = MutualInfoSelector(k=10, mode="classification")
        
        union = UnionSelector([selector1, selector2])
        union.fit(X, y)
        
        assert union.metadata_["n_selectors"] == 2
        assert union.metadata_["n_features_in"] == X.shape[1]
        assert "individual_feature_counts" in union.metadata_


class TestIntersectionSelector:
    """Tests for IntersectionSelector."""
    
    def test_initialization(self):
        """Test IntersectionSelector initialization."""
        selector1 = ANOVASelector(k=10)
        selector2 = LassoSelector(alpha=0.1)
        
        intersection = IntersectionSelector([selector1, selector2])
        
        assert len(intersection.selectors) == 2
        assert intersection.fit_selectors is True
    
    def test_fit_transform(self, classification_data):
        """Test IntersectionSelector fit and transform."""
        X, y = classification_data
        
        selector1 = ANOVASelector(k=15, mode="classification")
        selector2 = MutualInfoSelector(k=15, mode="classification")
        
        intersection = IntersectionSelector([selector1, selector2])
        result = intersection.fit_transform(X, y)
        
        assert intersection.is_fitted
        assert result.data.shape[0] == X.shape[0]
        # Intersection should be <= min of both selectors
        assert result.data.shape[1] <= 15
    
    def test_intersection_size(self, classification_data):
        """Test that intersection contains at most features from smallest selector."""
        X, y = classification_data
        
        selector1 = ANOVASelector(k=12, mode="classification")
        selector2 = MutualInfoSelector(k=8, mode="classification")
        
        selector1.fit(X, y)
        selector2.fit(X, y)
        
        intersection = IntersectionSelector([selector1, selector2], fit_selectors=False)
        intersection.fit(X)
        
        n_intersection = intersection.support_mask.sum()
        n_selector1 = selector1.get_support().sum()
        n_selector2 = selector2.get_support().sum()
        
        # Intersection should be <= min of individual selectors
        assert n_intersection <= min(n_selector1, n_selector2)
    
    def test_strict_intersection(self, classification_data):
        """Test that intersection only includes features selected by ALL selectors."""
        X, y = classification_data
        
        selector1 = ANOVASelector(k=10, mode="classification")
        selector2 = MutualInfoSelector(k=10, mode="classification")
        
        selector1.fit(X, y)
        selector2.fit(X, y)
        
        intersection = IntersectionSelector([selector1, selector2], fit_selectors=False)
        intersection.fit(X)
        
        # Get selected features
        features_1 = set(selector1.get_feature_names_out())
        features_2 = set(selector2.get_feature_names_out())
        features_intersection = set(intersection.get_feature_names_out())
        
        # Intersection should be subset of both
        assert features_intersection.issubset(features_1)
        assert features_intersection.issubset(features_2)


class TestStackingSelector:
    """Tests for StackingSelector."""
    
    def test_initialization(self):
        """Test StackingSelector initialization."""
        base1 = ANOVASelector(k=15)
        base2 = MutualInfoSelector(k=15)
        meta = LassoSelector(alpha=0.1)
        
        stacking = StackingSelector([base1, base2], meta)
        
        assert len(stacking.base_selectors) == 2
        assert stacking.meta_selector is meta
        assert stacking.fit_selectors is True
    
    def test_fit_transform(self, classification_data):
        """Test StackingSelector fit and transform."""
        X, y = classification_data
        
        base1 = ANOVASelector(k=15, mode="classification")
        base2 = MutualInfoSelector(k=15, mode="classification")
        meta = LassoSelector(alpha=0.1, mode="classification")
        
        stacking = StackingSelector([base1, base2], meta)
        result = stacking.fit_transform(X, y)
        
        assert stacking.is_fitted
        assert result.data.shape[0] == X.shape[0]
        assert result.data.shape[1] > 0
        assert result.data.shape[1] <= X.shape[1]
    
    def test_two_stage_selection(self, classification_data):
        """Test that stacking performs two stages of selection."""
        X, y = classification_data
        
        # Base selectors select relatively many features
        base1 = ANOVASelector(k=15, mode="classification")
        base2 = MutualInfoSelector(k=15, mode="classification")
        
        # Meta selector is more restrictive
        meta = ANOVASelector(k=8, mode="classification")
        
        stacking = StackingSelector([base1, base2], meta)
        stacking.fit(X, y)
        
        # Check intermediate stage
        n_intermediate = len(stacking.intermediate_features_)
        assert n_intermediate <= 20  # Union of two 15-feature selectors
        assert n_intermediate >= 15  # At least as many as one selector
        
        # Check final stage
        n_final = stacking.support_mask.sum()
        assert n_final <= n_intermediate  # Meta-selector reduces further
        assert n_final <= 8  # Meta selector has k=8
    
    def test_metadata(self, classification_data):
        """Test that stacking metadata is properly stored."""
        X, y = classification_data
        
        base1 = ANOVASelector(k=12, mode="classification")
        base2 = MutualInfoSelector(k=12, mode="classification")
        meta = LassoSelector(alpha=0.1, mode="classification")
        
        stacking = StackingSelector([base1, base2], meta)
        stacking.fit(X, y)
        
        assert "n_features_intermediate" in stacking.metadata_
        assert stacking.metadata_["n_base_selectors"] == 2
        assert stacking.metadata_["n_features_out"] <= stacking.metadata_["n_features_intermediate"]
    
    def test_with_regression(self, regression_data):
        """Test StackingSelector with regression data."""
        X, y = regression_data
        
        base1 = ANOVASelector(k=12, mode="regression")
        base2 = MutualInfoSelector(k=12, mode="regression")
        meta = LassoSelector(alpha=0.01, mode="regression")
        
        stacking = StackingSelector([base1, base2], meta)
        result = stacking.fit_transform(X, y)
        
        assert stacking.is_fitted
        assert result.data.shape[1] > 0


class TestEnsembleIntegration:
    """Integration tests for ensemble selectors."""
    
    def test_nested_ensemble(self, classification_data):
        """Test using ensemble selectors within ensemble selectors."""
        X, y = classification_data
        
        # Create base selectors
        selector1 = ANOVASelector(k=12, mode="classification")
        selector2 = MutualInfoSelector(k=12, mode="classification")
        
        # Create union as base selector
        union_base = UnionSelector([selector1, selector2])
        
        # Use intersection with another selector
        selector3 = VarianceThresholdSelector(threshold=0.01)
        intersection = IntersectionSelector([union_base, selector3])
        
        result = intersection.fit_transform(X, y)
        
        assert result.data.shape[1] > 0
        assert result.data.shape[1] <= X.shape[1]
    
    def test_voting_thresholds(self, classification_data):
        """Test different voting thresholds."""
        X, y = classification_data
        
        selector1 = ANOVASelector(k=10, mode="classification")
        selector2 = MutualInfoSelector(k=10, mode="classification")
        selector3 = VarianceThresholdSelector(threshold=0.0)
        
        selectors = [selector1, selector2, selector3]
        
        # Low threshold (any vote) - should select more features
        voting_low = VotingSelector(selectors, voting_threshold=0.34)
        voting_low.fit(X, y)
        n_low = voting_low.support_mask.sum()
        
        # High threshold (all votes) - should select fewer features
        voting_high = VotingSelector(selectors, voting_threshold=0.99)
        voting_high.fit(X, y)
        n_high = voting_high.support_mask.sum()
        
        # Low threshold should select >= high threshold
        assert n_low >= n_high
    
    def test_consistency(self, classification_data):
        """Test that ensemble selectors are consistent across multiple runs."""
        X, y = classification_data
        
        selector1 = ANOVASelector(k=10, mode="classification")
        selector2 = MutualInfoSelector(k=10, mode="classification", random_state=42)
        
        # Run twice
        voting1 = VotingSelector([selector1, selector2])
        voting1.fit(X, y)
        features1 = set(voting1.get_feature_names_out())
        
        # Create new instances with same parameters
        selector1_new = ANOVASelector(k=10, mode="classification")
        selector2_new = MutualInfoSelector(k=10, mode="classification", random_state=42)
        voting2 = VotingSelector([selector1_new, selector2_new])
        voting2.fit(X, y)
        features2 = set(voting2.get_feature_names_out())
        
        # Should select same features
        assert features1 == features2
    
    def test_interface_compliance(self, classification_data):
        """Test that all ensemble selectors comply with BaseSelector interface."""
        X, y = classification_data
        
        selector1 = ANOVASelector(k=10, mode="classification")
        selector2 = MutualInfoSelector(k=10, mode="classification")
        
        ensemble_selectors = [
            VotingSelector([selector1, selector2]),
            UnionSelector([selector1, selector2]),
            IntersectionSelector([selector1, selector2]),
            StackingSelector([selector1, selector2], ANOVASelector(k=5, mode="classification")),
        ]
        
        for selector in ensemble_selectors:
            # Test fit
            selector.fit(X, y)
            assert selector.is_fitted
            
            # Test transform
            result = selector.transform(X)
            assert hasattr(result, 'data')
            assert hasattr(result, 'metadata')
            
            # Test get_support
            support = selector.get_support()
            assert isinstance(support, np.ndarray)
            
            # Test get_feature_names_out
            names = selector.get_feature_names_out()
            assert isinstance(names, list)
            assert len(names) == result.data.shape[1]

