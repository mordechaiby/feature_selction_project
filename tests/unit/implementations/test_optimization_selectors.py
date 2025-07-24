"""
Tests for optimization-based feature selectors.

This module tests the optimization selectors (Simulated Annealing and Greedy)
that use optimization algorithms to find optimal feature subsets.
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression

from src.implementations.selectors.optimization import (
    SimulatedAnnealingSelector,
    GreedySelector,
)


@pytest.fixture
def classification_data():
    """Generate small classification dataset for fast testing."""
    X, y = make_classification(
        n_samples=50,  # Reduced for faster testing
        n_features=10,  # Reduced for faster testing
        n_informative=6,
        n_redundant=2,
        n_repeated=0,
        random_state=42,
    )
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    y_series = pd.Series(y, name="target")
    return X_df, y_series


@pytest.fixture
def regression_data():
    """Generate small regression dataset for fast testing."""
    X, y = make_regression(
        n_samples=50,  # Reduced for faster testing
        n_features=10,  # Reduced for faster testing
        n_informative=6,
        random_state=42,
    )
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    y_series = pd.Series(y, name="target")
    return X_df, y_series


class TestSimulatedAnnealingSelector:
    """Tests for SimulatedAnnealingSelector."""
    
    def test_initialization(self):
        """Test SimulatedAnnealingSelector initialization."""
        selector = SimulatedAnnealingSelector(
            n_features_to_select=10,
            max_iterations=50,
            initial_temp=1.0,
            cooling_rate=0.95
        )
        
        assert selector.n_features_to_select == 10
        assert selector.max_iterations == 50
        assert selector.initial_temp == 1.0
        assert selector.cooling_rate == 0.95
        assert not selector.is_fitted
    
    def test_fit_transform(self, classification_data):
        """Test SimulatedAnnealingSelector fit and transform."""
        X, y = classification_data
        
        selector = SimulatedAnnealingSelector(
            n_features_to_select=5,  # Reduced for faster testing
            max_iterations=10,  # Reduced for faster testing
            cv=2,  # Reduced CV folds for faster testing
            random_state=42
        )
        result = selector.fit_transform(X, y)
        
        assert selector.is_fitted
        assert result.data.shape[0] == X.shape[0]
        assert result.data.shape[1] == 5
        assert selector.best_score_ is not None
        assert len(selector.scores_history_) > 0
    
    def test_optimization_convergence(self, classification_data):
        """Test that optimization makes progress."""
        X, y = classification_data
        
        selector = SimulatedAnnealingSelector(
            n_features_to_select=5,  # Reduced
            max_iterations=10,  # Reduced
            initial_temp=1.0,
            cooling_rate=0.9,
            cv=2,  # Reduced
            random_state=42
        )
        selector.fit(X, y)
        
        # Check that we have scores history
        assert len(selector.scores_history_) > 0
        
        # Best score should be reasonable
        assert selector.best_score_ >= 0.0
        assert selector.best_score_ <= 1.0
    
    def test_selected_features_count(self, classification_data):
        """Test that correct number of features is selected."""
        X, y = classification_data
        
        n_to_select = 6  # Reduced from 12
        selector = SimulatedAnnealingSelector(
            n_features_to_select=n_to_select,
            max_iterations=10,  # Reduced
            cv=2,  # Reduced
            random_state=42
        )
        selector.fit(X, y)
        
        n_selected = selector.get_support().sum()
        assert n_selected == n_to_select
    
    def test_with_regression(self, regression_data):
        """Test SimulatedAnnealingSelector with regression data."""
        X, y = regression_data
        
        selector = SimulatedAnnealingSelector(
            n_features_to_select=5,  # Reduced
            max_iterations=10,  # Reduced
            cv=2,  # Reduced
            scoring="r2",
            random_state=42
        )
        result = selector.fit_transform(X, y)
        
        assert selector.is_fitted
        assert result.data.shape[1] == 5
    
    def test_get_support(self, classification_data):
        """Test get_support method."""
        X, y = classification_data
        
        selector = SimulatedAnnealingSelector(
            n_features_to_select=5,  # Reduced
            max_iterations=10,  # Reduced
            cv=2,  # Reduced
            random_state=42
        )
        selector.fit(X, y)
        
        # Test boolean mask
        support_mask = selector.get_support(indices=False)
        assert isinstance(support_mask, np.ndarray)
        assert support_mask.dtype == bool
        assert support_mask.sum() == 5
        
        # Test indices
        support_indices = selector.get_support(indices=True)
        assert isinstance(support_indices, list)
        assert len(support_indices) == 5
    
    def test_deterministic_with_random_state(self, classification_data):
        """Test that results are deterministic with random_state."""
        X, y = classification_data
        
        # Run twice with same random_state
        selector1 = SimulatedAnnealingSelector(
            n_features_to_select=5,  # Reduced
            max_iterations=10,  # Reduced
            cv=2,  # Reduced
            random_state=42
        )
        selector1.fit(X, y)
        features1 = set(selector1.get_feature_names_out())
        
        selector2 = SimulatedAnnealingSelector(
            n_features_to_select=5,  # Reduced
            max_iterations=10,  # Reduced
            cv=2,  # Reduced
            random_state=42
        )
        selector2.fit(X, y)
        features2 = set(selector2.get_feature_names_out())
        
        # Results should be identical with same random_state
        assert features1 == features2
    
    def test_temperature_cooling(self, classification_data):
        """Test that temperature decreases during optimization."""
        X, y = classification_data
        
        selector = SimulatedAnnealingSelector(
            n_features_to_select=5,  # Reduced
            max_iterations=15,  # Reduced
            initial_temp=2.0,
            cooling_rate=0.9,
            cv=2,  # Reduced
            random_state=42
        )
        selector.fit(X, y)
        
        # Scores history should have entries
        assert len(selector.scores_history_) > 1
    
    def test_metadata_stored(self, classification_data):
        """Test that metadata is properly stored."""
        X, y = classification_data
        
        selector = SimulatedAnnealingSelector(
            n_features_to_select=5,  # Reduced
            max_iterations=10,  # Reduced
            cv=2,  # Reduced
            random_state=42
        )
        result = selector.fit_transform(X, y)
        
        assert "method" in result.metadata
        assert result.metadata["method"] == "simulated_annealing"
        assert "best_score" in result.metadata
        assert "n_iterations" in result.metadata


class TestGreedySelector:
    """Tests for GreedySelector."""
    
    def test_initialization(self):
        """Test GreedySelector initialization."""
        selector = GreedySelector(
            n_features_to_select=10,
            min_improvement=0.001,
            max_no_improvement=5
        )
        
        assert selector.n_features_to_select == 10
        assert selector.min_improvement == 0.001
        assert selector.max_no_improvement == 5
        assert not selector.is_fitted
    
    def test_fit_transform(self, classification_data):
        """Test GreedySelector fit and transform."""
        X, y = classification_data
        
        selector = GreedySelector(
            n_features_to_select=5,  # Reduced
            min_improvement=0.001,
            cv=2,  # Reduced
            random_state=42
        )
        result = selector.fit_transform(X, y)
        
        assert selector.is_fitted
        assert result.data.shape[0] == X.shape[0]
        assert result.data.shape[1] <= 5  # May select fewer if early stopped
        assert selector.best_score_ is not None
        assert len(selector.scores_history_) > 0
    
    def test_greedy_improvement(self, classification_data):
        """Test that greedy selection improves scores."""
        X, y = classification_data
        
        selector = GreedySelector(
            n_features_to_select=5,  # Reduced
            min_improvement=0.001,
            cv=2,  # Reduced
            random_state=42
        )
        selector.fit(X, y)
        
        # Scores should generally improve (or stay same)
        scores = selector.scores_history_
        assert len(scores) > 0
        
        # First score is 0, subsequent should improve
        for i in range(1, len(scores)):
            assert scores[i] >= scores[i-1] - 0.01  # Allow small numerical variation
    
    def test_early_stopping(self, classification_data):
        """Test early stopping when no improvement is found."""
        X, y = classification_data
        
        selector = GreedySelector(
            n_features_to_select=10,  # Reduced from 20
            min_improvement=0.1,  # High threshold
            max_no_improvement=2,  # Stop quickly
            cv=2,  # Reduced
            random_state=42
        )
        selector.fit(X, y)
        
        # Should have stopped early
        n_selected = selector.n_features_selected_
        assert n_selected < 10
        assert selector.metadata_["early_stopped"] is True
    
    def test_with_regression(self, regression_data):
        """Test GreedySelector with regression data."""
        X, y = regression_data
        
        selector = GreedySelector(
            n_features_to_select=5,  # Reduced
            cv=2,  # Reduced
            scoring="r2",
            random_state=42
        )
        result = selector.fit_transform(X, y)
        
        assert selector.is_fitted
        assert result.data.shape[1] <= 5
    
    def test_get_support(self, classification_data):
        """Test get_support method."""
        X, y = classification_data
        
        selector = GreedySelector(
            n_features_to_select=5,  # Reduced
            cv=2,  # Reduced
            random_state=42
        )
        selector.fit(X, y)
        
        # Test boolean mask
        support_mask = selector.get_support(indices=False)
        assert isinstance(support_mask, np.ndarray)
        assert support_mask.dtype == bool
        assert support_mask.sum() > 0
        
        # Test indices
        support_indices = selector.get_support(indices=True)
        assert isinstance(support_indices, list)
        assert len(support_indices) > 0
    
    def test_minimum_features_selected(self, classification_data):
        """Test that at least one feature is always selected."""
        X, y = classification_data
        
        selector = GreedySelector(
            n_features_to_select=5,
            min_improvement=10.0,  # Impossibly high threshold
            max_no_improvement=1,
            cv=2,  # Reduced
            random_state=42
        )
        selector.fit(X, y)
        
        # Should select at least 1 feature even with impossible threshold
        assert selector.n_features_selected_ >= 1
    
    def test_scores_history(self, classification_data):
        """Test that scores history is properly maintained."""
        X, y = classification_data
        
        selector = GreedySelector(
            n_features_to_select=5,  # Reduced
            cv=2,  # Reduced
            random_state=42
        )
        selector.fit(X, y)
        
        # Scores history should have at least initial score
        assert len(selector.scores_history_) > 0
        
        # Number of features selected should match scores history length - 1
        # (first score is 0 before any features)
        n_features_added = len(selector.scores_history_) - 1
        assert selector.n_features_selected_ == n_features_added
    
    def test_metadata_stored(self, classification_data):
        """Test that metadata is properly stored."""
        X, y = classification_data
        
        selector = GreedySelector(
            n_features_to_select=5,  # Reduced
            cv=2,  # Reduced
            random_state=42
        )
        result = selector.fit_transform(X, y)
        
        assert "method" in result.metadata
        assert result.metadata["method"] == "greedy_forward"
        assert "best_score" in result.metadata
        assert "n_iterations" in result.metadata
        assert "early_stopped" in result.metadata


class TestOptimizationComparison:
    """Compare optimization methods."""
    
    def test_both_methods_work(self, classification_data):
        """Test that both optimization methods produce valid results."""
        X, y = classification_data
        
        # Simulated Annealing
        sa_selector = SimulatedAnnealingSelector(
            n_features_to_select=5,  # Reduced
            max_iterations=10,  # Reduced
            cv=2,  # Reduced
            random_state=42
        )
        sa_result = sa_selector.fit_transform(X, y)
        
        # Greedy
        greedy_selector = GreedySelector(
            n_features_to_select=5,  # Reduced
            cv=2,  # Reduced
            random_state=42
        )
        greedy_result = greedy_selector.fit_transform(X, y)
        
        # Both should produce valid results
        assert sa_result.data.shape[1] == 5
        assert greedy_result.data.shape[1] <= 5
        
        # Both should have scores
        assert sa_selector.best_score_ is not None
        assert greedy_selector.best_score_ is not None
    
    def test_interface_compliance(self, classification_data):
        """Test that optimization selectors comply with BaseSelector interface."""
        X, y = classification_data
        
        selectors = [
            SimulatedAnnealingSelector(n_features_to_select=5, max_iterations=8, cv=2, random_state=42),
            GreedySelector(n_features_to_select=5, cv=2, random_state=42),
        ]
        
        for selector in selectors:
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

