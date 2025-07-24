"""
Tests for selector implementations.
"""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LinearRegression

from src.implementations.selectors.correlation import DropHighCorrelationSelector
from src.implementations.selectors.dimensionality import PCASelector
from src.implementations.selectors.missing import DropMissingSelector
from src.implementations.selectors.model_based import (
    LassoSelector,
    RandomForestSelector,
    RFESelector,
)
from src.implementations.selectors.statistical import (
    ANOVASelector,
    ChiSquareSelector,
    InformationGainSelector,
    MutualInfoSelector,
    ReliefFSelector,
    SelectPercentileSelector,
)
from src.implementations.selectors.variance import VarianceThresholdSelector
from src.interfaces.base import BaseSelector, TransformationResult


class TestVarianceThresholdSelector:
    """Test VarianceThresholdSelector."""

    def test_initialization(self):
        """Test selector initialization."""
        selector = VarianceThresholdSelector(threshold=0.5)
        assert selector.threshold == 0.5
        assert not selector.is_fitted
        assert selector.name is not None

    def test_fit_transform_workflow(self):
        """Test the fit-transform workflow."""
        # Create test data with varying variance
        X = pd.DataFrame(
            {
                "high_var": [1, 2, 3, 4, 5],
                "low_var": [1, 1, 1, 1, 1],  # Zero variance
                "medium_var": [1, 1, 2, 2, 3],
            }
        )
        y = pd.Series([0, 1, 0, 1, 0])

        selector = VarianceThresholdSelector(threshold=0.1)
        result = selector.fit_transform(X, y)

        assert selector.is_fitted
        assert isinstance(result, TransformationResult)
        assert result.data.shape[1] == 2  # Should remove 'low_var'
        assert "low_var" not in result.data.columns
        assert "high_var" in result.data.columns
        assert "medium_var" in result.data.columns

    def test_get_support(self):
        """Test get_support method."""
        X = pd.DataFrame(
            {"high_var": [1, 2, 3, 4, 5], "low_var": [1, 1, 1, 1, 1], "medium_var": [1, 1, 2, 2, 3]}
        )

        selector = VarianceThresholdSelector(threshold=0.1)
        selector.fit(X)

        support = selector.get_support()
        assert len(support) == 3
        assert support[0] == True  # high_var
        assert support[1] == False  # low_var
        assert support[2] == True  # medium_var

        indices = selector.get_support(indices=True)
        assert indices == [0, 2]

    def test_feature_names_out(self):
        """Test get_feature_names_out method."""
        X = pd.DataFrame(
            {"high_var": [1, 2, 3, 4, 5], "low_var": [1, 1, 1, 1, 1], "medium_var": [1, 1, 2, 2, 3]}
        )

        selector = VarianceThresholdSelector(threshold=0.1)
        selector.fit(X)

        names = selector.get_feature_names_out()
        assert names == ["high_var", "medium_var"]


class TestANOVASelector:
    """Test ANOVASelector."""

    def test_initialization(self):
        """Test selector initialization."""
        selector = ANOVASelector(k=5, mode="classification")
        assert selector.k == 5
        assert selector.mode == "classification"
        assert not selector.is_fitted

    def test_fit_transform_classification(self):
        """Test fit-transform for classification."""
        X = pd.DataFrame(np.random.randn(100, 5), columns=["A", "B", "C", "D", "E"])
        y = pd.Series(np.random.choice([0, 1], 100))

        selector = ANOVASelector(k=3, mode="classification")
        result = selector.fit_transform(X, y)

        assert selector.is_fitted
        assert result.data.shape[1] == 3
        assert len(result.features_removed) == 2

    def test_fit_transform_regression(self):
        """Test fit-transform for regression."""
        X = pd.DataFrame(np.random.randn(100, 5), columns=["A", "B", "C", "D", "E"])
        y = pd.Series(np.random.randn(100))

        selector = ANOVASelector(k=3, mode="regression")
        result = selector.fit_transform(X, y)

        assert selector.is_fitted
        assert result.data.shape[1] == 3
        assert len(result.features_removed) == 2


class TestMutualInfoSelector:
    """Test MutualInfoSelector."""

    def test_initialization(self):
        """Test selector initialization."""
        selector = MutualInfoSelector(k=3, random_state=42)
        assert selector.k == 3
        assert selector.random_state == 42
        assert not selector.is_fitted

    def test_fit_transform(self):
        """Test fit-transform workflow."""
        X = pd.DataFrame(np.random.randn(100, 5), columns=["A", "B", "C", "D", "E"])
        y = pd.Series(np.random.choice([0, 1], 100))

        selector = MutualInfoSelector(k=3, random_state=42)
        result = selector.fit_transform(X, y)

        assert selector.is_fitted
        assert result.data.shape[1] == 3
        assert len(result.features_removed) == 2


class TestSelectPercentileSelector:
    """Test SelectPercentileSelector."""

    def test_initialization(self):
        """Test selector initialization."""
        selector = SelectPercentileSelector(percentile=50, score_func=f_classif)
        assert selector.percentile == 50
        assert selector.score_func == f_classif
        assert not selector.is_fitted

    def test_fit_transform(self):
        """Test fit-transform workflow."""
        X = pd.DataFrame(np.random.randn(100, 10), columns=[f"F{i}" for i in range(10)])
        y = pd.Series(np.random.choice([0, 1], 100))

        selector = SelectPercentileSelector(percentile=50, score_func=f_classif)
        result = selector.fit_transform(X, y)

        assert selector.is_fitted
        assert result.data.shape[1] == 5  # 50% of 10 features
        assert len(result.features_removed) == 5


class TestLassoSelector:
    """Test LassoSelector."""

    def test_initialization(self):
        """Test selector initialization."""
        selector = LassoSelector(alpha=0.1, mode="regression")
        assert selector.alpha == 0.1
        assert selector.mode == "regression"
        assert not selector.is_fitted

    def test_fit_transform_regression(self):
        """Test fit-transform for regression."""
        X = pd.DataFrame(np.random.randn(100, 5), columns=["A", "B", "C", "D", "E"])
        y = pd.Series(np.random.randn(100))

        selector = LassoSelector(alpha=0.1, mode="regression")
        result = selector.fit_transform(X, y)

        assert selector.is_fitted
        assert result.data.shape[1] <= 5  # Some features may be removed
        assert isinstance(result, TransformationResult)

    def test_fit_transform_classification(self):
        """Test fit-transform for classification."""
        X = pd.DataFrame(np.random.randn(100, 5), columns=["A", "B", "C", "D", "E"])
        y = pd.Series(np.random.choice([0, 1], 100))

        selector = LassoSelector(alpha=0.1, mode="classification")
        result = selector.fit_transform(X, y)

        assert selector.is_fitted
        assert result.data.shape[1] <= 5
        assert isinstance(result, TransformationResult)

    def test_get_coefficients(self):
        """Test get_coefficients method."""
        X = pd.DataFrame(np.random.randn(100, 5), columns=["A", "B", "C", "D", "E"])
        y = pd.Series(np.random.randn(100))

        selector = LassoSelector(alpha=0.1, mode="regression")
        selector.fit(X, y)

        coefficients = selector.get_coefficients()
        assert coefficients is not None
        assert len(coefficients) == 5


class TestRFESelector:
    """Test RFESelector."""

    def test_initialization(self):
        """Test selector initialization."""
        estimator = LinearRegression()
        selector = RFESelector(estimator=estimator, n_features_to_select=3)
        assert selector.n_features_to_select == 3
        assert selector.estimator == estimator
        assert not selector.is_fitted

    def test_fit_transform(self):
        """Test fit-transform workflow."""
        X = pd.DataFrame(np.random.randn(100, 5), columns=["A", "B", "C", "D", "E"])
        y = pd.Series(np.random.randn(100))

        selector = RFESelector(estimator=LinearRegression(), n_features_to_select=3)
        result = selector.fit_transform(X, y)

        assert selector.is_fitted
        assert result.data.shape[1] == 3
        assert len(result.features_removed) == 2

    def test_get_rankings(self):
        """Test get_rankings method."""
        X = pd.DataFrame(np.random.randn(100, 5), columns=["A", "B", "C", "D", "E"])
        y = pd.Series(np.random.randn(100))

        selector = RFESelector(estimator=LinearRegression(), n_features_to_select=3)
        selector.fit(X, y)

        rankings = selector.get_rankings()
        assert rankings is not None
        assert len(rankings) == 5


class TestRandomForestSelector:
    """Test RandomForestSelector."""

    def test_initialization(self):
        """Test selector initialization."""
        selector = RandomForestSelector(n_features_to_select=3, mode="classification")
        assert selector.n_features_to_select == 3
        assert selector.mode == "classification"
        assert not selector.is_fitted

    def test_fit_transform_classification(self):
        """Test fit-transform for classification."""
        X = pd.DataFrame(np.random.randn(100, 5), columns=["A", "B", "C", "D", "E"])
        y = pd.Series(np.random.choice([0, 1], 100))

        selector = RandomForestSelector(n_features_to_select=3, mode="classification")
        result = selector.fit_transform(X, y)

        assert selector.is_fitted
        assert result.data.shape[1] == 3
        assert len(result.features_removed) == 2

    def test_fit_transform_regression(self):
        """Test fit-transform for regression."""
        X = pd.DataFrame(np.random.randn(100, 5), columns=["A", "B", "C", "D", "E"])
        y = pd.Series(np.random.randn(100))

        selector = RandomForestSelector(n_features_to_select=3, mode="regression")
        result = selector.fit_transform(X, y)

        assert selector.is_fitted
        assert result.data.shape[1] == 3
        assert len(result.features_removed) == 2

    def test_get_feature_importances(self):
        """Test get_feature_importances method."""
        X = pd.DataFrame(np.random.randn(100, 5), columns=["A", "B", "C", "D", "E"])
        y = pd.Series(np.random.choice([0, 1], 100))

        selector = RandomForestSelector(n_features_to_select=3, mode="classification")
        selector.fit(X, y)

        importances = selector.get_feature_importances()
        assert importances is not None
        assert len(importances) == 5


class TestDropHighCorrelationSelector:
    """Test DropHighCorrelationSelector."""

    def test_initialization(self):
        """Test selector initialization."""
        selector = DropHighCorrelationSelector(threshold=0.8, method="pearson")
        assert selector.threshold == 0.8
        assert selector.method == "pearson"
        assert not selector.is_fitted

    def test_fit_transform(self):
        """Test fit-transform workflow."""
        # Create data with high correlation
        X = pd.DataFrame(
            {
                "A": [1, 2, 3, 4, 5],
                "B": [1.1, 2.1, 3.1, 4.1, 5.1],  # Highly correlated with A
                "C": [5, 4, 3, 2, 1],  # Not correlated
            }
        )

        selector = DropHighCorrelationSelector(threshold=0.8)
        result = selector.fit_transform(X)

        assert selector.is_fitted
        assert result.data.shape[1] <= 3  # Some features may be removed
        assert isinstance(result, TransformationResult)

    def test_get_correlation_matrix(self):
        """Test get_correlation_matrix method."""
        X = pd.DataFrame(
            {"A": [1, 2, 3, 4, 5], "B": [1.1, 2.1, 3.1, 4.1, 5.1], "C": [5, 4, 3, 2, 1]}
        )

        selector = DropHighCorrelationSelector(threshold=0.8)
        selector.fit(X)

        corr_matrix = selector.get_correlation_matrix()
        assert corr_matrix is not None
        assert corr_matrix.shape == (3, 3)

    def test_get_high_correlation_pairs(self):
        """Test get_high_correlation_pairs method."""
        X = pd.DataFrame(
            {"A": [1, 2, 3, 4, 5], "B": [1.1, 2.1, 3.1, 4.1, 5.1], "C": [5, 4, 3, 2, 1]}
        )

        selector = DropHighCorrelationSelector(threshold=0.8)
        selector.fit(X)

        pairs = selector.get_high_correlation_pairs()
        assert isinstance(pairs, list)


class TestDropMissingSelector:
    """Test DropMissingSelector."""

    def test_initialization(self):
        """Test selector initialization."""
        selector = DropMissingSelector(threshold=0.2)
        assert selector.threshold == 0.2
        assert not selector.is_fitted

    def test_fit_transform(self):
        """Test fit-transform workflow."""
        # Create data with missing values
        X = pd.DataFrame(
            {
                "A": [1, 2, np.nan, 4, 5],  # 20% missing
                "B": [1, np.nan, np.nan, np.nan, 5],  # 60% missing
                "C": [1, 2, 3, 4, 5],  # No missing
            }
        )

        selector = DropMissingSelector(threshold=0.3)
        result = selector.fit_transform(X)

        assert selector.is_fitted
        assert result.data.shape[1] == 2  # Should remove 'B'
        assert "B" not in result.data.columns
        assert "A" in result.data.columns
        assert "C" in result.data.columns

    def test_get_missing_ratios(self):
        """Test get_missing_ratios method."""
        X = pd.DataFrame(
            {"A": [1, 2, np.nan, 4, 5], "B": [1, np.nan, np.nan, np.nan, 5], "C": [1, 2, 3, 4, 5]}
        )

        selector = DropMissingSelector(threshold=0.3)
        selector.fit(X)

        ratios = selector.get_missing_ratios()
        assert ratios is not None
        assert len(ratios) == 3
        assert ratios["A"] == 0.2
        assert ratios["B"] == 0.6
        assert ratios["C"] == 0.0

    def test_get_missing_info(self):
        """Test get_missing_info method."""
        X = pd.DataFrame(
            {"A": [1, 2, np.nan, 4, 5], "B": [1, np.nan, np.nan, np.nan, 5], "C": [1, 2, 3, 4, 5]}
        )

        selector = DropMissingSelector(threshold=0.3)
        selector.fit(X)

        info = selector.get_missing_info()
        assert isinstance(info, list)
        assert len(info) == 3
        assert all("feature" in item for item in info)
        assert all("missing_count" in item for item in info)
        assert all("missing_ratio" in item for item in info)
        assert all("kept" in item for item in info)


class TestPCASelector:
    """Test PCASelector."""

    def test_initialization(self):
        """Test selector initialization."""
        selector = PCASelector(n_components=2, scale_features=True)
        assert selector.n_components == 2
        assert selector.scale_features == True
        assert not selector.is_fitted

    def test_fit_transform(self):
        """Test fit-transform workflow."""
        X = pd.DataFrame(np.random.randn(100, 5), columns=["A", "B", "C", "D", "E"])

        selector = PCASelector(n_components=3)
        result = selector.fit_transform(X)

        assert selector.is_fitted
        assert result.data.shape[1] == 3
        assert result.data.columns.tolist() == ["PC1", "PC2", "PC3"]
        assert len(result.features_removed) == 5  # All original features transformed
        assert len(result.features_added) == 3  # New components added

    def test_get_explained_variance_ratio(self):
        """Test get_explained_variance_ratio method."""
        X = pd.DataFrame(np.random.randn(100, 5), columns=["A", "B", "C", "D", "E"])

        selector = PCASelector(n_components=3)
        selector.fit(X)

        var_ratio = selector.get_explained_variance_ratio()
        assert var_ratio is not None
        assert len(var_ratio) == 3
        assert all(0 <= ratio <= 1 for ratio in var_ratio)

    def test_get_component_loadings(self):
        """Test get_component_loadings method."""
        X = pd.DataFrame(np.random.randn(100, 5), columns=["A", "B", "C", "D", "E"])

        selector = PCASelector(n_components=3)
        selector.fit(X)

        loadings = selector.get_component_loadings()
        assert loadings is not None
        assert loadings.shape == (5, 3)  # 5 original features, 3 components
        assert loadings.columns.tolist() == ["PC1", "PC2", "PC3"]
        assert loadings.index.tolist() == ["A", "B", "C", "D", "E"]

    def test_inverse_transform(self):
        """Test inverse_transform method."""
        X = pd.DataFrame(np.random.randn(100, 5), columns=["A", "B", "C", "D", "E"])

        selector = PCASelector(n_components=3)
        result = selector.fit_transform(X)

        # Inverse transform
        X_reconstructed = selector.inverse_transform(result.data)
        assert X_reconstructed.shape == X.shape
        assert X_reconstructed.columns.tolist() == X.columns.tolist()


class TestSelectorInterface:
    """Test that all selectors implement the BaseSelector interface correctly."""

    def test_all_selectors_inherit_from_base(self):
        """Test that all selectors inherit from BaseSelector."""
        selectors = [
            VarianceThresholdSelector,
            ANOVASelector,
            MutualInfoSelector,
            SelectPercentileSelector,
            LassoSelector,
            RFESelector,
            RandomForestSelector,
            DropHighCorrelationSelector,
            DropMissingSelector,
            PCASelector,
        ]

        for selector_class in selectors:
            assert issubclass(selector_class, BaseSelector)

    def test_all_selectors_have_required_methods(self):
        """Test that all selectors have required methods."""
        X = pd.DataFrame(np.random.randn(50, 3), columns=["A", "B", "C"])
        y_classification = pd.Series(np.random.choice([0, 1], 50))
        y_regression = pd.Series(np.random.randn(50))

        selectors = [
            VarianceThresholdSelector(),
            ANOVASelector(k=2),
            MutualInfoSelector(k=2),
            SelectPercentileSelector(percentile=50),
            LassoSelector(alpha=0.1, mode="classification"),
            RFESelector(estimator=LinearRegression(), n_features_to_select=2),
            RandomForestSelector(n_features_to_select=2),
            DropHighCorrelationSelector(),
            DropMissingSelector(),
            PCASelector(n_components=2),
        ]

        for selector in selectors:
            # Test required methods exist
            assert hasattr(selector, "fit")
            assert hasattr(selector, "transform")
            assert hasattr(selector, "fit_transform")
            assert hasattr(selector, "get_support")
            assert hasattr(selector, "get_feature_names_out")

            # Test they work
            if selector.__class__.__name__ in [
                "DropHighCorrelationSelector",
                "DropMissingSelector",
                "PCASelector",
            ]:
                # These don't require y
                result = selector.fit_transform(X)
            elif selector.__class__.__name__ == "LassoSelector":
                # Use classification target for LassoSelector in classification mode
                result = selector.fit_transform(X, y_classification)
            elif selector.__class__.__name__ == "RFESelector":
                # Use regression target for RFESelector with LinearRegression
                result = selector.fit_transform(X, y_regression)
            else:
                result = selector.fit_transform(X, y_classification)

            assert isinstance(result, TransformationResult)
            assert selector.is_fitted

            support = selector.get_support()
            assert isinstance(support, np.ndarray)

            names = selector.get_feature_names_out()
            assert isinstance(names, list)


class TestChiSquareSelector:
    """Tests for ChiSquareSelector."""
    
    def test_initialization(self):
        """Test ChiSquareSelector initialization."""
        selector = ChiSquareSelector(k=10)
        assert selector.k == 10
        assert not selector.is_fitted
    
    def test_fit_transform(self):
        """Test ChiSquareSelector fit and transform."""
        # Create non-negative test data
        np.random.seed(42)
        X = pd.DataFrame(
            np.abs(np.random.randn(100, 20)),
            columns=[f"feature_{i}" for i in range(20)]
        )
        y = pd.Series(np.random.randint(0, 3, 100))
        
        selector = ChiSquareSelector(k=10)
        result = selector.fit_transform(X, y)
        
        assert selector.is_fitted
        assert result.data.shape[1] == 10
        assert len(selector.get_scores()) == 20
    
    def test_negative_values_error(self):
        """Test that negative values raise an error."""
        X = pd.DataFrame({
            "feature_1": [-1, 0, 1, 2, 3],
            "feature_2": [1, 2, 3, 4, 5]
        })
        y = pd.Series([0, 1, 0, 1, 0])
        
        selector = ChiSquareSelector(k=1)
        
        with pytest.raises(ValueError, match="non-negative"):
            selector.fit(X, y)
    
    def test_get_support(self):
        """Test get_support method."""
        np.random.seed(42)
        X = pd.DataFrame(
            np.abs(np.random.randn(50, 15)),
            columns=[f"feature_{i}" for i in range(15)]
        )
        y = pd.Series(np.random.randint(0, 2, 50))
        
        selector = ChiSquareSelector(k=8)
        selector.fit(X, y)
        
        # Test boolean mask
        support_mask = selector.get_support(indices=False)
        assert isinstance(support_mask, np.ndarray)
        assert support_mask.dtype == bool
        assert support_mask.sum() == 8
        
        # Test indices
        support_indices = selector.get_support(indices=True)
        assert isinstance(support_indices, list)
        assert len(support_indices) == 8
    
    def test_scores_and_pvalues(self):
        """Test that scores and p-values are stored."""
        np.random.seed(42)
        X = pd.DataFrame(
            np.abs(np.random.randn(100, 20)),
            columns=[f"feature_{i}" for i in range(20)]
        )
        y = pd.Series(np.random.randint(0, 3, 100))
        
        selector = ChiSquareSelector(k=10)
        selector.fit(X, y)
        
        assert selector.scores_ is not None
        assert len(selector.scores_) == 20
        assert selector.p_values_ is not None
        assert len(selector.p_values_) == 20


class TestInformationGainSelector:
    """Tests for InformationGainSelector."""
    
    def test_initialization(self):
        """Test InformationGainSelector initialization."""
        selector = InformationGainSelector(k=15, mode="classification")
        assert selector.k == 15
        assert selector.mode == "classification"
        assert not selector.is_fitted
    
    def test_fit_transform_classification(self):
        """Test InformationGainSelector with classification data."""
        np.random.seed(42)
        X = pd.DataFrame(
            np.random.randn(100, 20),
            columns=[f"feature_{i}" for i in range(20)]
        )
        y = pd.Series(np.random.randint(0, 3, 100))
        
        selector = InformationGainSelector(k=12, mode="classification", random_state=42)
        result = selector.fit_transform(X, y)
        
        assert selector.is_fitted
        assert result.data.shape[1] == 12
        assert result.data.shape[0] == 100
    
    def test_fit_transform_regression(self):
        """Test InformationGainSelector with regression data."""
        np.random.seed(42)
        X = pd.DataFrame(
            np.random.randn(100, 20),
            columns=[f"feature_{i}" for i in range(20)]
        )
        y = pd.Series(np.random.randn(100))
        
        selector = InformationGainSelector(k=10, mode="regression", random_state=42)
        result = selector.fit_transform(X, y)
        
        assert selector.is_fitted
        assert result.data.shape[1] == 10
    
    def test_get_scores(self):
        """Test that information gain scores are stored."""
        np.random.seed(42)
        X = pd.DataFrame(
            np.random.randn(100, 15),
            columns=[f"feature_{i}" for i in range(15)]
        )
        y = pd.Series(np.random.randint(0, 2, 100))
        
        selector = InformationGainSelector(k=10, mode="classification", random_state=42)
        selector.fit(X, y)
        
        scores = selector.get_scores()
        assert scores is not None
        assert len(scores) == 15
        assert all(score >= 0 for score in scores)  # Information gain is non-negative
    
    def test_invalid_mode(self):
        """Test that invalid mode raises an error."""
        with pytest.raises(ValueError, match="Mode must be"):
            InformationGainSelector(k=10, mode="invalid")
    
    def test_deterministic_with_random_state(self):
        """Test that results are deterministic with random_state."""
        np.random.seed(42)
        X = pd.DataFrame(
            np.random.randn(100, 20),
            columns=[f"feature_{i}" for i in range(20)]
        )
        y = pd.Series(np.random.randint(0, 3, 100))
        
        # Run twice with same random_state
        selector1 = InformationGainSelector(k=10, mode="classification", random_state=42)
        selector1.fit(X, y)
        features1 = set(selector1.get_feature_names_out())
        
        selector2 = InformationGainSelector(k=10, mode="classification", random_state=42)
        selector2.fit(X, y)
        features2 = set(selector2.get_feature_names_out())
        
        assert features1 == features2


class TestReliefFSelector:
    """Tests for ReliefFSelector."""
    
    def test_initialization(self):
        """Test ReliefFSelector initialization."""
        selector = ReliefFSelector(k=10, n_neighbors=5)
        assert selector.k == 10
        assert selector.n_neighbors == 5
        assert not selector.is_fitted
    
    def test_fit_transform_classification(self):
        """Test ReliefFSelector with classification data."""
        np.random.seed(42)
        X = pd.DataFrame(
            np.random.randn(80, 15),
            columns=[f"feature_{i}" for i in range(15)]
        )
        y = pd.Series(np.random.randint(0, 3, 80))
        
        selector = ReliefFSelector(k=8, n_neighbors=10, random_state=42)
        result = selector.fit_transform(X, y)
        
        assert selector.is_fitted
        assert result.data.shape[1] == 8
        assert result.data.shape[0] == 80
    
    def test_fit_transform_regression(self):
        """Test ReliefFSelector with regression data."""
        np.random.seed(42)
        X = pd.DataFrame(
            np.random.randn(80, 15),
            columns=[f"feature_{i}" for i in range(15)]
        )
        y = pd.Series(np.random.randn(80))
        
        selector = ReliefFSelector(k=10, n_neighbors=8, random_state=42)
        result = selector.fit_transform(X, y)
        
        assert selector.is_fitted
        assert result.data.shape[1] == 10
    
    def test_get_scores(self):
        """Test that ReliefF scores are calculated."""
        np.random.seed(42)
        X = pd.DataFrame(
            np.random.randn(60, 12),
            columns=[f"feature_{i}" for i in range(12)]
        )
        y = pd.Series(np.random.randint(0, 2, 60))
        
        selector = ReliefFSelector(k=8, n_neighbors=10, random_state=42)
        selector.fit(X, y)
        
        scores = selector.get_scores()
        assert scores is not None
        assert len(scores) == 12
        # ReliefF scores should be finite
        assert all(np.isfinite(score) for score in scores)
    
    def test_with_n_samples_parameter(self):
        """Test using n_samples parameter."""
        np.random.seed(42)
        X = pd.DataFrame(
            np.random.randn(100, 15),
            columns=[f"feature_{i}" for i in range(15)]
        )
        y = pd.Series(np.random.randint(0, 3, 100))
        
        # Use only 50 samples for scoring
        selector = ReliefFSelector(k=10, n_neighbors=8, n_samples=50, random_state=42)
        result = selector.fit_transform(X, y)
        
        assert selector.is_fitted
        assert result.data.shape[1] == 10
    
    def test_get_support(self):
        """Test get_support method."""
        np.random.seed(42)
        X = pd.DataFrame(
            np.random.randn(60, 15),
            columns=[f"feature_{i}" for i in range(15)]
        )
        y = pd.Series(np.random.randint(0, 2, 60))
        
        selector = ReliefFSelector(k=7, n_neighbors=10, random_state=42)
        selector.fit(X, y)
        
        # Test boolean mask
        support_mask = selector.get_support(indices=False)
        assert isinstance(support_mask, np.ndarray)
        assert support_mask.dtype == bool
        assert support_mask.sum() == 7
        
        # Test indices
        support_indices = selector.get_support(indices=True)
        assert isinstance(support_indices, list)
        assert len(support_indices) == 7
    
    def test_metadata_stored(self):
        """Test that metadata is properly stored."""
        np.random.seed(42)
        X = pd.DataFrame(
            np.random.randn(60, 12),
            columns=[f"feature_{i}" for i in range(12)]
        )
        y = pd.Series(np.random.randint(0, 2, 60))
        
        selector = ReliefFSelector(k=8, n_neighbors=10, random_state=42)
        result = selector.fit_transform(X, y)
        
        assert "method" in result.metadata
        assert result.metadata["method"] == "relieff"
        assert "n_neighbors" in result.metadata
        assert result.metadata["n_neighbors"] == 10
