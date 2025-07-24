"""
Unit tests for base interfaces.

This module tests the abstract base classes and interface contracts.
"""

from abc import ABC
from typing import Any, Dict, List, Optional
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from src.interfaces.base import (
    BaseExperiment,
    BaseModel,
    BaseSelector,
    BaseTransformer,
    ModelResult,
    TransformationResult,
)


class TestTransformationResult:
    """Test TransformationResult dataclass."""

    def test_transformation_result_creation(self, sample_continuous_data):
        """Test creating a TransformationResult."""
        result = TransformationResult(
            data=sample_continuous_data,
            metadata={"test": True},
            features_removed=["feature_1"],
            features_added=["new_feature"],
            transformation_time=0.5,
            memory_usage=100.0,
        )

        assert result.data is sample_continuous_data
        assert result.metadata == {"test": True}
        assert result.features_removed == ["feature_1"]
        assert result.features_added == ["new_feature"]
        assert result.transformation_time == 0.5
        assert result.memory_usage == 100.0

    def test_transformation_result_optional_fields(self, sample_continuous_data):
        """Test TransformationResult with optional fields."""
        result = TransformationResult(
            data=sample_continuous_data,
            metadata={},
            features_removed=[],
            features_added=[],
            transformation_time=0.1,
        )

        assert result.memory_usage is None


class TestModelResult:
    """Test ModelResult dataclass."""

    def test_model_result_creation(self, sample_target_regression):
        """Test creating a ModelResult."""
        predictions = np.random.normal(0, 1, 100)
        result = ModelResult(
            predictions=predictions,
            metrics={"r2": 0.8, "mse": 0.2},
            model_metadata={"model_type": "linear"},
            training_time=1.0,
            memory_usage=50.0,
        )

        assert np.array_equal(result.predictions, predictions)
        assert result.metrics == {"r2": 0.8, "mse": 0.2}
        assert result.model_metadata == {"model_type": "linear"}
        assert result.training_time == 1.0
        assert result.memory_usage == 50.0


class TestBaseTransformer:
    """Test BaseTransformer abstract base class."""

    def test_base_transformer_is_abstract(self):
        """Test that BaseTransformer cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseTransformer()

    def test_base_transformer_initialization(self):
        """Test BaseTransformer initialization through subclass."""

        class ConcreteTransformer(BaseTransformer):
            def fit(self, X, y=None):
                return self

            def transform(self, X):
                return TransformationResult(
                    data=X,
                    metadata={},
                    features_removed=[],
                    features_added=[],
                    transformation_time=0.1,
                )

            def get_feature_names_out(self, input_features=None):
                return input_features or []

        transformer = ConcreteTransformer()
        assert transformer.name == "ConcreteTransformer"
        assert transformer.is_fitted is False
        assert transformer.metadata_ == {}

        # Test with custom name
        transformer_named = ConcreteTransformer(name="CustomName")
        assert transformer_named.name == "CustomName"

    def test_base_transformer_fit_transform(self, sample_continuous_data):
        """Test BaseTransformer fit_transform method."""

        class ConcreteTransformer(BaseTransformer):
            def fit(self, X, y=None):
                self.is_fitted = True
                self.metadata_["feature_names_in"] = list(X.columns)
                return self

            def transform(self, X):
                return TransformationResult(
                    data=X,
                    metadata={"transformed": True},
                    features_removed=[],
                    features_added=[],
                    transformation_time=0.1,
                )

            def get_feature_names_out(self, input_features=None):
                return self.metadata_.get("feature_names_in", [])

        transformer = ConcreteTransformer()
        result = transformer.fit_transform(sample_continuous_data)

        assert transformer.is_fitted is True
        assert isinstance(result, TransformationResult)
        assert result.metadata["transformed"] is True
        assert transformer.feature_names_in_ == list(sample_continuous_data.columns)

    def test_base_transformer_abstract_methods(self):
        """Test that abstract methods must be implemented."""

        class IncompleteTransformer(BaseTransformer):
            def fit(self, X, y=None):
                return self

            # Missing transform and get_feature_names_out methods

        with pytest.raises(TypeError):
            IncompleteTransformer()


class TestBaseSelector:
    """Test BaseSelector abstract base class."""

    def test_base_selector_is_abstract(self):
        """Test that BaseSelector cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseSelector()

    def test_base_selector_properties(self, sample_continuous_data):
        """Test BaseSelector properties."""

        class ConcreteSelector(BaseSelector):
            def __init__(self):
                super().__init__()
                self.support_mask = None

            def fit(self, X, y=None):
                self.is_fitted = True
                self.metadata_["feature_names_in"] = list(X.columns)
                self.support_mask = np.array([True, False, True, False, True])
                return self

            def transform(self, X):
                selected_features = X.iloc[:, self.support_mask]
                return TransformationResult(
                    data=selected_features,
                    metadata={"selected_features": self.support_mask.sum()},
                    features_removed=[],
                    features_added=[],
                    transformation_time=0.1,
                )

            def get_support(self, indices=False):
                if indices:
                    return np.where(self.support_mask)[0]
                return self.support_mask

            def get_feature_names_out(self, input_features=None):
                if input_features is None:
                    input_features = self.feature_names_in_
                return [f for i, f in enumerate(input_features) if self.support_mask[i]]

        selector = ConcreteSelector()
        selector.fit(sample_continuous_data)

        assert selector.n_features_in_ == 5
        assert selector.n_features_out_ == 3

        support_mask = selector.get_support()
        assert isinstance(support_mask, np.ndarray)
        assert support_mask.sum() == 3

        support_indices = selector.get_support(indices=True)
        assert isinstance(support_indices, np.ndarray)
        assert len(support_indices) == 3


class TestBaseModel:
    """Test BaseModel abstract base class."""

    def test_base_model_is_abstract(self):
        """Test that BaseModel cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseModel()

    def test_base_model_initialization(self):
        """Test BaseModel initialization through subclass."""

        class ConcreteModel(BaseModel):
            def fit(self, X, y):
                return self

            def predict(self, X):
                return np.random.normal(0, 1, len(X))

            def evaluate(self, X, y):
                return {"r2": 0.8, "mse": 0.2}

        model = ConcreteModel()
        assert model.name == "ConcreteModel"
        assert model.is_fitted is False
        assert model.metadata_ == {}
        assert model.model_type == "unknown"

        # Test with custom name
        model_named = ConcreteModel(name="CustomModel")
        assert model_named.name == "CustomModel"

    def test_base_model_methods(self, sample_continuous_data, sample_target_regression):
        """Test BaseModel methods."""

        class ConcreteModel(BaseModel):
            def fit(self, X, y):
                self.is_fitted = True
                self.metadata_["model_type"] = "regression"
                return self

            def predict(self, X):
                return np.random.normal(0, 1, len(X))

            def evaluate(self, X, y):
                return {"r2": 0.8, "mse": 0.2}

        model = ConcreteModel()
        model.fit(sample_continuous_data, sample_target_regression)

        assert model.is_fitted is True
        assert model.model_type == "regression"

        predictions = model.predict(sample_continuous_data)
        assert len(predictions) == len(sample_continuous_data)

        metrics = model.evaluate(sample_continuous_data, sample_target_regression)
        assert "r2" in metrics
        assert "mse" in metrics


class TestBaseExperiment:
    """Test BaseExperiment abstract base class."""

    def test_base_experiment_is_abstract(self):
        """Test that BaseExperiment cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseExperiment("test")

    def test_base_experiment_initialization(self):
        """Test BaseExperiment initialization through subclass."""

        class ConcreteExperiment(BaseExperiment):
            def run(self, X, y):
                self.results_ = {"success": True}
                return self.results_

            def validate(self):
                return True

        experiment = ConcreteExperiment("test_experiment")
        assert experiment.name == "test_experiment"
        assert experiment.metadata_ == {}
        assert experiment.results_ == {}
        assert experiment.is_complete is False

    def test_base_experiment_properties(self, sample_continuous_data, sample_target_regression):
        """Test BaseExperiment properties."""

        class ConcreteExperiment(BaseExperiment):
            def run(self, X, y):
                self.results_ = {"metrics": {"r2": 0.8}}
                return self.results_

            def validate(self):
                return True

        experiment = ConcreteExperiment("test_experiment")

        # Before running
        assert experiment.is_complete is False

        # After running
        experiment.run(sample_continuous_data, sample_target_regression)
        assert experiment.is_complete is True
        assert experiment.results_["metrics"]["r2"] == 0.8


@pytest.mark.interface
class TestInterfaceContracts:
    """Test interface contracts and inheritance."""

    def test_all_interfaces_are_abstract(self):
        """Test that all base interfaces are abstract."""
        abstract_classes = [BaseTransformer, BaseSelector, BaseModel, BaseExperiment]

        for cls in abstract_classes:
            assert issubclass(cls, ABC)
            with pytest.raises(TypeError):
                cls() if cls != BaseExperiment else cls("test")

    def test_inheritance_chain(self):
        """Test inheritance relationships."""
        assert issubclass(BaseSelector, BaseTransformer)
        assert issubclass(BaseTransformer, ABC)
        assert issubclass(BaseModel, ABC)
        assert issubclass(BaseExperiment, ABC)

    def test_method_signatures(self):
        """Test that abstract methods have correct signatures."""
        # This is more of a documentation test
        # In practice, mypy would catch signature mismatches

        # BaseTransformer methods
        assert hasattr(BaseTransformer, "fit")
        assert hasattr(BaseTransformer, "transform")
        assert hasattr(BaseTransformer, "fit_transform")
        assert hasattr(BaseTransformer, "get_feature_names_out")

        # BaseSelector methods (inherits from BaseTransformer)
        assert hasattr(BaseSelector, "get_support")

        # BaseModel methods
        assert hasattr(BaseModel, "fit")
        assert hasattr(BaseModel, "predict")
        assert hasattr(BaseModel, "evaluate")

        # BaseExperiment methods
        assert hasattr(BaseExperiment, "run")
        assert hasattr(BaseExperiment, "validate")


@pytest.mark.unit
@pytest.mark.interface
class TestInterfaceUsage:
    """Test proper usage of interfaces."""

    def test_transformer_workflow(self, sample_continuous_data):
        """Test typical transformer workflow."""

        class TestTransformer(BaseTransformer):
            def fit(self, X, y=None):
                self.is_fitted = True
                self.metadata_["feature_names_in"] = list(X.columns)
                return self

            def transform(self, X):
                # Simple transformation: remove first column
                transformed_data = X.iloc[:, 1:]
                return TransformationResult(
                    data=transformed_data,
                    metadata={"transformation": "remove_first_column"},
                    features_removed=[X.columns[0]],
                    features_added=[],
                    transformation_time=0.1,
                )

            def get_feature_names_out(self, input_features=None):
                if input_features is None:
                    input_features = self.feature_names_in_
                return input_features[1:]

        transformer = TestTransformer()

        # Test fit
        transformer.fit(sample_continuous_data)
        assert transformer.is_fitted is True

        # Test transform
        result = transformer.transform(sample_continuous_data)
        assert isinstance(result, TransformationResult)
        assert result.data.shape[1] == sample_continuous_data.shape[1] - 1
        assert len(result.features_removed) == 1

        # Test fit_transform
        result2 = transformer.fit_transform(sample_continuous_data)
        assert result2.data.shape == result.data.shape

    def test_selector_workflow(self, sample_continuous_data, sample_target_regression):
        """Test typical selector workflow."""

        class TestSelector(BaseSelector):
            def __init__(self, k=2):
                super().__init__()
                self.k = k
                self.support_mask = None

            def fit(self, X, y=None):
                self.is_fitted = True
                self.metadata_["feature_names_in"] = list(X.columns)
                # Select first k features
                self.support_mask = np.array([i < self.k for i in range(len(X.columns))])
                return self

            def transform(self, X):
                selected_data = X.iloc[:, self.support_mask]
                return TransformationResult(
                    data=selected_data,
                    metadata={"selected_features": self.support_mask.sum()},
                    features_removed=[
                        f for i, f in enumerate(X.columns) if not self.support_mask[i]
                    ],
                    features_added=[],
                    transformation_time=0.1,
                )

            def get_support(self, indices=False):
                if indices:
                    return np.where(self.support_mask)[0]
                return self.support_mask

            def get_feature_names_out(self, input_features=None):
                if input_features is None:
                    input_features = self.feature_names_in_
                return [f for i, f in enumerate(input_features) if self.support_mask[i]]

        selector = TestSelector(k=3)
        selector.fit(sample_continuous_data, sample_target_regression)

        assert selector.n_features_in_ == 5
        assert selector.n_features_out_ == 3

        result = selector.transform(sample_continuous_data)
        assert result.data.shape[1] == 3
        assert len(result.features_removed) == 2

    def test_model_workflow(self, sample_continuous_data, sample_target_regression):
        """Test typical model workflow."""

        class TestModel(BaseModel):
            def fit(self, X, y):
                self.is_fitted = True
                self.metadata_["model_type"] = "regression"
                self.metadata_["n_features"] = X.shape[1]
                return self

            def predict(self, X):
                # Simple prediction: return mean of features
                return X.mean(axis=1).values

            def evaluate(self, X, y):
                predictions = self.predict(X)
                mse = np.mean((predictions - y) ** 2)
                return {"mse": mse, "r2": 0.8}

        model = TestModel()
        model.fit(sample_continuous_data, sample_target_regression)

        assert model.is_fitted is True
        assert model.model_type == "regression"

        predictions = model.predict(sample_continuous_data)
        assert len(predictions) == len(sample_continuous_data)

        metrics = model.evaluate(sample_continuous_data, sample_target_regression)
        assert "mse" in metrics
        assert "r2" in metrics
