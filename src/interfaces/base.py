"""
Base interfaces and abstract classes for the feature selection system.

This module defines the fundamental contracts that all components must implement,
ensuring consistency and enabling proper dependency injection.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


@dataclass
class TransformationResult:
    """Result of a transformation operation."""

    data: pd.DataFrame
    metadata: Dict[str, Any]
    features_removed: List[str]
    features_added: List[str]
    transformation_time: float
    memory_usage: Optional[float] = None


@dataclass
class ModelResult:
    """Result of a model training or prediction operation."""

    predictions: Union[np.ndarray, pd.Series]
    metrics: Dict[str, float]
    model_metadata: Dict[str, Any]
    training_time: float
    memory_usage: Optional[float] = None


class BaseTransformer(ABC):
    """
    Abstract base class for all data transformers.

    All transformers must implement fit and transform methods,
    and provide proper logging and metadata.
    """

    def __init__(self, name: Optional[str] = None):
        self.name = name or self.__class__.__name__
        self.is_fitted = False
        self.metadata_: Dict[str, Any] = {}

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "BaseTransformer":
        """
        Fit the transformer to the data.

        Args:
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            Self for method chaining
        """
        pass

    @abstractmethod
    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data.

        Args:
            X: Feature matrix to transform

        Returns:
            TransformationResult with transformed data and metadata
        """
        pass

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> TransformationResult:
        """
        Fit the transformer and transform the data in one step.

        Args:
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            TransformationResult with transformed data and metadata
        """
        self.fit(X, y)
        return self.transform(X)

    @abstractmethod
    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """
        Get output feature names for transformation.

        Args:
            input_features: Input feature names

        Returns:
            List of output feature names
        """
        pass

    @property
    def feature_names_in_(self) -> List[str]:
        """Input feature names from fitting."""
        return self.metadata_.get("feature_names_in", [])


class BaseSelector(BaseTransformer):
    """
    Abstract base class for feature selectors.

    Feature selectors are transformers that select a subset of features.
    """

    @abstractmethod
    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """
        Get a mask or indices of selected features.

        Args:
            indices: If True, return indices; if False, return boolean mask

        Returns:
            Boolean mask or indices of selected features
        """
        pass

    @property
    def n_features_in_(self) -> int:
        """Number of input features."""
        return len(self.feature_names_in_)

    @property
    def n_features_out_(self) -> int:
        """Number of output features."""
        return len(self.get_feature_names_out())


class BaseModel(ABC):
    """
    Abstract base class for all models.

    Models handle training, prediction, and evaluation.
    """

    def __init__(self, name: Optional[str] = None):
        self.name = name or self.__class__.__name__
        self.is_fitted = False
        self.metadata_: Dict[str, Any] = {}

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseModel":
        """
        Fit the model to the data.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            Self for method chaining
        """
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions on new data.

        Args:
            X: Feature matrix

        Returns:
            Predictions
        """
        pass

    @abstractmethod
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        Evaluate the model performance.

        Args:
            X: Feature matrix
            y: True target values

        Returns:
            Dictionary of evaluation metrics
        """
        pass

    @property
    def model_type(self) -> str:
        """Type of model (classification, regression, etc.)."""
        return self.metadata_.get("model_type", "unknown")


class BaseExperiment(ABC):
    """
    Abstract base class for experiments.

    Experiments define a complete workflow from data to results.
    """

    def __init__(self, name: str):
        self.name = name
        self.metadata_: Dict[str, Any] = {}
        self.results_: Dict[str, Any] = {}

    @abstractmethod
    def run(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """
        Run the experiment.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            Dictionary of experiment results
        """
        pass

    @abstractmethod
    def validate(self) -> bool:
        """
        Validate the experiment configuration.

        Returns:
            True if valid, False otherwise
        """
        pass

    @property
    def is_complete(self) -> bool:
        """Whether the experiment has been completed."""
        return bool(self.results_)
