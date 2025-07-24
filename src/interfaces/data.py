"""
Data interfaces for the feature selection system.

This module defines interfaces for data loading, validation, and preprocessing.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


class DataType(Enum):
    """Enumeration of supported data types."""

    CONTINUOUS = "continuous"
    CATEGORICAL = "categorical"
    BINARY = "binary"
    ORDINAL = "ordinal"
    TEXT = "text"
    DATETIME = "datetime"


class TaskType(Enum):
    """Enumeration of supported task types."""

    REGRESSION = "regression"
    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    MULTILABEL_CLASSIFICATION = "multilabel_classification"


@dataclass
class DataSchema:
    """Schema definition for a dataset."""

    feature_names: List[str]
    feature_types: Dict[str, DataType]
    target_name: Optional[str]
    target_type: Optional[DataType]
    task_type: Optional[TaskType]
    sample_size: int
    feature_count: int
    missing_values: Dict[str, float]  # Column name -> missing percentage
    metadata: Dict[str, Any]


@dataclass
class ValidationResult:
    """Result of data validation."""

    is_valid: bool
    errors: List[str]
    warnings: List[str]
    schema: Optional[DataSchema]
    recommendations: List[str]


class DataLoader(ABC):
    """
    Abstract base class for data loaders.

    Data loaders handle loading data from various sources and formats.
    """

    @abstractmethod
    def load(self, source: str, **kwargs) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """
        Load data from a source.

        Args:
            source: Path or identifier of the data source
            **kwargs: Additional parameters for loading

        Returns:
            Tuple of (features, target) where target may be None
        """
        pass

    @abstractmethod
    def get_schema(self) -> DataSchema:
        """
        Get the schema of the loaded data.

        Returns:
            DataSchema object describing the data structure
        """
        pass

    @abstractmethod
    def validate_source(self, source: str) -> bool:
        """
        Validate that the data source is accessible and valid.

        Args:
            source: Path or identifier of the data source

        Returns:
            True if valid, False otherwise
        """
        pass


class DataValidator(ABC):
    """
    Abstract base class for data validators.

    Data validators check data quality and compatibility.
    """

    @abstractmethod
    def validate(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None, schema: Optional[DataSchema] = None
    ) -> ValidationResult:
        """
        Validate data quality and structure.

        Args:
            X: Feature matrix
            y: Target vector (optional)
            schema: Expected schema (optional)

        Returns:
            ValidationResult with validation details
        """
        pass

    @abstractmethod
    def infer_schema(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> DataSchema:
        """
        Infer schema from data.

        Args:
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            Inferred DataSchema
        """
        pass

    @abstractmethod
    def check_compatibility(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None, task_type: Optional[TaskType] = None
    ) -> ValidationResult:
        """
        Check if data is compatible with a specific task type.

        Args:
            X: Feature matrix
            y: Target vector (optional)
            task_type: Type of task to check compatibility for

        Returns:
            ValidationResult with compatibility details
        """
        pass


class DataPreprocessor(ABC):
    """
    Abstract base class for data preprocessors.

    Data preprocessors handle cleaning and preparation of raw data.
    """

    @abstractmethod
    def preprocess(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """
        Preprocess the data.

        Args:
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            Tuple of (preprocessed_X, preprocessed_y)
        """
        pass

    @abstractmethod
    def get_preprocessing_steps(self) -> List[str]:
        """
        Get list of preprocessing steps that will be applied.

        Returns:
            List of preprocessing step names
        """
        pass
