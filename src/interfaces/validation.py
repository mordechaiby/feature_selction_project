"""
Validation interfaces for the feature selection system.

This module defines interfaces for data validation, temporal validation,
and model-type-aware processing.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import pandas as pd

from .data import DataSchema, TaskType, ValidationResult


class ValidationLevel(Enum):
    """Validation strictness levels."""

    STRICT = "strict"
    MODERATE = "moderate"
    LENIENT = "lenient"


class TemporalValidationType(Enum):
    """Types of temporal validation."""

    FORWARD_CHAINING = "forward_chaining"
    SLIDING_WINDOW = "sliding_window"
    EXPANDING_WINDOW = "expanding_window"
    BLOCKED_TIME_SERIES = "blocked_time_series"


@dataclass
class ValidationRule:
    """Definition of a validation rule."""

    name: str
    description: str
    rule_func: Callable[[pd.DataFrame, Optional[pd.Series]], ValidationResult]
    level: ValidationLevel
    applies_to: List[TaskType]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TemporalSplit:
    """Definition of a temporal data split."""

    train_start: datetime
    train_end: datetime
    val_start: datetime
    val_end: datetime
    test_start: Optional[datetime] = None
    test_end: Optional[datetime] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelTypeCompatibility:
    """Compatibility information for model types."""

    model_type: str
    compatible_data_types: List[str]
    required_preprocessing: List[str]
    incompatible_selectors: List[str]
    recommended_selectors: List[str]
    constraints: Dict[str, Any] = field(default_factory=dict)


class ValidationStrategy(ABC):
    """
    Abstract base class for validation strategies.

    Validation strategies define how data should be validated.
    """

    def __init__(
        self,
        level: ValidationLevel = ValidationLevel.MODERATE,
        rules: Optional[List[ValidationRule]] = None,
    ):
        self.level = level
        self.rules = rules or []
        self.metadata: Dict[str, Any] = {}

    @abstractmethod
    def validate(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None, schema: Optional[DataSchema] = None
    ) -> ValidationResult:
        """
        Validate data according to the strategy.

        Args:
            X: Feature matrix
            y: Target vector (optional)
            schema: Data schema (optional)

        Returns:
            ValidationResult with validation details
        """
        pass

    @abstractmethod
    def add_rule(self, rule: ValidationRule) -> None:
        """
        Add a validation rule to the strategy.

        Args:
            rule: Validation rule to add
        """
        pass

    @abstractmethod
    def remove_rule(self, rule_name: str) -> bool:
        """
        Remove a validation rule from the strategy.

        Args:
            rule_name: Name of the rule to remove

        Returns:
            True if removed, False if not found
        """
        pass

    @abstractmethod
    def get_applicable_rules(self, task_type: TaskType) -> List[ValidationRule]:
        """
        Get rules applicable to a specific task type.

        Args:
            task_type: Type of task

        Returns:
            List of applicable validation rules
        """
        pass


class TemporalValidator(ABC):
    """
    Abstract base class for temporal validation.

    Temporal validators handle time-aware validation and splitting.
    """

    def __init__(
        self,
        validation_type: TemporalValidationType = TemporalValidationType.FORWARD_CHAINING,
        time_column: str = "timestamp",
        min_train_size: Optional[int] = None,
        max_train_size: Optional[int] = None,
    ):
        self.validation_type = validation_type
        self.time_column = time_column
        self.min_train_size = min_train_size
        self.max_train_size = max_train_size
        self.metadata: Dict[str, Any] = {}

    @abstractmethod
    def create_temporal_splits(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None, n_splits: int = 5
    ) -> List[TemporalSplit]:
        """
        Create temporal splits for validation.

        Args:
            X: Feature matrix with time information
            y: Target vector (optional)
            n_splits: Number of splits to create

        Returns:
            List of temporal splits
        """
        pass

    @abstractmethod
    def validate_temporal_consistency(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> ValidationResult:
        """
        Validate temporal consistency of the data.

        Args:
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            ValidationResult with temporal validation details
        """
        pass

    @abstractmethod
    def check_data_leakage(
        self, X_train: pd.DataFrame, X_val: pd.DataFrame, split: TemporalSplit
    ) -> ValidationResult:
        """
        Check for data leakage in temporal splits.

        Args:
            X_train: Training data
            X_val: Validation data
            split: Temporal split information

        Returns:
            ValidationResult with leakage check results
        """
        pass

    @abstractmethod
    def get_split_statistics(self, splits: List[TemporalSplit]) -> Dict[str, Any]:
        """
        Get statistics about temporal splits.

        Args:
            splits: List of temporal splits

        Returns:
            Dictionary with split statistics
        """
        pass


class ModelTypeValidator(ABC):
    """
    Abstract base class for model-type-aware validation.

    Model type validators ensure compatibility between data, selectors, and models.
    """

    def __init__(self, compatibility_rules: Optional[List[ModelTypeCompatibility]] = None):
        self.compatibility_rules = compatibility_rules or []
        self.metadata: Dict[str, Any] = {}

    @abstractmethod
    def validate_model_compatibility(
        self, model_type: str, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> ValidationResult:
        """
        Validate compatibility between model type and data.

        Args:
            model_type: Type of model
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            ValidationResult with compatibility details
        """
        pass

    @abstractmethod
    def validate_selector_compatibility(
        self, selector_name: str, model_type: str, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> ValidationResult:
        """
        Validate compatibility between selector and model type.

        Args:
            selector_name: Name of the selector
            model_type: Type of model
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            ValidationResult with compatibility details
        """
        pass

    @abstractmethod
    def get_recommended_selectors(
        self, model_type: str, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> List[str]:
        """
        Get recommended selectors for a model type and data.

        Args:
            model_type: Type of model
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            List of recommended selector names
        """
        pass

    @abstractmethod
    def get_required_preprocessing(
        self, model_type: str, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> List[str]:
        """
        Get required preprocessing steps for a model type.

        Args:
            model_type: Type of model
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            List of required preprocessing step names
        """
        pass

    @abstractmethod
    def add_compatibility_rule(self, rule: ModelTypeCompatibility) -> None:
        """
        Add a model type compatibility rule.

        Args:
            rule: Compatibility rule to add
        """
        pass

    @abstractmethod
    def remove_compatibility_rule(self, model_type: str) -> bool:
        """
        Remove a compatibility rule for a model type.

        Args:
            model_type: Type of model

        Returns:
            True if removed, False if not found
        """
        pass


class CrossValidator(ABC):
    """
    Abstract base class for cross-validation strategies.

    Cross validators handle different validation strategies for model evaluation.
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state: Optional[int] = None):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state
        self.metadata: Dict[str, Any] = {}

    @abstractmethod
    def split(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None, groups: Optional[pd.Series] = None
    ) -> List[Tuple[pd.Index, pd.Index]]:
        """
        Generate train/validation splits.

        Args:
            X: Feature matrix
            y: Target vector (optional)
            groups: Group labels (optional)

        Returns:
            List of (train_indices, val_indices) tuples
        """
        pass

    @abstractmethod
    def validate_split_strategy(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> ValidationResult:
        """
        Validate that the split strategy is appropriate for the data.

        Args:
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            ValidationResult with validation details
        """
        pass

    @abstractmethod
    def get_split_statistics(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> Dict[str, Any]:
        """
        Get statistics about the splits.

        Args:
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            Dictionary with split statistics
        """
        pass


class ConsistencyValidator(ABC):
    """
    Abstract base class for consistency validation.

    Consistency validators check for data consistency across different stages.
    """

    @abstractmethod
    def validate_feature_consistency(
        self, X_before: pd.DataFrame, X_after: pd.DataFrame, transformation_name: str
    ) -> ValidationResult:
        """
        Validate feature consistency before and after transformation.

        Args:
            X_before: Data before transformation
            X_after: Data after transformation
            transformation_name: Name of the transformation

        Returns:
            ValidationResult with consistency details
        """
        pass

    @abstractmethod
    def validate_target_consistency(
        self, y_before: pd.Series, y_after: pd.Series, transformation_name: str
    ) -> ValidationResult:
        """
        Validate target consistency before and after transformation.

        Args:
            y_before: Target before transformation
            y_after: Target after transformation
            transformation_name: Name of the transformation

        Returns:
            ValidationResult with consistency details
        """
        pass

    @abstractmethod
    def validate_index_consistency(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> ValidationResult:
        """
        Validate index consistency between features and target.

        Args:
            X: Feature matrix
            y: Target vector (optional)

        Returns:
            ValidationResult with index consistency details
        """
        pass

    @abstractmethod
    def validate_schema_consistency(
        self, schema_expected: DataSchema, schema_actual: DataSchema
    ) -> ValidationResult:
        """
        Validate consistency between expected and actual schemas.

        Args:
            schema_expected: Expected data schema
            schema_actual: Actual data schema

        Returns:
            ValidationResult with schema consistency details
        """
        pass
