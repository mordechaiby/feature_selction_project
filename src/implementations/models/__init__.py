"""
Model implementations for the feature selection system.

This module contains concrete implementations of machine learning models
that implement the BaseModel interface.
"""

from .classification import (
    LogisticRegressionModel,
    RandomForestClassificationModel,
    RandomForestModel,
)
from .regression import LinearRegressionModel, RandomForestRegressionModel, RidgeRegressionModel

__all__ = [
    # Regression models
    "LinearRegressionModel",
    "RidgeRegressionModel",
    "RandomForestRegressionModel",
    # Classification models
    "LogisticRegressionModel",
    "RandomForestClassificationModel",
    "RandomForestModel",  # Alias for backward compatibility
]
