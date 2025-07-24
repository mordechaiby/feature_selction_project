"""
Classification model implementations for the feature selection system.

This module contains concrete implementations of classification models
that implement the BaseModel interface.
"""

import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from src.interfaces.base import BaseModel


class LogisticRegressionModel(BaseModel):
    """
    Logistic regression model implementation.

    This model uses logistic regression for binary and multiclass classification.

    Parameters:
        penalty (str): Regularization penalty ('l1', 'l2', 'elasticnet', 'none').
        C (float): Inverse of regularization strength.
        solver (str): Algorithm to use in the optimization problem.
        max_iter (int): Maximum number of iterations.
        random_state (int, optional): Random state for reproducibility.
        normalize (bool): Whether to normalize the features before fitting.
        name (str, optional): Name for the model instance.

    Attributes:
        penalty (str): Regularization penalty.
        C (float): Regularization strength.
        solver (str): Optimization algorithm.
        model: The underlying sklearn LogisticRegression model.
        scaler: StandardScaler for feature normalization.
        label_encoder: LabelEncoder for target encoding.
        feature_names (List[str]): Names of input features.
        classes (List): Unique classes in the target.
    """

    def __init__(
        self,
        penalty: str = "l2",
        C: float = 1.0,
        solver: str = "lbfgs",
        max_iter: int = 1000,
        random_state: Optional[int] = None,
        normalize: bool = False,
        name: Optional[str] = None,
    ):
        super().__init__(name)
        self.penalty = penalty
        self.C = C
        self.solver = solver
        self.max_iter = max_iter
        self.random_state = random_state
        self.normalize = normalize

        self.model = LogisticRegression(
            penalty=penalty, C=C, solver=solver, max_iter=max_iter, random_state=random_state
        )
        self.scaler = StandardScaler() if normalize else None
        self.label_encoder = LabelEncoder()
        self.feature_names: List[str] = []
        self.classes: List = []

        # Set model metadata
        self.metadata_["model_type"] = "classification"
        self.metadata_["algorithm"] = "logistic_regression"
        self.metadata_["penalty"] = penalty
        self.metadata_["C"] = C
        self.metadata_["solver"] = solver
        self.metadata_["max_iter"] = max_iter
        self.metadata_["random_state"] = random_state
        self.metadata_["normalize"] = normalize

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LogisticRegressionModel":
        """
        Fit the logistic regression model.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            Self for method chaining
        """
        start_time = time.time()

        # Store feature names
        self.feature_names = list(X.columns)
        self.metadata_["feature_names"] = self.feature_names
        self.metadata_["n_features"] = X.shape[1]
        self.metadata_["n_samples"] = X.shape[0]

        # Encode target labels
        y_encoded = self.label_encoder.fit_transform(y)
        self.classes = self.label_encoder.classes_.tolist()
        self.metadata_["classes"] = self.classes
        self.metadata_["n_classes"] = len(self.classes)

        # Prepare data
        X_processed = X.copy()
        if self.normalize and self.scaler is not None:
            X_processed = pd.DataFrame(
                self.scaler.fit_transform(X_processed), columns=X.columns, index=X.index
            )

        # Fit model
        self.model.fit(X_processed, y_encoded)

        # Store training metadata
        if hasattr(self.model, "coef_"):
            self.metadata_["coefficients"] = self.model.coef_.tolist()
        if hasattr(self.model, "intercept_"):
            self.metadata_["intercept"] = self.model.intercept_.tolist()
        self.metadata_["fit_time"] = time.time() - start_time

        # Calculate training metrics
        y_pred = self.model.predict(X_processed)
        y_pred_original = self.label_encoder.inverse_transform(y_pred)

        self.metadata_["training_accuracy"] = accuracy_score(y, y_pred_original)
        if len(self.classes) == 2:
            # Binary classification metrics
            y_pred_proba = self.model.predict_proba(X_processed)[:, 1]
            self.metadata_["training_auc"] = roc_auc_score(y_encoded, y_pred_proba)
            self.metadata_["training_precision"] = precision_score(y, y_pred_original)
            self.metadata_["training_recall"] = recall_score(y, y_pred_original)
            self.metadata_["training_f1"] = f1_score(y, y_pred_original)
        else:
            # Multiclass classification metrics
            self.metadata_["training_precision"] = precision_score(
                y, y_pred_original, average="weighted"
            )
            self.metadata_["training_recall"] = recall_score(y, y_pred_original, average="weighted")
            self.metadata_["training_f1"] = f1_score(y, y_pred_original, average="weighted")

        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions on new data.

        Args:
            X: Feature matrix

        Returns:
            Predictions in original label format
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        # Prepare data
        X_processed = X.copy()
        if self.normalize and self.scaler is not None:
            X_processed = pd.DataFrame(
                self.scaler.transform(X_processed), columns=X.columns, index=X.index
            )

        # Make predictions and convert back to original labels
        y_pred_encoded = self.model.predict(X_processed)
        return self.label_encoder.inverse_transform(y_pred_encoded)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities.

        Args:
            X: Feature matrix

        Returns:
            Class probabilities
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        # Prepare data
        X_processed = X.copy()
        if self.normalize and self.scaler is not None:
            X_processed = pd.DataFrame(
                self.scaler.transform(X_processed), columns=X.columns, index=X.index
            )

        return self.model.predict_proba(X_processed)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        Evaluate the model performance.

        Args:
            X: Feature matrix
            y: True target values

        Returns:
            Dictionary of evaluation metrics
        """
        y_pred = self.predict(X)

        metrics = {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, average="weighted"),
            "recall": recall_score(y, y_pred, average="weighted"),
            "f1": f1_score(y, y_pred, average="weighted"),
        }

        # Add AUC for binary classification
        if len(self.classes) == 2:
            y_pred_proba = self.predict_proba(X)[:, 1]
            y_encoded = self.label_encoder.transform(y)
            metrics["auc"] = roc_auc_score(y_encoded, y_pred_proba)

        return metrics

    def get_feature_importance(self) -> pd.Series:
        """
        Get feature importance (absolute coefficients).

        Returns:
            Series with feature importance values
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")

        if not hasattr(self.model, "coef_"):
            raise ValueError("Model does not have coefficients")

        # For multiclass, take max absolute coefficient across classes
        if self.model.coef_.ndim > 1:
            importance = np.max(np.abs(self.model.coef_), axis=0)
        else:
            importance = np.abs(self.model.coef_)

        return pd.Series(importance, index=self.feature_names, name="importance").sort_values(
            ascending=False
        )

    def get_coefficients(self) -> pd.DataFrame:
        """
        Get model coefficients.

        Returns:
            DataFrame with coefficient values
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting coefficients")

        if not hasattr(self.model, "coef_"):
            raise ValueError("Model does not have coefficients")

        if self.model.coef_.ndim > 1:
            # Multiclass case
            return pd.DataFrame(
                self.model.coef_.T,
                index=self.feature_names,
                columns=[f"class_{cls}" for cls in self.classes],
            )
        else:
            # Binary case
            return pd.DataFrame(
                self.model.coef_.reshape(-1, 1), index=self.feature_names, columns=["coefficient"]
            )

    def get_classification_report(self, X: pd.DataFrame, y: pd.Series) -> str:
        """
        Get detailed classification report.

        Args:
            X: Feature matrix
            y: True target values

        Returns:
            Classification report string
        """
        y_pred = self.predict(X)
        return classification_report(y, y_pred)

    def get_confusion_matrix(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """
        Get confusion matrix.

        Args:
            X: Feature matrix
            y: True target values

        Returns:
            Confusion matrix as DataFrame
        """
        y_pred = self.predict(X)
        cm = confusion_matrix(y, y_pred)

        return pd.DataFrame(
            cm,
            index=[f"True_{cls}" for cls in self.classes],
            columns=[f"Pred_{cls}" for cls in self.classes],
        )


class RandomForestClassificationModel(BaseModel):
    """
    Random Forest classification model.

    Parameters:
        n_estimators (int): Number of trees in the forest.
        max_depth (int, optional): Maximum depth of the trees.
        min_samples_split (int): Minimum samples required to split a node.
        min_samples_leaf (int): Minimum samples required at a leaf node.
        random_state (int, optional): Random state for reproducibility.
        name (str, optional): Name for the model instance.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: Optional[int] = None,
        name: Optional[str] = None,
    ):
        super().__init__(name)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        self.label_encoder = LabelEncoder()
        self.feature_names: List[str] = []
        self.classes: List = []

        # Set model metadata
        self.metadata_["model_type"] = "classification"
        self.metadata_["algorithm"] = "random_forest"
        self.metadata_["n_estimators"] = n_estimators
        self.metadata_["max_depth"] = max_depth
        self.metadata_["min_samples_split"] = min_samples_split
        self.metadata_["min_samples_leaf"] = min_samples_leaf
        self.metadata_["random_state"] = random_state

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestClassificationModel":
        """Fit the random forest model."""
        start_time = time.time()

        # Store feature names
        self.feature_names = list(X.columns)
        self.metadata_["feature_names"] = self.feature_names
        self.metadata_["n_features"] = X.shape[1]
        self.metadata_["n_samples"] = X.shape[0]

        # Encode target labels
        y_encoded = self.label_encoder.fit_transform(y)
        self.classes = self.label_encoder.classes_.tolist()
        self.metadata_["classes"] = self.classes
        self.metadata_["n_classes"] = len(self.classes)

        # Fit model
        self.model.fit(X, y_encoded)

        # Store training metadata
        self.metadata_["feature_importances"] = self.model.feature_importances_.tolist()
        self.metadata_["fit_time"] = time.time() - start_time

        # Calculate training metrics
        y_pred = self.model.predict(X)
        y_pred_original = self.label_encoder.inverse_transform(y_pred)

        self.metadata_["training_accuracy"] = accuracy_score(y, y_pred_original)
        if len(self.classes) == 2:
            # Binary classification metrics
            y_pred_proba = self.model.predict_proba(X)[:, 1]
            self.metadata_["training_auc"] = roc_auc_score(y_encoded, y_pred_proba)
            self.metadata_["training_precision"] = precision_score(y, y_pred_original)
            self.metadata_["training_recall"] = recall_score(y, y_pred_original)
            self.metadata_["training_f1"] = f1_score(y, y_pred_original)
        else:
            # Multiclass classification metrics
            self.metadata_["training_precision"] = precision_score(
                y, y_pred_original, average="weighted"
            )
            self.metadata_["training_recall"] = recall_score(y, y_pred_original, average="weighted")
            self.metadata_["training_f1"] = f1_score(y, y_pred_original, average="weighted")

        # Out-of-bag score if available
        if hasattr(self.model, "oob_score_"):
            self.metadata_["oob_score"] = self.model.oob_score_

        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions on new data."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        # Make predictions and convert back to original labels
        y_pred_encoded = self.model.predict(X)
        return self.label_encoder.inverse_transform(y_pred_encoded)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")

        return self.model.predict_proba(X)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Evaluate the model performance."""
        y_pred = self.predict(X)

        metrics = {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, average="weighted"),
            "recall": recall_score(y, y_pred, average="weighted"),
            "f1": f1_score(y, y_pred, average="weighted"),
        }

        # Add AUC for binary classification
        if len(self.classes) == 2:
            y_pred_proba = self.predict_proba(X)[:, 1]
            y_encoded = self.label_encoder.transform(y)
            metrics["auc"] = roc_auc_score(y_encoded, y_pred_proba)

        return metrics

    def get_feature_importance(self) -> pd.Series:
        """Get feature importance from the random forest."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before getting feature importance")

        return pd.Series(
            self.model.feature_importances_, index=self.feature_names, name="importance"
        ).sort_values(ascending=False)

    def cross_validate(self, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> Dict[str, float]:
        """
        Perform cross-validation.

        Args:
            X: Feature matrix
            y: Target vector
            cv: Number of cross-validation folds

        Returns:
            Dictionary with cross-validation results
        """
        # Encode target for cross-validation
        y_encoded = self.label_encoder.fit_transform(y)

        scores = cross_val_score(self.model, X, y_encoded, cv=cv, scoring="accuracy")

        return {
            "cv_accuracy_mean": scores.mean(),
            "cv_accuracy_std": scores.std(),
            "cv_accuracy_scores": scores.tolist(),
        }

    def get_classification_report(self, X: pd.DataFrame, y: pd.Series) -> str:
        """Get detailed classification report."""
        y_pred = self.predict(X)
        return classification_report(y, y_pred)

    def get_confusion_matrix(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """Get confusion matrix."""
        y_pred = self.predict(X)
        cm = confusion_matrix(y, y_pred)

        return pd.DataFrame(
            cm,
            index=[f"True_{cls}" for cls in self.classes],
            columns=[f"Pred_{cls}" for cls in self.classes],
        )


# Create alias for backward compatibility
RandomForestModel = RandomForestClassificationModel
