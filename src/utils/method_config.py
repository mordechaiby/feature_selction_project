"""
Method configuration utilities for feature selection pipeline.

This module provides utilities for loading and managing feature selection
method configurations from various sources.
"""

from pathlib import Path
from typing import Any, Dict, Union

import pandas as pd

# Config module removed for simplified testing
# from .config import load_config as load_general_config
# from .config import save_config as save_general_config

# Simple replacements for config functionality
import yaml

def load_general_config(config_file):
    """Simple config loader replacement."""
    with open(config_file, 'r') as f:
        return yaml.safe_load(f)

def save_general_config(config, config_file):
    """Simple config saver replacement."""
    with open(config_file, 'w') as f:
        yaml.safe_dump(config, f, default_flow_style=False, indent=2)


def get_default_methods_config() -> Dict[str, Any]:
    """
    Get the default methods configuration.

    Returns:
        Default configuration optimized for most datasets
    """
    return {
        "preprocessing": {
            "enabled": True,
            "methods": ["variance_threshold", "drop_correlation"],
            "description": "Basic data cleanup and preprocessing",
        },
        "statistical": {
            "enabled": True,
            "methods": ["anova_medium", "select_percentile_25"],
            "description": "Statistical significance-based selection",
        },
        "model_based": {
            "enabled": True,
            "methods": ["lasso_moderate"],
            "description": "Machine learning model-based selection",
            "max_features_limit": 10000,  # Skip if dataset is too large
        },
        "dimensionality": {
            "enabled": True,
            "methods": ["pca_medium"],
            "description": "Dimensionality reduction techniques",
        },
        "sequential": {
            "enabled": False,  # Disabled by default (slow)
            "methods": ["forward_selection"],
            "description": "Sequential feature selection methods",
            "max_features_limit": 1000,  # Only for small datasets
        },
        "wrapper": {
            "enabled": False,  # Disabled by default (very slow)
            "methods": ["genetic_algorithm"],
            "description": "Wrapper-based optimization methods",
            "max_features_limit": 500,  # Only for very small datasets
        },
        "ensemble": {
            "enabled": False,  # Disabled by default (configure manually)
            "methods": [],
            "description": "Ensemble methods combining multiple selectors",
        },
        "optimization": {
            "enabled": False,  # Disabled by default (slow on large datasets)
            "methods": ["greedy_small"],
            "description": "Optimization-based feature selection",
            "max_features_limit": 2000,  # Only for moderate-sized datasets
        },
    }


def load_methods_config(methods_to_run: Union[str, Dict, None]) -> Dict[str, Any]:
    """
    Load methods configuration from various sources.

    Args:
        methods_to_run: Configuration as dict, YAML file path, or None for defaults

    Returns:
        Loaded configuration dictionary
    """
    if methods_to_run is None:
        return get_default_methods_config()

    if isinstance(methods_to_run, dict):
        return methods_to_run

    if isinstance(methods_to_run, str):
        # Use the general config loader from config.py
        return load_general_config(methods_to_run)

    raise ValueError(f"Invalid methods_to_run type: {type(methods_to_run)}")


def determine_task_type(y: pd.Series) -> str:
    """
    Determine if this is a classification or regression task.

    Args:
        y: Target variable pandas Series

    Returns:
        'classification' or 'regression'
    """
    if y.dtype == "object" or len(y.unique()) <= 10:
        return "classification"
    else:
        return "regression"


def create_sample_config_file(output_path: str = "configs/sample_config.yaml"):
    """
    Create a sample YAML configuration file.

    Args:
        output_path: Path where to save the sample configuration
    """
    config = get_default_methods_config()

    # Use the general config saver from config.py
    save_general_config(config, output_path)

    print(f"📄 Sample configuration saved to '{output_path}'")
