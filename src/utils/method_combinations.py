"""
Method combinations generator for feature selection pipeline.

This module provides utilities for generating different combinations of
feature selection methods to test and evaluate.
"""

from typing import Any, Dict, List


def _ensure_all_categories(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ensure all method categories exist in configuration.
    
    Args:
        config: Configuration dictionary
    
    Returns:
        Configuration with all categories present
    """
    default_categories = {
        "preprocessing": {"enabled": False, "methods": []},
        "statistical": {"enabled": False, "methods": []},
        "model_based": {"enabled": False, "methods": []},
        "dimensionality": {"enabled": False, "methods": []},
        "sequential": {"enabled": False, "methods": []},
        "wrapper": {"enabled": False, "methods": []},
        "ensemble": {"enabled": False, "methods": []},
        "optimization": {"enabled": False, "methods": []},
    }
    
    # Merge with provided config (provided config takes precedence)
    for category in default_categories:
        if category not in config:
            config[category] = default_categories[category]
    
    return config


def generate_method_combinations(large_dataset: bool = False) -> List[Dict[str, Any]]:
    """
    Generate different combinations of feature selection methods to test.

    Args:
        large_dataset: If True, avoids correlation in initial preprocessing but includes it in later stages

    Returns:
        List of method combination dictionaries
    """

    # For large datasets, avoid correlation analysis in initial preprocessing (too slow)
    # But we'll include it in multi-step pipelines after other methods reduce feature count
    if large_dataset:
        basic_methods = ["variance_threshold", "drop_missing"]  # Skip correlation initially
        basic_methods_with_correlation = [
            "variance_threshold",
            "drop_correlation",
        ]  # Use after reduction
    else:
        basic_methods = ["variance_threshold", "drop_correlation"]  # Include correlation normally
        basic_methods_with_correlation = basic_methods

    # Define all available methods by category
    all_methods = {
        "preprocessing": ["variance_threshold", "drop_missing"]
        + (["drop_correlation"] if not large_dataset else []),
        "statistical": [
            "anova_small",
            "anova_medium",
            "anova_large",
            "mutual_info_small",
            "mutual_info_medium",
            "select_percentile_10",
            "select_percentile_25",
            "chi_square_small",
            "chi_square_medium",
            "information_gain_small",
            "information_gain_medium",
            "relieff_small",
            "relieff_medium",
        ],
        "model_based": [
            "lasso_strict",
            "lasso_moderate",
            "rfe_small",
            "rfe_medium",
            "random_forest_small",
            "random_forest_medium",
        ],
        "dimensionality": ["pca_small", "pca_medium", "pca_95_variance"],
        "sequential": ["forward_selection", "backward_elimination", "stepwise_selection"],
        "wrapper": ["genetic_algorithm", "particle_swarm"],
        "optimization": [
            "simulated_annealing_small",
            "simulated_annealing_medium",
            "greedy_small",
            "greedy_medium",
        ],
    }

    combinations = []

    # ===== INDIVIDUAL METHOD TESTS =====
    # Test each method individually to see standalone performance

    # Individual preprocessing methods
    for method in all_methods["preprocessing"]:
        combinations.append(
            {
                "name": f"Solo: {method}",
                "config": {
                    "preprocessing": {"enabled": True, "methods": [method]},
                    "statistical": {"enabled": False, "methods": []},
                    "model_based": {"enabled": False, "methods": []},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": f"Only {method} preprocessing",
            }
        )

    # Individual statistical methods
    for method in all_methods["statistical"]:
        combinations.append(
            {
                "name": f"Solo: {method}",
                "config": {
                    "preprocessing": {"enabled": False, "methods": []},
                    "statistical": {"enabled": True, "methods": [method]},
                    "model_based": {"enabled": False, "methods": []},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": f"Only {method} statistical selection",
            }
        )

    # Individual model-based methods
    for method in all_methods["model_based"]:
        combinations.append(
            {
                "name": f"Solo: {method}",
                "config": {
                    "preprocessing": {"enabled": False, "methods": []},
                    "statistical": {"enabled": False, "methods": []},
                    "model_based": {"enabled": True, "methods": [method]},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": f"Only {method} model-based selection",
            }
        )

    # Individual dimensionality methods
    for method in all_methods["dimensionality"]:
        combinations.append(
            {
                "name": f"Solo: {method}",
                "config": {
                    "preprocessing": {"enabled": False, "methods": []},
                    "statistical": {"enabled": False, "methods": []},
                    "model_based": {"enabled": False, "methods": []},
                    "dimensionality": {"enabled": True, "methods": [method]},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": f"Only {method} dimensionality reduction",
            }
        )

    # Individual sequential methods (only for small datasets)
    if not large_dataset:
        for method in all_methods["sequential"]:
            combinations.append(
                {
                    "name": f"Solo: {method}",
                    "config": {
                        "preprocessing": {"enabled": False, "methods": []},
                        "statistical": {"enabled": False, "methods": []},
                        "model_based": {"enabled": False, "methods": []},
                        "dimensionality": {"enabled": False, "methods": []},
                        "sequential": {"enabled": True, "methods": [method]},
                        "wrapper": {"enabled": False, "methods": []},
                    },
                    "description": f"Only {method} sequential selection",
                }
            )

    # Individual wrapper methods (only for small datasets)
    if not large_dataset:
        for method in all_methods["wrapper"]:
            combinations.append(
                {
                    "name": f"Solo: {method}",
                    "config": {
                        "preprocessing": {"enabled": False, "methods": []},
                        "statistical": {"enabled": False, "methods": []},
                        "model_based": {"enabled": False, "methods": []},
                        "dimensionality": {"enabled": False, "methods": []},
                        "sequential": {"enabled": False, "methods": []},
                        "wrapper": {"enabled": True, "methods": [method]},
                    },
                    "description": f"Only {method} wrapper selection",
                }
            )

    # ===== BASIC TWO-METHOD COMBINATIONS =====
    # Combine preprocessing with each other method type

    # Preprocessing + Statistical combinations
    base_preprocessing = "variance_threshold"  # Safe for all datasets
    for stat_method in all_methods["statistical"]:
        combinations.append(
            {
                "name": f"Basic: {base_preprocessing} + {stat_method}",
                "config": {
                    "preprocessing": {"enabled": True, "methods": [base_preprocessing]},
                    "statistical": {"enabled": True, "methods": [stat_method]},
                    "model_based": {"enabled": False, "methods": []},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                    "ensemble": {"enabled": False, "methods": []},
                    "optimization": {"enabled": False, "methods": []},
                },
                "description": f"Variance threshold → {stat_method}",
            }
        )

    # Preprocessing + Model-based combinations
    for model_method in all_methods["model_based"]:
        combinations.append(
            {
                "name": f"Basic: {base_preprocessing} + {model_method}",
                "config": {
                    "preprocessing": {"enabled": True, "methods": [base_preprocessing]},
                    "statistical": {"enabled": False, "methods": []},
                    "model_based": {"enabled": True, "methods": [model_method]},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": f"Variance threshold → {model_method}",
            }
        )

    # Preprocessing + Dimensionality combinations
    for dim_method in all_methods["dimensionality"]:
        combinations.append(
            {
                "name": f"Basic: {base_preprocessing} + {dim_method}",
                "config": {
                    "preprocessing": {"enabled": True, "methods": [base_preprocessing]},
                    "statistical": {"enabled": False, "methods": []},
                    "model_based": {"enabled": False, "methods": []},
                    "dimensionality": {"enabled": True, "methods": [dim_method]},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": f"Variance threshold → {dim_method}",
            }
        )

    # Correlation + Other method combinations (safe for all datasets when correlation comes after variance)
    if large_dataset:
        correlation_methods = (
            basic_methods_with_correlation  # ['variance_threshold', 'drop_correlation']
        )
    else:
        correlation_methods = ["drop_correlation"]  # Just correlation alone

    # Correlation with statistical methods
    for stat_method in [
        "anova_medium",
        "anova_large",
        "mutual_info_medium",
    ]:  # Select key statistical methods
        combinations.append(
            {
                "name": f"Correlation + {stat_method}",
                "config": {
                    "preprocessing": {"enabled": True, "methods": correlation_methods},
                    "statistical": {"enabled": True, "methods": [stat_method]},
                    "model_based": {"enabled": False, "methods": []},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": f"Correlation filtering → {stat_method}",
            }
        )

    # Correlation with model-based methods
    for model_method in ["lasso_moderate", "random_forest_medium"]:  # Select key model methods
        combinations.append(
            {
                "name": f"Correlation + {model_method}",
                "config": {
                    "preprocessing": {"enabled": True, "methods": correlation_methods},
                    "statistical": {"enabled": False, "methods": []},
                    "model_based": {"enabled": True, "methods": [model_method]},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": f"Correlation filtering → {model_method}",
            }
        )

    # ===== ORIGINAL CURATED COMBINATIONS =====
    # Keep the original well-tested combinations for comparison

    combinations.extend(
        [
            # Multi-method preprocessing
            {
                "name": "All Preprocessing",
                "config": {
                    "preprocessing": {"enabled": True, "methods": basic_methods},
                    "statistical": {"enabled": False, "methods": []},
                    "model_based": {"enabled": False, "methods": []},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": "All basic preprocessing methods combined",
            },
            # Multi-method statistical combinations
            {
                "name": "Multi-Statistical",
                "config": {
                    "preprocessing": {"enabled": True, "methods": ["variance_threshold"]},
                    "statistical": {
                        "enabled": True,
                        "methods": ["anova_medium", "mutual_info_medium"],
                    },
                    "model_based": {"enabled": False, "methods": []},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": "Multiple statistical methods combined",
            },
            # Multi-method model-based combinations
            {
                "name": "Multi-Model-Based",
                "config": {
                    "preprocessing": {"enabled": True, "methods": ["variance_threshold"]},
                    "statistical": {"enabled": False, "methods": []},
                    "model_based": {
                        "enabled": True,
                        "methods": ["random_forest_medium", "lasso_moderate"],
                    },
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": "Multiple model-based methods combined",
            },
            # Three-step combinations
            {
                "name": "Comprehensive Basic",
                "config": {
                    "preprocessing": {"enabled": True, "methods": basic_methods},
                    "statistical": {"enabled": True, "methods": ["anova_medium"]},
                    "model_based": {"enabled": False, "methods": []},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": "Full preprocessing + statistical",
            },
            {
                "name": "Statistical-Model Pipeline",
                "config": {
                    "preprocessing": {"enabled": True, "methods": ["variance_threshold"]},
                    "statistical": {"enabled": True, "methods": ["anova_medium"]},
                    "model_based": {"enabled": True, "methods": ["lasso_moderate"]},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": "Preprocessing → statistical → model",
            },
            {
                "name": "RF-Based Pipeline",
                "config": {
                    "preprocessing": {"enabled": True, "methods": ["variance_threshold"]},
                    "statistical": {"enabled": False, "methods": []},
                    "model_based": {
                        "enabled": True,
                        "methods": ["random_forest_medium", "lasso_moderate"],
                    },
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": "Preprocessing → RF → Lasso",
            },
            {
                "name": "Multi-Statistical",
                "config": {
                    "preprocessing": {"enabled": True, "methods": ["variance_threshold"]},
                    "statistical": {
                        "enabled": True,
                        "methods": ["anova_medium", "mutual_info_medium"],
                    },
                    "model_based": {"enabled": False, "methods": []},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": "Multiple statistical methods",
            },
            # Four-step combinations
            {
                "name": "Full Comprehensive",
                "config": {
                    "preprocessing": {"enabled": True, "methods": basic_methods},
                    "statistical": {"enabled": True, "methods": ["anova_medium"]},
                    "model_based": {"enabled": True, "methods": ["lasso_moderate"]},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": "Full preprocessing + statistical + model",
            },
            # Default configuration test
            {
                "name": "Default Configuration",
                "config": None,  # Use defaults
                "description": "Framework intelligent defaults",
            },
            # Alternative approaches
            {
                "name": "PCA-Focused",
                "config": {
                    "preprocessing": {"enabled": True, "methods": ["variance_threshold"]},
                    "statistical": {"enabled": False, "methods": []},
                    "model_based": {"enabled": False, "methods": []},
                    "dimensionality": {"enabled": True, "methods": ["pca_95_variance"]},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": "Dimensionality reduction approach",
            },
            {
                "name": "High-Reduction",
                "config": {
                    "preprocessing": {"enabled": True, "methods": ["variance_threshold"]},
                    "statistical": {"enabled": True, "methods": ["anova_small"]},
                    "model_based": {"enabled": True, "methods": ["lasso_strict"]},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": "Aggressive feature reduction",
            },
            {
                "name": "Conservative",
                "config": {
                    "preprocessing": {"enabled": True, "methods": ["variance_threshold"]},
                    "statistical": {"enabled": True, "methods": ["anova_large"]},
                    "model_based": {"enabled": True, "methods": ["lasso_moderate"]},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": "Conservative feature selection",
            },
            # Large dataset combinations with correlation filtering after initial reduction
            {
                "name": "Statistical then Correlation",
                "config": {
                    "preprocessing": {
                        "enabled": True,
                        "methods": ["variance_threshold", "drop_correlation"],
                    },
                    "statistical": {"enabled": True, "methods": ["anova_medium"]},
                    "model_based": {"enabled": False, "methods": []},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": "Variance → Correlation → Statistical (safe for large datasets)",
            },
            {
                "name": "Comprehensive with Correlation",
                "config": {
                    "preprocessing": {"enabled": True, "methods": basic_methods_with_correlation},
                    "statistical": {"enabled": True, "methods": ["anova_medium"]},
                    "model_based": {"enabled": True, "methods": ["lasso_moderate"]},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": "Full pipeline with correlation filtering (after variance reduction)",
            },
            {
                "name": "RF then Correlation",
                "config": {
                    "preprocessing": {
                        "enabled": True,
                        "methods": ["variance_threshold", "drop_correlation"],
                    },
                    "statistical": {"enabled": False, "methods": []},
                    "model_based": {"enabled": True, "methods": ["random_forest_medium"]},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                },
                "description": "Variance → Correlation → RF importance (efficient order)",
            },
            # NEW: Combinations with new statistical methods (Phase 1.2)
            {
                "name": "New Statistical Methods",
                "config": {
                    "preprocessing": {"enabled": True, "methods": ["variance_threshold"]},
                    "statistical": {
                        "enabled": True,
                        "methods": ["chi_square_medium", "information_gain_medium", "relieff_medium"],
                    },
                    "model_based": {"enabled": False, "methods": []},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                    "ensemble": {"enabled": False, "methods": []},
                    "optimization": {"enabled": False, "methods": []},
                },
                "description": "Test new statistical selectors (chi-square, info gain, ReliefF)",
            },
            # NEW: Optimization-based combinations (Phase 1.3) - only for moderate datasets
            {
                "name": "Greedy Optimization",
                "config": {
                    "preprocessing": {"enabled": True, "methods": ["variance_threshold"]},
                    "statistical": {"enabled": False, "methods": []},
                    "model_based": {"enabled": False, "methods": []},
                    "dimensionality": {"enabled": False, "methods": []},
                    "sequential": {"enabled": False, "methods": []},
                    "wrapper": {"enabled": False, "methods": []},
                    "ensemble": {"enabled": False, "methods": []},
                    "optimization": {"enabled": True, "methods": ["greedy_small"]},
                },
                "description": "Greedy forward selection with early stopping (moderate datasets only)",
            },
        ]
    )
    
    # Ensure all combinations have all categories (for backward compatibility)
    combinations = [
        {**combo, "config": _ensure_all_categories(combo["config"])} 
        if combo["config"] is not None else combo
        for combo in combinations
    ]

    return combinations
