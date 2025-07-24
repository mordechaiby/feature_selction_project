"""
Selector factory for creating feature selection instances.

This module provides utilities for creating and configuring
feature selector instances based on method names and dataset characteristics.
"""


def create_selector(method_name: str, task_type: str, n_features: int):
    """
    Create a feature selector based on method name and dataset characteristics.

    Args:
        method_name: Name of the method to use
        task_type: 'classification' or 'regression'
        n_features: Number of features in the dataset

    Returns:
        Configured selector instance
    """
    # Lazy import to avoid circular dependency
    from src.implementations.selectors import (
        # Basic selectors
        ANOVASelector,
        BackwardEliminationSelector,
        ChiSquareSelector,
        DropHighCorrelationSelector,
        DropMissingSelector,
        ForwardSelectionSelector,
        GeneticAlgorithmSelector,
        GreedySelector,
        InformationGainSelector,
        IntersectionSelector,
        LassoSelector,
        MutualInfoSelector,
        PCASelector,
        ParticleSwarmSelector,
        RandomForestSelector,
        ReliefFSelector,
        RFESelector,
        SelectPercentileSelector,
        SimulatedAnnealingSelector,
        StackingSelector,
        StepwiseSelector,
        UnionSelector,
        VarianceThresholdSelector,
        VotingSelector,
    )

    # Calculate reasonable feature counts based on dataset size
    k_small = min(20, max(5, n_features // 10))
    k_medium = min(50, max(10, n_features // 5))
    k_large = min(100, max(20, n_features // 3))
    k_sequential = min(15, max(5, n_features // 20))
    k_wrapper = min(10, max(5, n_features // 50))

    # Selector configurations
    selector_config = {
        # Basic preprocessing
        "variance_threshold": VarianceThresholdSelector(threshold=0.01),
        "drop_missing": DropMissingSelector(threshold=0.1),
        "drop_correlation": DropHighCorrelationSelector(
            threshold=0.95,
            chunk_size=100,
            max_features=None,  # No artificial feature limit - let timeout be the constraint
            sample_size=None,  # No artificial sample limit - use full dataset
        ),
        # Statistical methods
        "anova_small": ANOVASelector(k=k_small, mode=task_type),
        "anova_medium": ANOVASelector(k=k_medium, mode=task_type),
        "anova_large": ANOVASelector(k=k_large, mode=task_type),
        "mutual_info_small": MutualInfoSelector(k=k_small, mode=task_type, random_state=42),
        "mutual_info_medium": MutualInfoSelector(k=k_medium, mode=task_type, random_state=42),
        "select_percentile_10": SelectPercentileSelector(percentile=10, mode=task_type),
        "select_percentile_25": SelectPercentileSelector(percentile=25, mode=task_type),
        "chi_square_small": ChiSquareSelector(k=k_small),
        "chi_square_medium": ChiSquareSelector(k=k_medium),
        "information_gain_small": InformationGainSelector(k=k_small, mode=task_type, random_state=42),
        "information_gain_medium": InformationGainSelector(k=k_medium, mode=task_type, random_state=42),
        "relieff_small": ReliefFSelector(k=k_small, n_neighbors=10, random_state=42),
        "relieff_medium": ReliefFSelector(k=k_medium, n_neighbors=10, random_state=42),
        # Model-based methods
        "lasso_strict": LassoSelector(alpha=0.1, mode=task_type, random_state=42),
        "lasso_moderate": LassoSelector(alpha=0.01, mode=task_type, random_state=42),
        "rfe_small": RFESelector(n_features_to_select=k_small),
        "rfe_medium": RFESelector(n_features_to_select=k_medium),
        "random_forest_small": RandomForestSelector(
            n_features_to_select=k_small, mode=task_type, random_state=42
        ),
        "random_forest_medium": RandomForestSelector(
            n_features_to_select=k_medium, mode=task_type, random_state=42
        ),
        # Dimensionality reduction
        "pca_small": PCASelector(n_components=k_small, scale_features=True, random_state=42),
        "pca_medium": PCASelector(n_components=k_medium, scale_features=True, random_state=42),
        "pca_95_variance": PCASelector(n_components=0.95, scale_features=True, random_state=42),
        # Sequential methods
        "forward_selection": ForwardSelectionSelector(n_features_to_select=k_sequential, cv=3),
        "backward_elimination": BackwardEliminationSelector(
            n_features_to_select=k_sequential, cv=3
        ),
        "stepwise_selection": StepwiseSelector(
            n_features_to_select=k_sequential, cv=3, max_iter=10
        ),
        # Wrapper methods
        "genetic_algorithm": GeneticAlgorithmSelector(
            n_features_to_select=k_wrapper,
            population_size=20,
            n_generations=10,
            cv=3,
            random_state=42,
        ),
        "particle_swarm": ParticleSwarmSelector(
            n_features_to_select=k_wrapper, n_particles=15, n_iterations=10, cv=3, random_state=42
        ),
        # Optimization methods
        "simulated_annealing_small": SimulatedAnnealingSelector(
            n_features_to_select=k_small,
            max_iterations=50,
            initial_temp=1.0,
            cooling_rate=0.95,
            cv=3,
            random_state=42,
        ),
        "simulated_annealing_medium": SimulatedAnnealingSelector(
            n_features_to_select=k_medium,
            max_iterations=100,
            initial_temp=1.0,
            cooling_rate=0.95,
            cv=3,
            random_state=42,
        ),
        "greedy_small": GreedySelector(
            n_features_to_select=k_small,
            min_improvement=0.001,
            max_no_improvement=5,
            cv=3,
            random_state=42,
        ),
        "greedy_medium": GreedySelector(
            n_features_to_select=k_medium,
            min_improvement=0.001,
            max_no_improvement=5,
            cv=3,
            random_state=42,
        ),
    }

    if method_name not in selector_config:
        available_methods = list(selector_config.keys())
        raise ValueError(f"Unknown method '{method_name}'. Available methods: {available_methods}")

    return selector_config[method_name]


def get_available_methods() -> list:
    """
    Get list of all available selector method names.

    Returns:
        List of available method names
    """
    # Create a dummy selector to get the method list without needing parameters
    dummy_selector_config = {
        # Basic preprocessing
        "variance_threshold": True,
        "drop_missing": True,
        "drop_correlation": True,
        # Statistical methods
        "anova_small": True,
        "anova_medium": True,
        "anova_large": True,
        "mutual_info_small": True,
        "mutual_info_medium": True,
        "select_percentile_10": True,
        "select_percentile_25": True,
        "chi_square_small": True,
        "chi_square_medium": True,
        "information_gain_small": True,
        "information_gain_medium": True,
        "relieff_small": True,
        "relieff_medium": True,
        # Model-based methods
        "lasso_strict": True,
        "lasso_moderate": True,
        "rfe_small": True,
        "rfe_medium": True,
        "random_forest_small": True,
        "random_forest_medium": True,
        # Dimensionality reduction
        "pca_small": True,
        "pca_medium": True,
        "pca_95_variance": True,
        # Sequential methods
        "forward_selection": True,
        "backward_elimination": True,
        "stepwise_selection": True,
        # Wrapper methods
        "genetic_algorithm": True,
        "particle_swarm": True,
        # Optimization methods
        "simulated_annealing_small": True,
        "simulated_annealing_medium": True,
        "greedy_small": True,
        "greedy_medium": True,
    }

    return list(dummy_selector_config.keys())
