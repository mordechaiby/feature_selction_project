"""
Wrapper-based feature selectors.

This module implements wrapper methods that use optimization algorithms
to search for optimal feature subsets.
"""

import time
from typing import Callable, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from src.interfaces.base import BaseSelector, TransformationResult


class GeneticAlgorithmSelector(BaseSelector):
    """
    Genetic Algorithm-based feature selector.

    This selector uses a genetic algorithm to evolve feature subsets
    that maximize model performance.

    Parameters:
        estimator (BaseEstimator, optional): The base estimator to use for evaluation.
        n_features_to_select (int, optional): Target number of features to select.
        population_size (int): Size of the population in each generation.
        n_generations (int): Number of generations to evolve.
        crossover_rate (float): Probability of crossover between parents.
        mutation_rate (float): Probability of mutation for each gene.
        tournament_size (int): Size of tournament for parent selection.
        scoring (str or callable, optional): Scoring method for evaluation.
        cv (int): Number of cross-validation folds.
        random_state (int, optional): Random state for reproducibility.
        name (str, optional): Name for the selector instance.

    Attributes:
        estimator: The base estimator.
        population_size (int): Population size.
        n_generations (int): Number of generations.
        best_features (List[str]): Best feature subset found.
        best_score (float): Best score achieved.
        evolution_history (List[dict]): History of evolution process.
    """

    def __init__(
        self,
        estimator: Optional[BaseEstimator] = None,
        n_features_to_select: Optional[int] = None,
        population_size: int = 50,
        n_generations: int = 100,
        crossover_rate: float = 0.8,
        mutation_rate: float = 0.1,
        tournament_size: int = 3,
        scoring: Optional[Union[str, Callable]] = None,
        cv: int = 5,
        random_state: Optional[int] = None,
        name: Optional[str] = None,
    ):
        super().__init__(name)
        self.n_features_to_select = n_features_to_select
        self.population_size = population_size
        self.n_generations = n_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.scoring = scoring
        self.cv = cv
        self.random_state = random_state

        # Use LogisticRegression as default estimator
        if estimator is None:
            estimator = LogisticRegression(max_iter=1000)
        self.estimator = estimator

        # Set random seed
        if random_state is not None:
            np.random.seed(random_state)

        self.best_features: List[str] = []
        self.best_score: float = -np.inf
        self.evolution_history: List[dict] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GeneticAlgorithmSelector":
        """
        Fit the genetic algorithm selector.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            Self for method chaining
        """
        start_time = time.time()

        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)
        feature_names = list(X.columns)
        n_features = len(feature_names)

        # Determine scoring method if not provided
        if self.scoring is None:
            if self._is_classification_target(y):
                self.scoring = "accuracy"
            else:
                self.scoring = "r2"

        # Determine target number of features
        if self.n_features_to_select is None:
            self.n_features_to_select = max(1, n_features // 3)

        # Initialize population (binary chromosomes)
        population = self._initialize_population(n_features)

        # Evolution loop
        self.evolution_history = []
        self.best_score = -np.inf
        self.best_features = []

        for generation in range(self.n_generations):
            # Evaluate population
            fitness_scores = []
            for chromosome in population:
                score = self._evaluate_chromosome(chromosome, X, y, feature_names)
                fitness_scores.append(score)

                # Track best solution
                if score > self.best_score:
                    self.best_score = score
                    self.best_features = [
                        feature_names[i] for i in range(n_features) if chromosome[i]
                    ]

            # Record generation statistics
            generation_stats = {
                "generation": generation,
                "best_score": max(fitness_scores),
                "mean_score": np.mean(fitness_scores),
                "std_score": np.std(fitness_scores),
                "best_n_features": sum(population[np.argmax(fitness_scores)]),
            }
            self.evolution_history.append(generation_stats)

            # Create next generation
            if generation < self.n_generations - 1:
                population = self._create_next_generation(population, fitness_scores)

        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = len(self.best_features)
        self.metadata_["features_removed"] = [
            f for f in feature_names if f not in self.best_features
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["n_features_to_select"] = self.n_features_to_select
        self.metadata_["population_size"] = self.population_size
        self.metadata_["n_generations"] = self.n_generations
        self.metadata_["crossover_rate"] = self.crossover_rate
        self.metadata_["mutation_rate"] = self.mutation_rate
        self.metadata_["scoring"] = self.scoring
        self.metadata_["cv"] = self.cv
        self.metadata_["best_score"] = self.best_score
        self.metadata_["evolution_history"] = self.evolution_history

        self.is_fitted = True
        return self

    def _initialize_population(self, n_features: int) -> np.ndarray:
        """Initialize random population of binary chromosomes."""
        population = []

        for _ in range(self.population_size):
            # Create random chromosome with target number of features
            chromosome = np.zeros(n_features, dtype=bool)
            n_selected = min(self.n_features_to_select, n_features)

            # Randomly select features
            selected_indices = np.random.choice(n_features, size=n_selected, replace=False)
            chromosome[selected_indices] = True
            population.append(chromosome)

        return np.array(population)

    def _evaluate_chromosome(
        self, chromosome: np.ndarray, X: pd.DataFrame, y: pd.Series, feature_names: List[str]
    ) -> float:
        """Evaluate fitness of a chromosome (feature subset)."""
        # Get selected features
        selected_indices = np.where(chromosome)[0]

        if len(selected_indices) == 0:
            return -np.inf

        selected_features = [feature_names[i] for i in selected_indices]
        X_selected = X[selected_features]

        try:
            # Evaluate with cross-validation
            scores = cross_val_score(
                clone(self.estimator), X_selected, y, cv=self.cv, scoring=self.scoring
            )

            # Apply penalty for too many or too few features
            n_selected = len(selected_indices)
            target = self.n_features_to_select

            # Penalty for deviation from target number of features
            feature_penalty = abs(n_selected - target) / target * 0.1

            return scores.mean() - feature_penalty

        except Exception:
            return -np.inf

    def _create_next_generation(
        self, population: np.ndarray, fitness_scores: List[float]
    ) -> np.ndarray:
        """Create next generation using selection, crossover, and mutation."""
        next_population = []
        fitness_array = np.array(fitness_scores)

        # Elitism: keep best individual
        best_idx = np.argmax(fitness_array)
        next_population.append(population[best_idx].copy())

        # Generate rest of population
        while len(next_population) < self.population_size:
            # Tournament selection for parents
            parent1 = self._tournament_selection(population, fitness_array)
            parent2 = self._tournament_selection(population, fitness_array)

            # Crossover
            if np.random.random() < self.crossover_rate:
                child1, child2 = self._crossover(parent1, parent2)
            else:
                child1, child2 = parent1.copy(), parent2.copy()

            # Mutation
            child1 = self._mutate(child1)
            child2 = self._mutate(child2)

            next_population.extend([child1, child2])

        # Trim to exact population size
        return np.array(next_population[: self.population_size])

    def _tournament_selection(
        self, population: np.ndarray, fitness_scores: np.ndarray
    ) -> np.ndarray:
        """Select parent using tournament selection."""
        tournament_indices = np.random.choice(
            len(population), size=self.tournament_size, replace=False
        )
        tournament_fitness = fitness_scores[tournament_indices]
        winner_idx = tournament_indices[np.argmax(tournament_fitness)]
        return population[winner_idx].copy()

    def _crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> tuple:
        """Perform single-point crossover."""
        n_features = len(parent1)
        crossover_point = np.random.randint(1, n_features)

        child1 = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
        child2 = np.concatenate([parent2[:crossover_point], parent1[crossover_point:]])

        return child1, child2

    def _mutate(self, chromosome: np.ndarray) -> np.ndarray:
        """Apply mutation to chromosome."""
        mutated = chromosome.copy()

        for i in range(len(mutated)):
            if np.random.random() < self.mutation_rate:
                mutated[i] = not mutated[i]

        return mutated

    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by selecting the best features found.

        Args:
            X: Feature matrix to transform

        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before transform")

        start_time = time.time()

        # Apply transformation
        available_features = [f for f in self.best_features if f in X.columns]
        selected_data = X[available_features]

        # Calculate transformation time
        transformation_time = time.time() - start_time

        # Get removed and added features
        features_removed = [f for f in X.columns if f not in available_features]
        features_added = []

        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "n_features_to_select": self.n_features_to_select,
                "population_size": self.population_size,
                "n_generations": self.n_generations,
                "crossover_rate": self.crossover_rate,
                "mutation_rate": self.mutation_rate,
                "scoring": self.scoring,
                "cv": self.cv,
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "best_score": self.best_score,
                "evolution_history": self.evolution_history,
            },
            features_removed=features_removed,
            features_added=features_added,
            transformation_time=transformation_time,
        )

        return result

    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """Get a mask or indices of selected features."""
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_support")

        feature_names = self.feature_names_in_
        support_mask = np.array([f in self.best_features for f in feature_names])

        if indices:
            return np.where(support_mask)[0].tolist()
        return support_mask

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names for transformation."""
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_feature_names_out")

        if input_features is None:
            input_features = self.feature_names_in_

        return [f for f in input_features if f in self.best_features]

    def get_best_score(self) -> float:
        """Get the best score achieved during evolution."""
        if not self.is_fitted:
            return -np.inf
        return self.best_score

    def get_evolution_history(self) -> List[dict]:
        """Get the evolution history."""
        if not self.is_fitted:
            return []
        return self.evolution_history.copy()

    def _is_classification_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for classification."""
        return y.dtype in ["int64", "int32", "category", "object"] or y.nunique() <= 20


class ParticleSwarmSelector(BaseSelector):
    """
    Particle Swarm Optimization-based feature selector.

    This selector uses particle swarm optimization to find optimal
    feature subsets by treating feature selection as an optimization problem.

    Parameters:
        estimator (BaseEstimator, optional): The base estimator to use for evaluation.
        n_features_to_select (int, optional): Target number of features to select.
        n_particles (int): Number of particles in the swarm.
        n_iterations (int): Number of iterations to run.
        w (float): Inertia weight.
        c1 (float): Cognitive parameter.
        c2 (float): Social parameter.
        scoring (str or callable, optional): Scoring method for evaluation.
        cv (int): Number of cross-validation folds.
        random_state (int, optional): Random state for reproducibility.
        name (str, optional): Name for the selector instance.
    """

    def __init__(
        self,
        estimator: Optional[BaseEstimator] = None,
        n_features_to_select: Optional[int] = None,
        n_particles: int = 30,
        n_iterations: int = 100,
        w: float = 0.5,
        c1: float = 1.5,
        c2: float = 1.5,
        scoring: Optional[Union[str, Callable]] = None,
        cv: int = 5,
        random_state: Optional[int] = None,
        name: Optional[str] = None,
    ):
        super().__init__(name)
        self.n_features_to_select = n_features_to_select
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        self.w = w  # Inertia weight
        self.c1 = c1  # Cognitive parameter
        self.c2 = c2  # Social parameter
        self.scoring = scoring
        self.cv = cv
        self.random_state = random_state

        # Use LogisticRegression as default estimator
        if estimator is None:
            estimator = LogisticRegression(max_iter=1000)
        self.estimator = estimator

        # Set random seed
        if random_state is not None:
            np.random.seed(random_state)

        self.best_features: List[str] = []
        self.best_score: float = -np.inf
        self.iteration_history: List[dict] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ParticleSwarmSelector":
        """
        Fit the particle swarm selector.

        Args:
            X: Feature matrix
            y: Target vector

        Returns:
            Self for method chaining
        """
        start_time = time.time()

        # Store feature names
        self.metadata_["feature_names_in"] = list(X.columns)
        feature_names = list(X.columns)
        n_features = len(feature_names)

        # Determine scoring method if not provided
        if self.scoring is None:
            if self._is_classification_target(y):
                self.scoring = "accuracy"
            else:
                self.scoring = "r2"

        # Determine target number of features
        if self.n_features_to_select is None:
            self.n_features_to_select = max(1, n_features // 3)

        # Initialize swarm
        particles = self._initialize_swarm(n_features)
        velocities = np.random.uniform(-1, 1, (self.n_particles, n_features))

        # Personal best positions and scores
        personal_best_positions = particles.copy()
        personal_best_scores = np.full(self.n_particles, -np.inf)

        # Global best
        global_best_position = None
        global_best_score = -np.inf

        # PSO main loop
        self.iteration_history = []

        for iteration in range(self.n_iterations):
            iteration_scores = []

            # Evaluate all particles
            for i, particle in enumerate(particles):
                score = self._evaluate_particle(particle, X, y, feature_names)
                iteration_scores.append(score)

                # Update personal best
                if score > personal_best_scores[i]:
                    personal_best_scores[i] = score
                    personal_best_positions[i] = particle.copy()

                # Update global best
                if score > global_best_score:
                    global_best_score = score
                    global_best_position = particle.copy()

            # Record iteration statistics
            iteration_stats = {
                "iteration": iteration,
                "best_score": global_best_score,
                "mean_score": np.mean(iteration_scores),
                "std_score": np.std(iteration_scores),
            }
            self.iteration_history.append(iteration_stats)

            # Update velocities and positions
            if iteration < self.n_iterations - 1:
                for i in range(self.n_particles):
                    # Random factors
                    r1 = np.random.random(n_features)
                    r2 = np.random.random(n_features)

                    # Update velocity
                    cognitive = self.c1 * r1 * (personal_best_positions[i] - particles[i])
                    social = self.c2 * r2 * (global_best_position - particles[i])
                    velocities[i] = self.w * velocities[i] + cognitive + social

                    # Update position
                    particles[i] = particles[i] + velocities[i]

                    # Apply sigmoid transformation and threshold
                    particles[i] = 1 / (1 + np.exp(-particles[i]))
                    particles[i] = (particles[i] > 0.5).astype(float)

                    # Ensure at least one feature is selected
                    if particles[i].sum() == 0:
                        particles[i][np.random.randint(n_features)] = 1

        # Set best solution
        self.best_score = global_best_score
        self.best_features = [
            feature_names[i] for i in range(n_features) if global_best_position[i] > 0.5
        ]

        # Store metadata
        self.metadata_["n_features_in"] = X.shape[1]
        self.metadata_["n_features_out"] = len(self.best_features)
        self.metadata_["features_removed"] = [
            f for f in feature_names if f not in self.best_features
        ]
        self.metadata_["fit_time"] = time.time() - start_time
        self.metadata_["n_features_to_select"] = self.n_features_to_select
        self.metadata_["n_particles"] = self.n_particles
        self.metadata_["n_iterations"] = self.n_iterations
        self.metadata_["w"] = self.w
        self.metadata_["c1"] = self.c1
        self.metadata_["c2"] = self.c2
        self.metadata_["scoring"] = self.scoring
        self.metadata_["cv"] = self.cv
        self.metadata_["best_score"] = self.best_score
        self.metadata_["iteration_history"] = self.iteration_history

        self.is_fitted = True
        return self

    def _initialize_swarm(self, n_features: int) -> np.ndarray:
        """Initialize swarm with random positions."""
        swarm = np.random.uniform(0, 1, (self.n_particles, n_features))

        # Convert to binary based on threshold
        swarm = (swarm > 0.5).astype(float)

        # Ensure each particle has at least one feature
        for i in range(self.n_particles):
            if swarm[i].sum() == 0:
                swarm[i][np.random.randint(n_features)] = 1

        return swarm

    def _evaluate_particle(
        self, particle: np.ndarray, X: pd.DataFrame, y: pd.Series, feature_names: List[str]
    ) -> float:
        """Evaluate fitness of a particle (feature subset)."""
        # Get selected features
        selected_indices = np.where(particle > 0.5)[0]

        if len(selected_indices) == 0:
            return -np.inf

        selected_features = [feature_names[i] for i in selected_indices]
        X_selected = X[selected_features]

        try:
            # Evaluate with cross-validation
            scores = cross_val_score(
                clone(self.estimator), X_selected, y, cv=self.cv, scoring=self.scoring
            )

            # Apply penalty for too many or too few features
            n_selected = len(selected_indices)
            target = self.n_features_to_select

            # Penalty for deviation from target number of features
            feature_penalty = abs(n_selected - target) / target * 0.1

            return scores.mean() - feature_penalty

        except Exception:
            return -np.inf

    def transform(self, X: pd.DataFrame) -> TransformationResult:
        """
        Transform the data by selecting the best features found.

        Args:
            X: Feature matrix to transform

        Returns:
            TransformationResult with selected features
        """
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before transform")

        start_time = time.time()

        # Apply transformation
        available_features = [f for f in self.best_features if f in X.columns]
        selected_data = X[available_features]

        # Calculate transformation time
        transformation_time = time.time() - start_time

        # Get removed and added features
        features_removed = [f for f in X.columns if f not in available_features]
        features_added = []

        # Create result
        result = TransformationResult(
            data=selected_data,
            metadata={
                "selector_name": self.name,
                "n_features_to_select": self.n_features_to_select,
                "n_particles": self.n_particles,
                "n_iterations": self.n_iterations,
                "w": self.w,
                "c1": self.c1,
                "c2": self.c2,
                "scoring": self.scoring,
                "cv": self.cv,
                "n_features_in": X.shape[1],
                "n_features_out": selected_data.shape[1],
                "features_removed_count": len(features_removed),
                "best_score": self.best_score,
                "iteration_history": self.iteration_history,
            },
            features_removed=features_removed,
            features_added=features_added,
            transformation_time=transformation_time,
        )

        return result

    def get_support(self, indices: bool = False) -> Union[np.ndarray, List[int]]:
        """Get a mask or indices of selected features."""
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_support")

        feature_names = self.feature_names_in_
        support_mask = np.array([f in self.best_features for f in feature_names])

        if indices:
            return np.where(support_mask)[0].tolist()
        return support_mask

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        """Get output feature names for transformation."""
        if not self.is_fitted:
            raise ValueError("Selector must be fitted before get_feature_names_out")

        if input_features is None:
            input_features = self.feature_names_in_

        return [f for f in input_features if f in self.best_features]

    def get_best_score(self) -> float:
        """Get the best score achieved during optimization."""
        if not self.is_fitted:
            return -np.inf
        return self.best_score

    def get_iteration_history(self) -> List[dict]:
        """Get the optimization history."""
        if not self.is_fitted:
            return []
        return self.iteration_history.copy()

    def _is_classification_target(self, y: pd.Series) -> bool:
        """Check if target is suitable for classification."""
        return y.dtype in ["int64", "int32", "category", "object"] or y.nunique() <= 20
