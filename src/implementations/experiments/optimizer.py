"""
Parameter optimization implementations for the feature selection system.

This module provides tools for parameter sweeps and hyperparameter optimization
to automate the exploration of experiment configurations.
"""

import itertools
import logging
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.implementations.experiments.runner import BasicExperiment, BasicExperimentRunner
from src.interfaces.experiment import ExperimentConfig, ExperimentResult


@dataclass
class ParameterSpace:
    """
    Definition of a parameter space for optimization.
    
    Attributes:
        name: Parameter name
        values: List of possible values or (min, max) for continuous
        param_type: Type of parameter ('categorical', 'continuous', 'integer')
        log_scale: Whether to use log scale for continuous parameters
    """
    name: str
    values: Union[List[Any], Tuple[float, float]]
    param_type: str = 'categorical'
    log_scale: bool = False
    
    def sample(self, n_samples: int = 1) -> List[Any]:
        """
        Sample values from the parameter space.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            List of sampled values
        """
        if self.param_type == 'categorical':
            return random.choices(self.values, k=n_samples)
        
        elif self.param_type == 'continuous':
            min_val, max_val = self.values
            if self.log_scale:
                samples = np.logspace(np.log10(min_val), np.log10(max_val), n_samples)
            else:
                samples = np.linspace(min_val, max_val, n_samples)
            return samples.tolist()
        
        elif self.param_type == 'integer':
            min_val, max_val = self.values
            return [random.randint(min_val, max_val) for _ in range(n_samples)]
        
        else:
            raise ValueError(f"Unknown parameter type: {self.param_type}")


class ParameterSweepOptimizer:
    """
    Parameter sweep optimizer for systematic exploration.
    
    This optimizer performs grid search or random search over
    parameter spaces to find optimal configurations.
    """
    
    def __init__(self, parameter_spaces: List[ParameterSpace],
                 search_strategy: str = 'grid',
                 n_random_samples: int = 100,
                 max_concurrent: int = 4):
        self.parameter_spaces = parameter_spaces
        self.search_strategy = search_strategy
        self.n_random_samples = n_random_samples
        self.max_concurrent = max_concurrent
        self.logger = logging.getLogger(__name__)
        
        if search_strategy not in ['grid', 'random']:
            raise ValueError("search_strategy must be 'grid' or 'random'")
    
    def generate_configurations(self) -> List[Dict[str, Any]]:
        """
        Generate parameter configurations based on search strategy.
        
        Returns:
            List of parameter configurations
        """
        if self.search_strategy == 'grid':
            return self._generate_grid_configurations()
        else:
            return self._generate_random_configurations()
    
    def _generate_grid_configurations(self) -> List[Dict[str, Any]]:
        """Generate all possible combinations (grid search)."""
        param_lists = []
        param_names = []
        
        for param_space in self.parameter_spaces:
            param_names.append(param_space.name)
            
            if param_space.param_type == 'categorical':
                param_lists.append(param_space.values)
            else:
                # For continuous/integer, use a reasonable number of samples
                n_samples = min(10, len(param_space.values) if isinstance(param_space.values, list) else 10)
                param_lists.append(param_space.sample(n_samples))
        
        # Generate all combinations
        configurations = []
        for combination in itertools.product(*param_lists):
            config = dict(zip(param_names, combination))
            configurations.append(config)
        
        self.logger.info(f"Generated {len(configurations)} grid configurations")
        return configurations
    
    def _generate_random_configurations(self) -> List[Dict[str, Any]]:
        """Generate random parameter configurations."""
        configurations = []
        
        for _ in range(self.n_random_samples):
            config = {}
            for param_space in self.parameter_spaces:
                sampled_values = param_space.sample(1)
                config[param_space.name] = sampled_values[0]
            configurations.append(config)
        
        self.logger.info(f"Generated {len(configurations)} random configurations")
        return configurations
    
    def optimize(self, experiment_factory: Callable[[Dict[str, Any]], BasicExperiment],
                X: pd.DataFrame, y: pd.Series,
                metric: str = 'accuracy',
                maximize: bool = True,
                tracker=None) -> Tuple[Dict[str, Any], List[ExperimentResult]]:
        """
        Optimize parameters using the specified search strategy.
        
        Args:
            experiment_factory: Function that creates experiments from parameters
            X: Feature matrix
            y: Target vector
            metric: Metric to optimize
            maximize: Whether to maximize the metric
            tracker: Optional experiment tracker
            
        Returns:
            Tuple of (best_params, all_results)
        """
        configurations = self.generate_configurations()
        
        self.logger.info(f"Starting parameter optimization with {len(configurations)} configurations")
        
        # Create experiments
        experiments = []
        for i, config in enumerate(configurations):
            experiment = experiment_factory(config)
            experiment.name = f"param_sweep_{i:04d}"
            experiments.append((experiment, config))
        
        # Run experiments
        runner = BasicExperimentRunner(
            max_concurrent=1,  # Sequential for now
            tracker=tracker
        )
        
        results = []
        for experiment, config in experiments:
            runner.add_experiment(experiment)
            result = runner.run_experiment(experiment, X, y)
            result.metadata.update(config)  # Add parameters to metadata
            results.append(result)
        
        # Find best configuration
        best_result = self._find_best_result(results, metric, maximize)
        best_params = best_result.metadata if best_result else {}
        
        self.logger.info(f"Optimization complete. Best {metric}: {best_result.metrics.get(metric, 'N/A')}")
        
        return best_params, results
    
    def _find_best_result(self, results: List[ExperimentResult], 
                         metric: str, maximize: bool) -> Optional[ExperimentResult]:
        """Find the best result based on the metric."""
        valid_results = [r for r in results if r.success and metric in r.metrics]
        
        if not valid_results:
            return None
        
        if maximize:
            return max(valid_results, key=lambda r: r.metrics[metric])
        else:
            return min(valid_results, key=lambda r: r.metrics[metric])


class HyperparameterOptimizer:
    """
    Advanced hyperparameter optimizer using Bayesian optimization.
    
    This optimizer uses more sophisticated techniques like Bayesian optimization
    to efficiently explore the parameter space.
    """
    
    def __init__(self, parameter_spaces: List[ParameterSpace],
                 n_initial_points: int = 10,
                 n_calls: int = 50,
                 acquisition_function: str = 'EI',
                 random_state: int = 42):
        self.parameter_spaces = parameter_spaces
        self.n_initial_points = n_initial_points
        self.n_calls = n_calls
        self.acquisition_function = acquisition_function
        self.random_state = random_state
        self.logger = logging.getLogger(__name__)
        
        # Try to import scikit-optimize
        try:
            from skopt import gp_minimize
            from skopt.space import Categorical, Integer, Real
            from skopt.utils import use_named_args
            self.skopt_available = True
            self.gp_minimize = gp_minimize
            self.Real = Real
            self.Integer = Integer
            self.Categorical = Categorical
            self.use_named_args = use_named_args
        except ImportError:
            self.skopt_available = False
            self.logger.warning("scikit-optimize not available. Using random search instead.")
    
    def _create_skopt_space(self) -> List[Any]:
        """Create scikit-optimize space from parameter spaces."""
        if not self.skopt_available:
            return []
        
        space = []
        for param_space in self.parameter_spaces:
            if param_space.param_type == 'categorical':
                space.append(self.Categorical(param_space.values, name=param_space.name))
            elif param_space.param_type == 'continuous':
                min_val, max_val = param_space.values
                if param_space.log_scale:
                    space.append(self.Real(min_val, max_val, prior='log-uniform', name=param_space.name))
                else:
                    space.append(self.Real(min_val, max_val, name=param_space.name))
            elif param_space.param_type == 'integer':
                min_val, max_val = param_space.values
                space.append(self.Integer(min_val, max_val, name=param_space.name))
        
        return space
    
    def optimize(self, experiment_factory: Callable[[Dict[str, Any]], BasicExperiment],
                X: pd.DataFrame, y: pd.Series,
                metric: str = 'accuracy',
                maximize: bool = True,
                tracker=None) -> Tuple[Dict[str, Any], List[ExperimentResult]]:
        """
        Optimize hyperparameters using Bayesian optimization.
        
        Args:
            experiment_factory: Function that creates experiments from parameters
            X: Feature matrix
            y: Target vector
            metric: Metric to optimize
            maximize: Whether to maximize the metric
            tracker: Optional experiment tracker
            
        Returns:
            Tuple of (best_params, all_results)
        """
        if not self.skopt_available:
            # Fallback to random search
            return self._optimize_random(experiment_factory, X, y, metric, maximize, tracker)
        
        # Create scikit-optimize space
        space = self._create_skopt_space()
        
        # Store results for return
        all_results = []
        
        # Define objective function
        @self.use_named_args(space)
        def objective(**params):
            # Create and run experiment
            experiment = experiment_factory(params)
            experiment.name = f"bayes_opt_{len(all_results):04d}"
            
            runner = BasicExperimentRunner(tracker=tracker)
            runner.add_experiment(experiment)
            result = runner.run_experiment(experiment, X, y)
            result.metadata.update(params)
            all_results.append(result)
            
            # Return objective value (negative if maximizing)
            if result.success and metric in result.metrics:
                value = result.metrics[metric]
                return -value if maximize else value
            else:
                # Return worst possible value for failed experiments
                return 1e6 if maximize else -1e6
        
        # Run optimization
        self.logger.info(f"Starting Bayesian optimization with {self.n_calls} calls")
        
        result = self.gp_minimize(
            func=objective,
            dimensions=space,
            n_calls=self.n_calls,
            n_initial_points=self.n_initial_points,
            acq_func=self.acquisition_function,
            random_state=self.random_state
        )
        
        # Extract best parameters
        best_params = {}
        for i, param_space in enumerate(self.parameter_spaces):
            best_params[param_space.name] = result.x[i]
        
        self.logger.info(f"Bayesian optimization complete. Best {metric}: {-result.fun if maximize else result.fun}")
        
        return best_params, all_results
    
    def _optimize_random(self, experiment_factory: Callable[[Dict[str, Any]], BasicExperiment],
                        X: pd.DataFrame, y: pd.Series,
                        metric: str, maximize: bool, tracker=None) -> Tuple[Dict[str, Any], List[ExperimentResult]]:
        """Fallback random search optimization."""
        self.logger.info("Using random search optimization")
        
        # Use parameter sweep with random strategy
        sweep_optimizer = ParameterSweepOptimizer(
            parameter_spaces=self.parameter_spaces,
            search_strategy='random',
            n_random_samples=self.n_calls
        )
        
        return sweep_optimizer.optimize(experiment_factory, X, y, metric, maximize, tracker)


class MultiObjectiveOptimizer:
    """
    Multi-objective optimizer for optimizing multiple metrics simultaneously.
    
    This optimizer uses techniques like Pareto optimization to find
    trade-offs between multiple objectives.
    """
    
    def __init__(self, parameter_spaces: List[ParameterSpace],
                 objectives: List[str],
                 maximize: List[bool],
                 n_samples: int = 100,
                 selection_strategy: str = 'pareto'):
        self.parameter_spaces = parameter_spaces
        self.objectives = objectives
        self.maximize = maximize
        self.n_samples = n_samples
        self.selection_strategy = selection_strategy
        self.logger = logging.getLogger(__name__)
        
        if len(objectives) != len(maximize):
            raise ValueError("objectives and maximize lists must have the same length")
    
    def optimize(self, experiment_factory: Callable[[Dict[str, Any]], BasicExperiment],
                X: pd.DataFrame, y: pd.Series,
                tracker=None) -> Tuple[List[Dict[str, Any]], List[ExperimentResult]]:
        """
        Optimize multiple objectives simultaneously.
        
        Args:
            experiment_factory: Function that creates experiments from parameters
            X: Feature matrix
            y: Target vector
            tracker: Optional experiment tracker
            
        Returns:
            Tuple of (pareto_optimal_params, all_results)
        """
        # Generate random configurations
        sweep_optimizer = ParameterSweepOptimizer(
            parameter_spaces=self.parameter_spaces,
            search_strategy='random',
            n_random_samples=self.n_samples
        )
        
        configurations = sweep_optimizer.generate_configurations()
        
        # Run experiments
        runner = BasicExperimentRunner(tracker=tracker)
        results = []
        
        for i, config in enumerate(configurations):
            experiment = experiment_factory(config)
            experiment.name = f"multi_obj_{i:04d}"
            runner.add_experiment(experiment)
            result = runner.run_experiment(experiment, X, y)
            result.metadata.update(config)
            results.append(result)
        
        # Find Pareto optimal solutions
        pareto_optimal = self._find_pareto_optimal(results)
        pareto_params = [result.metadata for result in pareto_optimal]
        
        self.logger.info(f"Multi-objective optimization complete. Found {len(pareto_optimal)} Pareto optimal solutions")
        
        return pareto_params, results
    
    def _find_pareto_optimal(self, results: List[ExperimentResult]) -> List[ExperimentResult]:
        """Find Pareto optimal solutions."""
        # Filter successful results with all objectives
        valid_results = []
        for result in results:
            if result.success and all(obj in result.metrics for obj in self.objectives):
                valid_results.append(result)
        
        if not valid_results:
            return []
        
        # Extract objective values
        objective_values = []
        for result in valid_results:
            values = []
            for i, obj in enumerate(self.objectives):
                value = result.metrics[obj]
                # Convert to maximization problem
                if not self.maximize[i]:
                    value = -value
                values.append(value)
            objective_values.append(values)
        
        # Find Pareto optimal solutions
        pareto_indices = []
        for i, values_i in enumerate(objective_values):
            is_dominated = False
            for j, values_j in enumerate(objective_values):
                if i != j and self._dominates(values_j, values_i):
                    is_dominated = True
                    break
            if not is_dominated:
                pareto_indices.append(i)
        
        return [valid_results[i] for i in pareto_indices]
    
    def _dominates(self, a: List[float], b: List[float]) -> bool:
        """Check if solution a dominates solution b."""
        return all(a_i >= b_i for a_i, b_i in zip(a, b)) and any(a_i > b_i for a_i, b_i in zip(a, b))


class AdaptiveOptimizer:
    """
    Adaptive optimizer that adjusts search strategy based on results.
    
    This optimizer starts with exploration and gradually shifts to exploitation
    based on the quality of found solutions.
    """
    
    def __init__(self, parameter_spaces: List[ParameterSpace],
                 initial_strategy: str = 'random',
                 adaptation_threshold: float = 0.1,
                 max_iterations: int = 100):
        self.parameter_spaces = parameter_spaces
        self.initial_strategy = initial_strategy
        self.adaptation_threshold = adaptation_threshold
        self.max_iterations = max_iterations
        self.logger = logging.getLogger(__name__)
        
        # Initialize optimizers
        self.random_optimizer = ParameterSweepOptimizer(
            parameter_spaces=parameter_spaces,
            search_strategy='random',
            n_random_samples=20
        )
        
        if HyperparameterOptimizer(parameter_spaces).skopt_available:
            self.bayes_optimizer = HyperparameterOptimizer(
                parameter_spaces=parameter_spaces,
                n_calls=20
            )
        else:
            self.bayes_optimizer = None
    
    def optimize(self, experiment_factory: Callable[[Dict[str, Any]], BasicExperiment],
                X: pd.DataFrame, y: pd.Series,
                metric: str = 'accuracy',
                maximize: bool = True,
                tracker=None) -> Tuple[Dict[str, Any], List[ExperimentResult]]:
        """
        Optimize parameters using adaptive strategy.
        
        Args:
            experiment_factory: Function that creates experiments from parameters
            X: Feature matrix
            y: Target vector
            metric: Metric to optimize
            maximize: Whether to maximize the metric
            tracker: Optional experiment tracker
            
        Returns:
            Tuple of (best_params, all_results)
        """
        all_results = []
        best_result = None
        
        # Phase 1: Exploration with random search
        self.logger.info("Phase 1: Exploration with random search")
        _, random_results = self.random_optimizer.optimize(
            experiment_factory, X, y, metric, maximize, tracker
        )
        all_results.extend(random_results)
        
        # Update best result
        current_best = self._find_best_result(random_results, metric, maximize)
        if current_best:
            best_result = current_best
        
        # Phase 2: Exploitation with Bayesian optimization (if available)
        if self.bayes_optimizer and best_result:
            self.logger.info("Phase 2: Exploitation with Bayesian optimization")
            
            # Check if we should switch to exploitation
            improvement = self._calculate_improvement(random_results, metric, maximize)
            
            if improvement < self.adaptation_threshold:
                _, bayes_results = self.bayes_optimizer.optimize(
                    experiment_factory, X, y, metric, maximize, tracker
                )
                all_results.extend(bayes_results)
                
                # Update best result
                current_best = self._find_best_result(bayes_results, metric, maximize)
                if current_best and (not best_result or self._is_better(current_best, best_result, metric, maximize)):
                    best_result = current_best
        
        best_params = best_result.metadata if best_result else {}
        
        self.logger.info(f"Adaptive optimization complete. Best {metric}: {best_result.metrics.get(metric, 'N/A') if best_result else 'N/A'}")
        
        return best_params, all_results
    
    def _find_best_result(self, results: List[ExperimentResult], 
                         metric: str, maximize: bool) -> Optional[ExperimentResult]:
        """Find the best result based on the metric."""
        valid_results = [r for r in results if r.success and metric in r.metrics]
        
        if not valid_results:
            return None
        
        if maximize:
            return max(valid_results, key=lambda r: r.metrics[metric])
        else:
            return min(valid_results, key=lambda r: r.metrics[metric])
    
    def _calculate_improvement(self, results: List[ExperimentResult], 
                             metric: str, maximize: bool) -> float:
        """Calculate improvement rate in results."""
        valid_results = [r for r in results if r.success and metric in r.metrics]
        
        if len(valid_results) < 2:
            return 1.0  # High improvement to continue exploration
        
        # Sort by time
        sorted_results = sorted(valid_results, key=lambda r: r.start_time)
        
        # Calculate improvement between first and last half
        mid_point = len(sorted_results) // 2
        first_half = sorted_results[:mid_point]
        second_half = sorted_results[mid_point:]
        
        first_best = self._find_best_result(first_half, metric, maximize)
        second_best = self._find_best_result(second_half, metric, maximize)
        
        if not first_best or not second_best:
            return 1.0
        
        first_value = first_best.metrics[metric]
        second_value = second_best.metrics[metric]
        
        if first_value == 0:
            return 1.0
        
        improvement = abs(second_value - first_value) / abs(first_value)
        return improvement
    
    def _is_better(self, result1: ExperimentResult, result2: ExperimentResult, 
                  metric: str, maximize: bool) -> bool:
        """Check if result1 is better than result2."""
        if metric not in result1.metrics or metric not in result2.metrics:
            return False
        
        if maximize:
            return result1.metrics[metric] > result2.metrics[metric]
        else:
            return result1.metrics[metric] < result2.metrics[metric] 