"""
Experiment implementations for the feature selection system.

This module contains concrete implementations of experiment runners,
trackers, and analysis tools for comprehensive experimentation.
"""

from .analysis import ExperimentAnalyzer
from .comparator import ExperimentComparator
from .distributed_runner import DistributedExperimentRunner, run_parallel_method_combinations
from .optimizer import HyperparameterOptimizer, ParameterSpace, ParameterSweepOptimizer
from .runner import BasicExperiment, BasicExperimentRunner, ConcurrentExperimentRunner
from .tracker import FileExperimentTracker, MLflowTracker, WandBTracker
from .versioning import ArtifactManager, ExperimentVersionManager

__all__ = [
    # Experiments
    'BasicExperiment',
    
    # Experiment runners
    'BasicExperimentRunner',
    'ConcurrentExperimentRunner',
    'DistributedExperimentRunner',  # Phase 2.3
    'run_parallel_method_combinations',  # Phase 2.3
    
    # Experiment trackers
    'FileExperimentTracker',
    'MLflowTracker',
    'WandBTracker',
    
    # Experiment analysis
    'ExperimentComparator',
    'ExperimentAnalyzer',
    
    # Optimization
    'ParameterSweepOptimizer',
    'HyperparameterOptimizer',
    'ParameterSpace',
    
    # Versioning and artifacts
    'ExperimentVersionManager',
    'ArtifactManager',
] 