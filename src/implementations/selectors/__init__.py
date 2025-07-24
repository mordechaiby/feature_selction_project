"""
Selector implementations for the feature selection system.

This module contains concrete implementations of feature selectors
that implement the BaseSelector interface.
"""

from .correlation import DropHighCorrelationSelector
from .dask_selectors import (
    DaskDropHighCorrelationSelector,
    DaskDropMissingSelector,
    DaskVarianceThresholdSelector,
)
from .dimensionality import PCASelector
from .ensemble import IntersectionSelector, StackingSelector, UnionSelector, VotingSelector
from .missing import DropMissingSelector
from .model_based import LassoSelector, RandomForestSelector, RFESelector
from .optimization import GreedySelector, SimulatedAnnealingSelector
from .sequential import BackwardEliminationSelector, ForwardSelectionSelector, StepwiseSelector
from .statistical import (
    ANOVASelector,
    ChiSquareSelector,
    InformationGainSelector,
    MutualInfoSelector,
    ReliefFSelector,
    SelectPercentileSelector,
)
from .variance import VarianceThresholdSelector
from .wrapper import GeneticAlgorithmSelector, ParticleSwarmSelector

__all__ = [
    # Basic selectors
    "VarianceThresholdSelector",
    "DropMissingSelector",
    "DropHighCorrelationSelector",
    # Statistical selectors
    "ANOVASelector",
    "MutualInfoSelector",
    "SelectPercentileSelector",
    "ChiSquareSelector",
    "InformationGainSelector",
    "ReliefFSelector",
    # Model-based selectors
    "LassoSelector",
    "RFESelector",
    "RandomForestSelector",
    # Dimensionality reduction
    "PCASelector",
    # Sequential selectors
    "ForwardSelectionSelector",
    "BackwardEliminationSelector",
    "StepwiseSelector",
    # Wrapper methods
    "GeneticAlgorithmSelector",
    "ParticleSwarmSelector",
    # Ensemble methods
    "VotingSelector",
    "UnionSelector",
    "IntersectionSelector",
    "StackingSelector",
    # Optimization methods
    "SimulatedAnnealingSelector",
    "GreedySelector",
    # Dask-enhanced selectors (Phase 2.2)
    "DaskVarianceThresholdSelector",
    "DaskDropMissingSelector",
    "DaskDropHighCorrelationSelector",
]
