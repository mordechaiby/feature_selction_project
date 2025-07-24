"""
Pipeline implementations for the feature selection system.

This module contains concrete implementations of pipelines
that implement the PipelineRunner interface.
"""

from .basic import BasicPipeline, BasicPipelineStep
from .composite import CompositePipeline, CompositePipelineStep, CompositionMode, PipelineComponent
from .conditional import (
    Condition,
    ConditionalPipeline,
    ConditionalPipelineStep,
    ConditionFunctions,
    ConditionType,
)
from .distributed import create_distributed_pipeline, DaskPipeline, DaskPipelineStep
from .parallel import ParallelGroup, ParallelMode, ParallelPipeline, ParallelPipelineStep

__all__ = [
    # Basic pipeline
    "BasicPipeline",
    "BasicPipelineStep",
    # Parallel pipeline
    "ParallelPipeline",
    "ParallelPipelineStep",
    "ParallelGroup",
    "ParallelMode",
    # Conditional pipeline
    "ConditionalPipeline",
    "ConditionalPipelineStep",
    "Condition",
    "ConditionType",
    "ConditionFunctions",
    # Composite pipeline
    "CompositePipeline",
    "CompositePipelineStep",
    "PipelineComponent",
    "CompositionMode",
    # Distributed pipeline (Phase 2.1)
    "DaskPipeline",
    "DaskPipelineStep",
    "create_distributed_pipeline",
]
