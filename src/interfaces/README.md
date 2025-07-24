# Framework Interfaces

This folder contains the abstract base classes and interfaces that define the contracts for all framework components.

## Core Interfaces

### `base.py` - Foundation Classes
The fundamental building blocks of the framework:

- **`BaseTransformer`** - Base class for all data transformers
- **`BaseSelector`** - Specialized transformer for feature selection
- **`BaseModel`** - Base class for machine learning models
- **`BaseExperiment`** - Base class for experiment management
- **`TransformationResult`** - Standardized result format with metadata
- **`ModelResult`** - Standardized model evaluation results

### `data.py` - Data Handling Interfaces  
Contracts for data loading and processing:

- **`DataLoader`** - Abstract data loading interface
- **`DataProcessor`** - Abstract data processing interface
- **`DataValidation`** - Data validation contracts

### `pipeline.py` - Pipeline Execution Interfaces
Defines how pipelines are constructed and executed:

- **`PipelineStep`** - Individual pipeline step interface
- **`Pipeline`** - Pipeline orchestration interface
- **`ExecutionContext`** - Execution environment management

### `experiment.py` - Experiment Management Interfaces
Contracts for experiment tracking and management:

- **`ExperimentRunner`** - Experiment execution interface
- **`ExperimentConfig`** - Configuration management
- **`ExperimentResults`** - Results tracking and storage

### `cache.py` - Caching and Persistence Interfaces
Contracts for result caching and persistence:

- **`CacheManager`** - General caching interface
- **`TransformationCache`** - Specialized transformation caching
- **`ResultCache`** - Result persistence interface

### `validation.py` - Validation and Testing Interfaces
Contracts for validation and quality assurance:

- **`Validator`** - General validation interface
- **`ValidationResult`** - Validation result format
- **`QualityMetrics`** - Quality assessment interface

## Design Philosophy

The interfaces are designed with these principles:

1. **Contract-First** - Define what components should do, not how
2. **Type Safety** - Comprehensive type hints for all methods
3. **Metadata Rich** - Support for rich metadata throughout
4. **Extensible** - Easy to extend without breaking existing code
5. **Testable** - Interfaces support comprehensive testing
6. **Consistent** - Uniform patterns across all interfaces

## Benefits

Using these interfaces provides:

- **Modularity** - Swap implementations without changing client code
- **Testing** - Mock implementations for unit testing
- **Documentation** - Clear contracts for all components
- **Type Safety** - Static type checking support
- **Extensibility** - Add new implementations easily

## Usage

Interfaces are typically used for type annotations and base classes:

```python
from src.interfaces.base import BaseSelector
from src.interfaces.pipeline import Pipeline

def create_pipeline(selectors: List[BaseSelector]) -> Pipeline:
    # Type-safe pipeline creation
    pass
```

## Implementation Requirements

All concrete implementations must:

1. Inherit from the appropriate interface
2. Implement all abstract methods
3. Follow the documented contracts
4. Provide proper type hints
5. Include comprehensive docstrings
6. Support metadata tracking

The interfaces ensure consistent behavior across all framework components while allowing for flexible implementations. 