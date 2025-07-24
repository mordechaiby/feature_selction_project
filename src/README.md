# Source Code

This folder contains the core source code for the feature selection framework, organized using an interface-first, modular architecture.

## Architecture Overview

The framework follows a clean architecture pattern with clear separation between interfaces and implementations:

- **`interfaces/`** - Abstract base classes defining contracts and APIs
- **`implementations/`** - Concrete implementations of the interfaces  
- **`utils/`** - Utility modules for logging, configuration, monitoring, etc.

## Core Modules

### Framework Interfaces (`interfaces/`)
- `base.py` - Core base classes and data structures
- `data.py` - Data loading and processing interfaces
- `pipeline.py` - Pipeline execution interfaces
- `experiment.py` - Experiment management interfaces
- `cache.py` - Caching and persistence interfaces
- `validation.py` - Validation and testing interfaces

### Main Modules
- `data_loader.py` - Data loading utilities
- `preprocessing.py` - Data preprocessing functions
- `selectors.py` - Legacy selector implementations (compatibility layer)
- `regression.py` - Regression model utilities
- `experiment_management.py` - High-level experiment orchestration

## Key Design Principles

1. **Interface-First Design** - All major components implement well-defined interfaces
2. **Type Safety** - Comprehensive type hints throughout the codebase
3. **Metadata Tracking** - Rich metadata collection for all transformations
4. **Extensibility** - Easy to add new selectors, models, and pipeline components
5. **Testing** - Comprehensive test coverage with both unit and integration tests

## Usage

The framework is designed to be imported and used as a library:

```python
from src.interfaces.base import BaseSelector
from src.implementations.selectors.statistical import ANOVASelector
from src.implementations.pipelines.basic import BasicPipeline
```

## Implementation Status

- ✅ **Complete Interface Layer** - All core interfaces defined and tested
- ✅ **Feature Selectors** - 10+ different selector types implemented
- ✅ **Pipeline System** - Basic and advanced pipeline implementations
- ✅ **Caching System** - File and memory-based caching
- ✅ **Utilities** - Logging, monitoring, configuration management
- ✅ **Testing** - 101 tests covering all components

The framework is production-ready with comprehensive testing and documentation. 