# Utility Modules

This folder contains utility modules that provide supporting functionality for the feature selection framework.

## Modules

### `config.py` - Configuration Management
Utilities for loading and managing configuration files:
- YAML configuration parsing
- Environment variable integration
- Configuration validation and defaults
- Hierarchical configuration merging

### `method_config.py` - Feature Selection Method Configuration
Specialized configuration utilities for feature selection methods:
- Default method configurations optimized for different dataset types
- Method configuration loading and validation
- Task type determination (classification/regression)
- Sample configuration file generation

### `logging.py` - Logging Infrastructure  
Comprehensive logging setup and utilities:
- Structured logging configuration
- Log level management
- File and console logging handlers
- Performance and debugging logs

### `memory.py` - Memory Management
Memory monitoring and optimization utilities:
- Memory usage tracking
- Memory profiling tools
- Garbage collection optimization
- Memory leak detection

### `monitoring.py` - Performance Monitoring
Real-time monitoring and metrics collection:
- Performance metrics tracking
- Resource usage monitoring
- Health check implementations
- Alert and notification systems

### `monitoring_integration.py` - External Monitoring
Integration with external monitoring systems:
- Third-party monitoring service integrations
- Metrics export and formatting
- Dashboard data preparation
- Alert routing and escalation

### `timing.py` - Timing and Profiling
Precise timing and performance profiling:
- Execution time measurement
- Performance benchmarking tools
- Profiling decorators and context managers
- Performance regression detection

### `visualization.py` - Data Visualization
Plotting and visualization utilities:
- Feature selection result visualization
- Performance comparison charts
- Data distribution plots
- Interactive dashboard components

### `method_combinations.py` - Method Combination Generation
Generation of feature selection method combinations for evaluation:
- Systematic method combination generation
- Dataset-size-aware method filtering
- Solo and multi-method combinations
- Support for large dataset optimizations

### `selector_factory.py` - Feature Selector Factory
Factory functions for creating feature selector instances:
- Selector instance creation with dataset-aware parameters
- Automatic parameter calculation based on dataset characteristics
- Available method enumeration
- Type-safe selector instantiation

### `pipeline_results.py` - Pipeline Result Management
Utilities for saving and organizing pipeline execution results:
- Pipeline report saving in multiple formats (JSON, YAML, CSV)
- Organized result directory structure
- Best method configuration generation
- Human-readable summary generation

## Design Principles

All utility modules follow these principles:

1. **Single Responsibility** - Each module has a focused purpose
2. **Reusability** - Functions designed for use across the framework
3. **Configuration** - Configurable behavior through settings
4. **Testing** - Comprehensive unit tests
5. **Documentation** - Clear usage examples and API docs

## Usage

Import utilities as needed throughout the framework:

```python
from src.utils.logging import setup_logging
from src.utils.timing import time_execution
from src.utils.memory import track_memory_usage
from src.utils.visualization import plot_feature_importance
from src.utils.method_config import get_default_methods_config, load_methods_config
from src.utils.selector_factory import create_selector
from src.utils.method_combinations import generate_method_combinations
from src.utils.pipeline_results import save_pipeline_results

# Setup logging
logger = setup_logging()

# Load method configurations
config = get_default_methods_config()
methods = load_methods_config("my_config.yaml")

# Create selectors
selector = create_selector("lasso_moderate", "classification", 1000)

# Generate method combinations for evaluation
combinations = generate_method_combinations(large_dataset=True)

# Time execution
@time_execution
def my_function():
    pass

# Track memory
with track_memory_usage() as tracker:
    # Memory-intensive operations
    pass
```

## Integration

These utilities are integrated throughout the framework:

- **Logging** - Used by all major components for debugging and monitoring
- **Timing** - Integrated into selectors and pipelines for performance tracking
- **Memory** - Used in caching and large data processing
- **Monitoring** - Provides real-time visibility into framework operations
- **Visualization** - Used in experiment results and analysis

## Dependencies

Utility modules may have additional dependencies for specialized functionality:
- `matplotlib`/`plotly` for visualization
- `psutil` for system monitoring  
- `prometheus_client` for metrics export
- `pyyaml` for configuration management

All dependencies are specified in `requirements.txt` and `requirements-dev.txt`. 