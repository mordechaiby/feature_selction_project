# Repository Structure

**Project**: Feature Selection Framework  
**Status**: Production-ready  
**Date**: February 2026

---

## 📁 Directory Structure

```
feature_selection_project/
├── src/                          # Core framework source code
│   ├── implementations/          # Concrete implementations
│   │   ├── selectors/           # 21 feature selection algorithms
│   │   │   ├── variance.py      # Variance-based selection
│   │   │   ├── correlation.py   # Correlation-based selection
│   │   │   ├── statistical.py   # Statistical methods (ANOVA, MI)
│   │   │   ├── model_based.py   # LASSO, Random Forest
│   │   │   ├── dimensionality.py # PCA-based methods
│   │   │   ├── sequential.py    # Forward/Backward selection
│   │   │   ├── wrapper.py       # Genetic Algorithm, PSO
│   │   │   ├── ensemble.py      # Voting, Union, Intersection
│   │   │   ├── optimization.py  # Simulated Annealing, Greedy
│   │   │   └── dask_selectors.py # Dask-enabled selectors
│   │   ├── pipelines/           # Pipeline execution
│   │   │   ├── basic.py         # Basic sequential pipeline
│   │   │   ├── parallel.py      # Parallel execution
│   │   │   ├── distributed.py   # Dask distributed processing
│   │   │   ├── composite.py     # Composite pipelines
│   │   │   └── conditional.py   # Conditional execution
│   │   ├── models/              # Evaluation models
│   │   │   ├── classification.py
│   │   │   └── regression.py
│   │   └── cache/               # Result caching
│   │       ├── memory.py
│   │       └── file.py
│   ├── interfaces/              # Base classes and interfaces
│   │   ├── base.py              # BaseSelector, TransformationResult
│   │   ├── pipeline.py          # Pipeline interfaces
│   │   ├── cache.py             # Cache interfaces
│   │   ├── data.py              # Data interfaces
│   │   ├── experiment.py        # Experiment interfaces
│   │   └── validation.py        # Validation interfaces
│   └── utils/                   # Utility modules
│       ├── selector_factory.py  # Dynamic selector creation
│       ├── method_combinations.py # Method combination generation
│       ├── method_config.py     # Configuration management
│       ├── pipeline_results.py  # Results saving
│       ├── logging.py           # Logging infrastructure
│       ├── monitoring.py        # Performance monitoring
│       ├── timing.py            # Execution timing
│       ├── memory.py            # Memory management
│       ├── dask_utils.py        # Dask utilities
│       └── visualization.py     # Result visualization
│
├── cli/                          # Command-line interface
│   ├── run_pipeline.py          # Main CLI entry point
│   ├── run_pipeline_from_code.py # Programmatic usage
│   ├── README.md                # CLI documentation
│   └── QUICK_START.md           # Quick start guide
│
├── tests/                        # Test suite
│   ├── conftest.py              # Test fixtures
│   ├── test_selectors.py        # Selector tests
│   ├── test_run_pipeline.py     # Pipeline tests
│   └── unit/                    # Unit tests
│       ├── implementations/     # Implementation tests
│       │   ├── test_selectors.py
│       │   ├── test_pipeline.py
│       │   ├── test_ensemble_selectors.py
│       │   ├── test_optimization_selectors.py
│       │   ├── test_dask_selectors.py
│       │   ├── test_distributed_pipeline.py
│       │   └── test_distributed_experiments.py
│       ├── interfaces/          # Interface tests
│       │   └── test_base_interfaces.py
│       └── test_dask_utils.py
│
├── configs/                      # Experiment configurations (YAML)
│   ├── sample_config.yaml       # Sample configuration
│   ├── experiment_template.yaml # Template for experiments
│   ├── demo_experiment.yaml     # Demo configuration
│   ├── scanb_*.yaml             # SCANB dataset configs
│   ├── external_*.yaml          # External validation configs
│   └── test_configs/            # Test configurations
│
├── data/                         # Datasets
│   ├── sampleinfo_SCANB_t.csv   # SCANB sample data
│   ├── external/                # External datasets
│   │   ├── prepare_20newsgroups.py
│   │   └── README.md
│   ├── prepare_my_data.py       # Data preparation script
│   └── README.md                # Data documentation
│
├── mlds_final_project/           # Final project deliverables
│   ├── main.tex                 # LaTeX source
│   ├── main.pdf                 # Compiled PDF
│   ├── references.bib           # Bibliography
│   ├── images/                  # Figures
│   └── README.md                # Project documentation
│
├── .github/                      # GitHub configuration
│   └── workflows/
│       └── ci.yml               # CI/CD pipeline
│
├── README.md                     # Project overview
├── REPOSITORY_STRUCTURE.md       # This file
├── requirements.txt              # Python dependencies
├── requirements-dev.txt          # Development dependencies
├── pytest.ini                    # Pytest configuration
├── .flake8                       # Flake8 configuration
└── .gitignore                    # Git ignore rules
```

---

## 📊 Statistics

### Code & Tests
- **Selectors Implemented**: 21 methods across 9 categories
- **Pipeline Types**: 5 (Basic, Parallel, Distributed, Composite, Conditional)
- **Test Coverage**: 100+ unit tests

### Feature Selection Categories
1. **Preprocessing**: Variance threshold, Missing values, Correlation
2. **Statistical**: ANOVA, Mutual Information, Percentile selection
3. **Model-Based**: LASSO, Random Forest, RFE
4. **Dimensionality**: PCA variants
5. **Sequential**: Forward, Backward, Stepwise selection
6. **Wrapper**: Genetic Algorithm, Particle Swarm
7. **Ensemble**: Voting, Union, Intersection, Stacking
8. **Optimization**: Simulated Annealing, Greedy
9. **Distributed**: Dask-enabled selectors for large datasets

---

## 🚀 Quick Start

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run Tests
```bash
pytest -v
```

### Run Feature Selection
```bash
python cli/run_pipeline.py --demo
```

### Use with Your Data
```bash
python cli/run_pipeline.py --data your_data.csv --target target_col --config configs/sample_config.yaml
```

---

## 🔧 Key Features

- **Modular Architecture**: Interface-based design for easy extension
- **21 Selection Methods**: From simple variance to optimization-based
- **Distributed Processing**: Dask integration for large datasets
- **Flexible Pipelines**: Sequential, parallel, and conditional execution
- **Configuration-Driven**: YAML-based experiment configuration
- **Comprehensive Testing**: 100+ unit tests with CI/CD

---

**Last Updated**: February 2026
