# Experiment Scripts

This folder contains scripts for running systematic experiments and benchmarks with the feature selection framework.

## Files

### `run_experiments.py`
Main experiment runner that executes comprehensive feature selection experiments:
- Loads configuration from `configs/` folder
- Runs multiple feature selection algorithms
- Evaluates performance across different metrics
- Generates comparative results and reports

### `run_scanb_experiments.py`
Specialized experiment runner for the SCANB genomic dataset:
- Optimized for high-dimensional biological data
- Specific preprocessing steps for genomic features
- Domain-specific feature selection strategies
- Biological interpretation of results

## Usage

Run experiments using the configuration files:

```bash
# Run general experiments
python experiments/run_experiments.py

# Run SCANB-specific experiments  
python experiments/run_scanb_experiments.py
```

## Configuration

Experiments are configured through YAML files in the `configs/` folder. These define:
- Feature selection algorithms to compare
- Model types and parameters
- Evaluation metrics
- Output formats and locations

## Output

Experiment results are typically saved to:
- CSV files with performance metrics
- Visualization plots and charts
- Log files with detailed execution information
- Summary reports with recommendations

## Purpose

These scripts enable:
- Systematic comparison of feature selection methods
- Performance benchmarking across datasets
- Reproducible research workflows
- Automated evaluation pipelines 